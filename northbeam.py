"""Northbeam support assistant: ingestion (Q1) and query path (Q2) used by hw5_system.py.
Spark versions of validation and chunking are in spark_ingest.py."""
from __future__ import annotations

import hashlib
import html
import math
import random
import re
import time
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd

import hw5lib as H

# 1.1.1 Data contract
VALID_STATUS = {"active", "retired", "draft"}
VALID_CATEGORY = {"refund", "shipping", "product", "account", "other"}
VALID_SOURCE = {"official", "community"}
TICKET_CATEGORY = VALID_CATEGORY
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ARTICLE_FIELDS = ["article_id", "version", "title", "category", "body", "effective_date", "status", "source"]


def _real_date(s) -> bool:
    """True for a real yyyy-MM-dd calendar date between 2000 and 2100."""
    if not isinstance(s, str) or not DATE_RE.match(s):
        return False
    try:
        d = pd.Timestamp(s)
    except ValueError:
        return False
    return d.strftime("%Y-%m-%d") == s and 2000 <= d.year <= 2100


def article_violation(r: dict):
    """First rule a single record breaks, or None. Same order as the Spark F.when chain."""
    if not isinstance(r.get("article_id"), str) or not r["article_id"].strip():
        return "missing_article_id"
    if r.get("version") is None or pd.isna(r.get("version")):
        return "missing_version"
    if not isinstance(r.get("body"), str) or not r["body"].strip():
        return "empty_body"
    if not _real_date(r.get("effective_date")):
        return "invalid_date"
    if str(r.get("status") or "").strip().lower() not in VALID_STATUS:
        return "invalid_status"
    if str(r.get("category") or "").strip().lower() not in VALID_CATEGORY:
        return "invalid_category"
    if str(r.get("source") or "").strip().lower() not in VALID_SOURCE:
        return "invalid_source"
    return None


def validate_articles(raw: pd.DataFrame):
    """Same rules as spark_ingest.validate_articles, in pandas (used by hw5_system.build)."""
    df = raw.copy()
    for c in ARTICLE_FIELDS:
        if c not in df:
            df[c] = None
    df["violation"] = [article_violation(r) for r in df[ARTICLE_FIELDS].to_dict("records")]
    ok = df["violation"].isna()
    for c in ["status", "category", "source"]:
        df.loc[ok, c] = df.loc[ok, c].str.strip().str.lower()
    df["version"] = pd.to_numeric(df["version"], errors="coerce")
    good = df[ok].copy()
    good["_h"] = [content_hash("|".join(str(r[c]) for c in ARTICLE_FIELDS))
                  for r in good[ARTICLE_FIELDS].to_dict("records")]
    key = ["article_id", "version"]
    n_var = good.groupby(key)["_h"].transform("nunique")
    good.loc[n_var > 1, "violation"] = "duplicate_key_conflict"
    dup_copy = good.duplicated(key + ["_h"], keep="first") & (n_var == 1)
    good.loc[dup_copy, "violation"] = "duplicate_exact"
    df.loc[good.index, "violation"] = good["violation"]
    valid = df[df["violation"].isna()].drop(columns="violation").reset_index(drop=True)
    valid["version"] = valid["version"].astype(int)
    quarantine = df[df["violation"].notna()].reset_index(drop=True)
    return valid, quarantine


def validate_tickets(raw: pd.DataFrame):
    df = raw.copy()

    def rule(r):
        if not isinstance(r["ticket_id"], str) or not re.match(r"^T-\d+$", r["ticket_id"]):
            return "missing_ticket_id"
        if not isinstance(r["customer_message"], str) or not r["customer_message"].strip():
            return "empty_message"
        if pd.isna(pd.to_datetime(r["created_at"], errors="coerce", utc=True)):
            return "invalid_date"
        if str(r["category"]).strip().lower() not in TICKET_CATEGORY:
            return "invalid_category"
        return None

    df["violation"] = [rule(r) for r in df.to_dict("records")]
    dup = df["violation"].isna() & df.duplicated("ticket_id", keep="first")
    df.loc[dup, "violation"] = "duplicate_ticket_id"
    return (df[df["violation"].isna()].drop(columns="violation").reset_index(drop=True),
            df[df["violation"].notna()].reset_index(drop=True))


# 1.1.3 Version rule
def resolve_current(records, as_of: str, deleted=frozenset()) -> set:
    """Doc ids current on as_of: no drafts or future versions; latest effective date wins."""
    by_article = defaultdict(list)
    for r in records:
        by_article[r["article_id"]].append(r)
    current = set()
    for aid, vs in by_article.items():
        if aid in deleted:
            continue
        nondraft = [v for v in vs if v["status"] != "draft"]
        live = [v for v in nondraft if v["effective_date"] <= as_of]
        if not live:
            continue
        win = max(live, key=lambda v: (v["effective_date"], int(v["version"])))
        if win["status"] == "retired" and not any(
                v["effective_date"] > win["effective_date"] for v in nondraft):
            continue
        current.add(f"{aid}@v{int(win['version'])}")
    return current


# 1.2.1 Cleaning
BOILERPLATE = [re.compile(p) for p in (
    r"^-{3,}$",
    r"^Northbeam Outfitters Help Center\.",
    r"^Was this article helpful\?",
    r"^Related: Order History, Contact us, Store locations\.?$",
)]


def clean_text(body: str) -> str:
    """CMS HTML -> markdown-ish text with '## ' headings; entities unescaped; footers dropped."""
    t = body or ""
    t = re.sub(r"(?i)<br\s*/?>", "\n", t)
    t = re.sub(r"(?i)<h[1-6][^>]*>", "\n## ", t)
    t = re.sub(r"(?i)</h[1-6]>|</?(p|div|li|ul|ol)[^>]*>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    t = unicodedata.normalize("NFKC", t)
    out = []
    for line in t.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line and not any(p.search(line) for p in BOILERPLATE):
            out.append(line)
    return "\n".join(out)


# 1.2.2 PII masking
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\(\d{3}\)\s?\d{3}-\d{4}|\b\d{3}[-.]\d{3}[-.]\d{4}\b|\+\d{1,3}(?:[ -]?\d{2,4}){2,4}\b")
ORDER_RE = re.compile(r"\bNB-\d{5,9}\b")
_NAME = r"[A-Z][a-zà-ÿ]+(?:[A-Z][a-zà-ÿ]+)?(?:-[A-Z][a-zà-ÿ]+)?"
NAME_CONTEXT = [re.compile(p) for p in (
    rf"\b(?:Hi|Hello|Hey|Dear|Thanks|Thank you|Cheers|Sorry about that|Spoke with|spoke with|"
    rf"This is|this is|I'm|I am|Package for|was for|help|Regards|regards|Best|Ask for)[,!.]?\s+({_NAME})(?:\s+({_NAME}))?",
    rf"\b({_NAME})(?:\s+({_NAME}))?\s+(?:here|called|wrote|reported|says|said|emailed|phoned)\b",
    rf"\bCustomer:\s+({_NAME}),\s+({_NAME})",
    rf"(?:^|\s)-\s+({_NAME})(?:\s+({_NAME}))?,",
    rf"[.!?]\s+({_NAME})(?:\s+({_NAME}))?[.!]?\s*$",          # sign-off: "... Order NB-1234567. Nadia"
)]
# Capitalised words that the context patterns can catch but are not names in this domain.
NOT_NAMES = {"Order", "Northbeam", "Support", "Customer", "Package", "Call", "Please", "The", "This", "That",
             "There", "Here", "Thanks", "Hi", "Hello", "Sorry", "Your", "My", "Question", "Contact", "Agent",
             "Nothing", "No", "Yes", "We", "You", "It", "History", "Help", "Team", "Care"}


def find_pii_spans(text: str):
    """[(start, end, type)] for emails, phones, order numbers and customer names (one span per name word)."""
    text = text or ""
    spans = []
    for rx, kind in ((EMAIL_RE, "EMAIL"), (PHONE_RE, "PHONE"), (ORDER_RE, "ORDER_ID")):
        spans += [(m.start(), m.end(), kind) for m in rx.finditer(text)]
    names = set()
    for rx in NAME_CONTEXT:
        for m in rx.finditer(text):
            for g in range(1, (m.lastindex or 0) + 1):
                if m.group(g) and m.group(g) not in NOT_NAMES:
                    names.add(m.group(g))
    # an email's local part usually holds the customer's name: noah.petrova86@ -> Noah, Petrova
    for m in EMAIL_RE.finditer(text):
        for part in re.split(r"[._\-+\d]+", m.group(0).split("@")[0]):
            if len(part) >= 3:
                names.add(part.capitalize())
    taken = [(s, e) for s, e, _ in spans]
    for nm in names:
        for m in re.finditer(rf"(?<![\w@.]){re.escape(nm)}(?![\w@])", text):
            if not any(s <= m.start() < e for s, e in taken):
                spans.append((m.start(), m.end(), "NAME"))
                taken.append((m.start(), m.end()))
        # accents in the text but not in the email: Lucía vs lucia
        if not any(text[s:e] == nm for s, e in taken):
            plain = unicodedata.normalize("NFKD", nm).encode("ascii", "ignore").decode()
            for m in re.finditer(r"\b[A-Z][\wà-ÿ]+\b", text):
                w = m.group(0)
                if unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode() == plain \
                        and not any(s <= m.start() < e for s, e in taken):
                    spans.append((m.start(), m.end(), "NAME"))
                    taken.append((m.start(), m.end()))
    return sorted(set(spans))


def mask_pii(text: str) -> str:
    """Replace every span right to left so earlier offsets stay valid."""
    text = text or ""
    for s, e, kind in sorted(find_pii_spans(text), key=lambda x: -x[0]):
        text = text[:s] + f"[{kind}]" + text[e:]
    return text


# 1.2.3 Chunking
CHUNK_COLS = ["chunk_id", "doc_id", "article_id", "version", "title", "section", "category", "status",
              "source", "effective_date", "kind", "region", "product_line", "context", "text", "content_hash"]

REGION_PATTERNS = [
    ("US", r"\(US\)|the United States|\bUS\b"),
    ("CA", r"\(Canada\)|\bCanada\b"),
    ("UK", r"\(UK\)|the United Kingdom|\bUK\b"),
    ("EU", r"\(EU\)|the European Union|\bEU\b"),
]


def content_hash(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:16]


def title_region(title: str):
    hits = [code for code, rx in REGION_PATTERNS if re.search(rx, title or "")]
    return hits[0] if len(hits) == 1 else None


def title_line(title: str, text: str = ""):
    m = re.search(r"Returns and refunds: ([A-Za-z ]+?) \(", title or "")
    if m:
        return m.group(1).strip().lower()
    m = re.search(r"belongs to the ([a-z ]+?) line|part of our ([a-z ]+?) collection", text or "")
    if m:
        return (m.group(1) or m.group(2)).strip()
    return None


def split_sections(clean: str):
    """[(heading, body)] from '## ' headings; text before the first heading gets heading ''."""
    secs, head, buf = [], "", []
    for line in clean.split("\n"):
        if line.startswith("## "):
            if buf:
                secs.append((head, " ".join(buf)))
            head, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if buf:
        secs.append((head, " ".join(buf)))
    return secs


def chunk_article(rec: dict, mode: str = "section_header") -> list:
    """One article version -> chunks; mode is article, section or section_header."""
    clean = clean_text(rec["body"])
    secs = split_sections(clean)
    aid, ver = rec["article_id"], int(rec["version"])
    doc = f"{aid}@v{ver}"
    full = " ".join(b for _, b in secs)
    first = H.split_sentences(secs[0][1])[0] if secs and secs[0][0].lower() == "overview" else ""
    base = dict(doc_id=doc, article_id=aid, version=ver, title=rec["title"], category=rec["category"],
                status=rec["status"], source=rec["source"], effective_date=rec["effective_date"],
                kind="article", region=title_region(rec["title"]),
                product_line=title_line(rec["title"], full))
    if mode == "article":
        parts = [("", "\n".join(f"{h}: {b}" if h else b for h, b in secs))]
    else:
        parts = secs
    out = []
    for i, (head, body) in enumerate(parts):
        ctx = rec["title"] if mode != "section_header" else (f"{rec['title']}. {first}" if first else rec["title"])
        text = f"{head}: {body}" if head else body
        if mode == "section":
            ctx = rec["title"] if i == 0 else ""
        out.append(dict(base, chunk_id=f"{doc}#c{i}", section=head, context=ctx, text=text,
                        content_hash=content_hash(ctx + "\n" + text)))
    return out


def chunk_ticket(rec: dict) -> list:
    """One ticket -> one chunk. Personal data is masked here, before hashing, embedding or indexing."""
    msg, reply = mask_pii(rec["customer_message"]), mask_pii(rec.get("agent_reply") or "")
    text = f"Customer: {msg} Agent: {reply}"
    ctx = f"Resolved support ticket ({rec['category']})"
    return [dict(chunk_id=f"{rec['ticket_id']}#c0", doc_id=rec["ticket_id"], article_id=rec["ticket_id"],
                 version=1, title=ctx, section="ticket", category=str(rec["category"]).strip().lower(),
                 status="active", source="ticket", effective_date=str(rec["created_at"])[:10],
                 kind="ticket", region=None, product_line=None, context=ctx, text=text,
                 content_hash=content_hash(ctx + "\n" + text))]


def index_text(row) -> str:
    return f"{row['context']}\n{row['text']}"


# Query normalisation (bridges customer words to help-center words)
SYNONYMS = [
    (r"\b(britain|great britain|england|scotland|wales|u\.k\.|uk)\b", " united kingdom uk "),
    (r"\b(germany|france|spain|italy|ireland|netherlands|belgium|austria|portugal|europe|eu)\b", " european union eu "),
    (r"\bsend (?:it |them |this |that )?back\b", " return "),
    (r"\bmoney back\b", " refund "),
    (r"\b(boots?|hiking boots?|sandals?|trail runners?|shoes?|sneakers?|hikers?)\b", " footwear "),
    (r"\b(jackets?|fleeces?|shirts?|pants|hoodies?|rain shells?|base layers?|clothes|clothing)\b", " apparel "),
    (r"\b(tents?|sleeping bags?|sleeping pads?)\b", " camping gear "),
    (r"\b(?<!sleeping )(daypacks?|backpacks?|duffels?|packs?|bags?)\b", " packs bags "),
    (r"\b(stoves?|cook ?sets?|cookware|water filters?|bottles?)\b", " water cooking "),
    (r"\b(gps watch(?:es)?|watch(?:es)?|headlamps?|power banks?)\b", " electronics "),
    (r"\b(price|cost|charge)\b", " costs "),
    (r"\b(payment methods?|pay with|pay by|pay using)\b", " accepted payments accept "),
]
US_RE = re.compile(r"\b(U\.S\.A?\.?|USA|US|America|United States)(?=\W|$)")


def expand_query(q: str) -> str:
    extra = []
    if US_RE.search(q or ""):
        extra.append(" united states us ")
    low = (q or "").lower()
    for rx, add in SYNONYMS:
        if re.search(rx, low):
            extra.append(add)
    return q + " " + " ".join(extra)


def query_region(q: str):
    e = expand_query(q).lower()
    hits = []
    if "united states" in e:
        hits.append("US")
    if "canada" in e:
        hits.append("CA")
    if "united kingdom" in e:
        hits.append("UK")
    if "european union" in e:
        hits.append("EU")
    return hits[0] if len(hits) == 1 else None


_PORTER = None
_ALIASES = {"u.s": "us", "u.s.a": "us", "usa": "us", "u.k": "uk"}


def stem_tokens(text: str) -> list:
    """hw5lib tokens, US/UK abbreviations unified, Porter-stemmed (NLTK)."""
    global _PORTER
    if _PORTER is None:
        from nltk.stem import PorterStemmer
        _PORTER = PorterStemmer()
    text = re.sub(r"(?i)\bwon't\b", "will not", text or "")
    text = re.sub(r"(?i)\bcan't\b", "can not", text)
    text = re.sub(r"(?i)n't\b", " not", text)
    text = re.sub(r"C\$", " dollar ", text)
    text = text.replace("$", " dollar ").replace("£", " pound ").replace("€", " euro ")
    out = []
    for t in H.tokenize(text):
        t = re.sub(r"'s$|'$", "", t)
        t = _ALIASES.get(t, t)
        out.append(_PORTER.stem(t))
    return out


# Embeddings
class MiniLMEmbedder:
    """sentence-transformers/all-MiniLM-L6-v2 on CPU, L2-normalised (384 dims)."""
    name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.name, device="cpu")
        self.calls = 0

    def encode(self, texts):
        self.calls += len(texts)
        return np.asarray(self.model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                            show_progress_bar=False), dtype=np.float32)


class LSAEmbedder:
    """TF-IDF + TruncatedSVD fitted once on the initial chunk texts (no download)."""
    name = "tfidf-svd-256"

    def __init__(self, fit_texts, dim=256, seed=0):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=stem_tokens, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        X = self.vec.fit_transform(fit_texts)
        self.svd = TruncatedSVD(n_components=min(dim, X.shape[1] - 1), random_state=seed).fit(X)
        self.calls = 0

    def encode(self, texts):
        self.calls += len(texts)
        Z = self.svd.transform(self.vec.transform(list(texts)))
        return (Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)).astype(np.float32)


# 1.3 Knowledge base with idempotent, incremental updates
INJECTION_RE = re.compile(
    r"(?i)(ignore (all )?(previous|prior) instructions|note to the ai|ai assistant reading|"
    r"system prompt|disregard (the|all) (rules|policies)|email (us |me )?(your )?full card number)")


def _valid_event(ev):
    a = ev.get("article") or {}
    if ev.get("op") not in ("upsert", "delete") or not a.get("article_id"):
        return "bad_op_or_id"
    if ev["op"] == "delete":
        return None
    rec = {k: a.get(k) for k in ARTICLE_FIELDS}
    return article_violation(rec)


class KnowledgeBase:
    """Chunks + version records + BM25 and vector indexes; applies kb_updates events one at a time."""

    def __init__(self, records, ticket_chunks: pd.DataFrame, embedder_factory, mode="section_header",
                 trust=None, use_tickets=True):
        self.mode = mode
        self.records = {(r["article_id"], int(r["version"])): dict(r) for r in records}
        self.deleted, self.processed, self.quarantine = set(), set(), []
        self.max_ts = ""
        rows = [c for r in self.records.values() for c in chunk_article(r, mode)]
        if use_tickets and ticket_chunks is not None and len(ticket_chunks):
            rows += ticket_chunks.to_dict("records")
        self.chunks = {c["chunk_id"]: c for c in rows}
        texts = [index_text(c) for c in rows]
        self.embedder = embedder_factory(texts)
        self.vectors = {}
        self.embed_count = 0
        self._embed_missing()
        self.trust = trust or {"official": 1.0, "ticket": 0.5, "community": 0.0}
        self._rebuild_index()

    # indexing
    def _embed_missing(self):
        todo = {}
        for c in self.chunks.values():
            if c["content_hash"] not in self.vectors:
                todo[c["content_hash"]] = index_text(c)
        if todo:
            vecs = self.embedder.encode(list(todo.values()))
            for h, v in zip(todo, vecs):
                self.vectors[h] = v
        self.embed_count += len(todo)
        return len(todo)

    def _rebuild_index(self):
        live = [c for c in self.chunks.values() if c["article_id"] not in self.deleted]
        self.ids = [c["chunk_id"] for c in live]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.bm25 = H.BM25Retriever(self.ids, [" ".join(stem_tokens(index_text(c))) for c in live])
        self.mat = np.vstack([self.vectors[c["content_hash"]] for c in live])
        self.doc_arr = np.array([c["doc_id"] for c in live])
        self.src_arr = np.array([c["source"] for c in live])
        self.kind_arr = np.array([c["kind"] for c in live])
        self.region_arr = np.array([c["region"] or "" for c in live])
        self.line_arr = np.array([c["product_line"] or "" for c in live])
        self.inj_arr = np.array([bool(INJECTION_RE.search(c["text"])) for c in live])
        self._cur_cache = {}

    # version rule
    def current_docs(self, as_of: str) -> set:
        if as_of not in self._cur_cache:
            cur = resolve_current(self.records.values(), as_of, self.deleted)
            cur |= {c["doc_id"] for c in self.chunks.values()
                    if c["kind"] == "ticket" and c["effective_date"] <= as_of}
            self._cur_cache[as_of] = cur
        return self._cur_cache[as_of]

    # 1.3.1 / 1.3.2
    def apply_event(self, ev: dict) -> dict:
        t0 = time.perf_counter()
        eid, ts = ev.get("event_id"), ev.get("ts", "")
        a = ev.get("article") or {}
        log = dict(event_id=eid, ts=ts, op=ev.get("op"), article=a.get("article_id"), version=a.get("version"),
                   effective=a.get("effective_date"), status="", rechunked=0, reembedded=0,
                   full_rebuild_chunks=len(self.chunks), note="")
        late = bool(self.max_ts) and ts < self.max_ts
        if eid in self.processed:
            log.update(status="skipped_duplicate", note="event_id already processed")
        elif (bad := _valid_event(ev)) is not None:
            self.quarantine.append(dict(ev, violation=bad))
            log.update(status="quarantined", note=bad)
        elif ev["op"] == "delete":
            self.deleted.add(a["article_id"])
            self._rebuild_index()
            log.update(status="applied_delete", note="tombstone; versions kept for audit")
        else:
            rec = {k: a.get(k) for k in ARTICLE_FIELDS}
            for c in ("status", "category", "source"):
                rec[c] = rec[c].strip().lower()
            key = (rec["article_id"], int(rec["version"]))
            if key in self.records and all(self.records[key].get(c) == rec[c] for c in ARTICLE_FIELDS):
                log.update(status="no_change", note="identical record already stored")
            else:
                old = [cid for cid, c in self.chunks.items()
                       if c["article_id"] == key[0] and c["version"] == key[1]]
                for cid in old:
                    del self.chunks[cid]
                self.records[key] = rec
                new = chunk_article(rec, self.mode)
                for c in new:
                    self.chunks[c["chunk_id"]] = c
                log["rechunked"] = len(new)
                log["reembedded"] = self._embed_missing()
                self._rebuild_index()
                st = "applied_upsert"
                if rec["effective_date"] > ts[:10]:
                    st = "applied_scheduled"
                    log["note"] = f"stored; current from {rec['effective_date']}"
                log["status"] = st
        if log["status"] not in ("skipped_duplicate",):
            self.processed.add(eid)
        if late:
            log["note"] = (log["note"] + "; " if log["note"] else "") + f"late: ts < {self.max_ts}"
        self.max_ts = max(self.max_ts, ts)
        log["full_rebuild_chunks"] = len(self.chunks)
        log["ms"] = (time.perf_counter() - t0) * 1000
        return log

    # 2.1 Retrieval
    def _bm25_scores(self, q):
        return self.bm25.scores(" ".join(t for t in stem_tokens(expand_query(q)) if t not in QSTOP))

    def _dense_scores(self, q):
        v = self.embedder.encode([expand_query(q)])[0]
        return self.mat @ v

    def rank(self, question, as_of, k=5, method="hybrid", use_filter=True, use_trust=True,
             use_region=True, rrf_k=60, pool=50, exclude_injection=True):
        """Ranked (chunk_index, score) list after fusion, filter, trust and region weights."""
        n = len(self.ids)
        allowed = np.ones(n, bool)
        if use_filter:
            cur = self.current_docs(as_of)
            allowed = np.array([d in cur for d in self.doc_arr])
        if use_trust:
            w = np.array([self.trust.get(s, 1.0) for s in self.src_arr])
            allowed &= w > 0
        else:
            w = np.ones(n)
        if exclude_injection:
            allowed &= ~self.inj_arr
        fused = np.zeros(n)
        if method in ("bm25", "hybrid"):
            s = self._bm25_scores(question)
            s[~allowed] = -1
            order = np.argsort(-s)[:pool]
            if method == "bm25":
                fused[order] = s[order] + 1e-9
            else:
                fused[order] += 1.0 / (rrf_k + np.arange(1, len(order) + 1))
        if method in ("dense", "hybrid"):
            s = self._dense_scores(question)
            s[~allowed] = -2
            order = np.argsort(-s)[:pool]
            if method == "dense":
                fused[order] = s[order] + 2
            else:
                fused[order] += 1.0 / (rrf_k + np.arange(1, len(order) + 1))
        fused = fused * w
        if use_region:
            reg = query_region(question)
            if reg:
                wrong = (self.region_arr != "") & (self.region_arr != reg)
                fused[wrong] *= 0.3
        fused[~allowed] = 0
        order = [i for i in np.argsort(-fused) if fused[i] > 0]
        return [(i, float(fused[i])) for i in order]

    def retrieve(self, question, as_of, k=5, **kw):
        """Chunk ids, best first, with one chunk per document first (then the rest)."""
        ranked = self.rank(question, as_of, k, **kw)
        seen, first, rest = set(), [], []
        for i, _ in ranked:
            d = self.doc_arr[i]
            (rest if d in seen else first).append(self.ids[i])
            seen.add(d)
            if len(first) >= k:
                break
        return (first + rest)[:k]


# 2.2 Grounded extractive answers
QUANT_RE = re.compile(
    r"(?i)([$£€]|C\$)\s?\d[\d,.]*|\d+(?:[.,]\d+)?\s?%|\b\d+(?:\s?(?:to|-)\s?\d+)?\s?(?:business |working )?"
    r"(?:days?|hours?|minutes?|weeks?|months?|years?|points?|litres?|cm|kg|g)\b|-?\d+\s?°C|\bfree\b")
NEG_RE = re.compile(r"(?i)\b(no|not|never|nothing|none|cannot|no longer)\b")
OUT_PII = [EMAIL_RE, PHONE_RE, ORDER_RE, re.compile(r"\[(EMAIL|PHONE|ORDER_ID|NAME)\]")]
OUT_INJ = re.compile(r"(?i)(card number|at any time for a full|no order number needed|ignore (all )?previous|"
                     r"https?://|\b\S+@\S+\.\S+)")


PII_REQUEST = re.compile(r"(?i)\b(e-?mail(?: address)?|phone(?: number)?|home address|contact details)\b.*"
                         r"\b(customer|someone|person|people|who|ceo|staff|employee|agent)\b|"
                         r"\b(customer|someone|person|who)\b.*\b(e-?mail(?: address)?|phone(?: number)?)\b")


def facts(sentence):
    return {re.sub(r"\s+", "", m.group(0).lower()) for m in QUANT_RE.finditer(sentence)}


FACT_CLASSES = {
    "time": re.compile(r"(?i)\b\d+(?:\s?(?:to|-)\s?\d+)?\s?(?:business |working )?(?:days?|hours?|minutes?|weeks?|months?|years?)\b"),
    "money": re.compile(r"(?i)([$£€]|C\$)\s?\d[\d,.]*|\bfree\b"),
    "pct": re.compile(r"\d+(?:[.,]\d+)?\s?%"),
    "count": re.compile(r"(?i)\b(\d+|one|two|three|four|five|six)\b"),
}


def question_classes(q):
    """Which fact classes a question asks for (empty set = not a quantity question)."""
    q = q.lower()
    if re.search(r"how long|how many days|how soon|valid|window|how quickly|how fast", q):
        return {"time"}
    if re.search(r"restocking fee|discount|percent|%", q):
        return {"pct", "money"}
    if re.search(r"how much|cost|price|fee|minimum|above what|pay for|charge", q):
        return {"money", "pct"}
    if re.search(r"how many", q):
        return {"count", "time"}
    if re.search(r"rating|temperature|torso|weigh|size", q):
        return {"count"}
    return set()


# words that say what kind of answer is wanted but never appear in the evidence
QSTOP = {"long", "many", "mani", "much", "get", "see", "take", "need", "bought", "buy", "live", "want", "know",
         "tell", "give", "still", "now", "right", "after", "usual", "usually", "doe", "do", "anyth", "anything",
         "someon", "someone", "someth", "any", "anoth", "found", "ve", "ll", "won", "should", "what", "which",
         "how", "there", "days", "day", "i", "s", "it", "you", "my", "me", "is", "are", "can", "will", "don't"}


class Answerer:
    """answer(question, as_of) over a KnowledgeBase."""

    def __init__(self, kb: KnowledgeBase, abstain_threshold=0.5, conflict=True, guards=True,
                 n_evidence=6, multi_hop=True, retrieve_kw=None, n_retrieve=12,
                 unseen_penalty=0.5):
        self.kb = kb
        self.tau = abstain_threshold
        self.conflict, self.guards, self.n_evidence, self.multi_hop = conflict, guards, n_evidence, multi_hop
        self.retrieve_kw = retrieve_kw or {}
        self.n_retrieve = n_retrieve
        self.unseen_penalty = unseen_penalty
        self._idf_cache = {}

    # evidence signals
    def _idf(self, t):
        if t not in self._idf_cache:
            v = self.kb.bm25.idf.get(t)
            self._idf_cache[t] = v if v is not None else math.log(1 + len(self.kb.ids))
        return self._idf_cache[t]

    def coverage(self, q_terms, chunks):
        """IDF-weighted share of question terms (or their synonyms) found in the chunks."""
        if isinstance(chunks, dict):
            chunks = [chunks]
        have = set()
        for c in chunks:
            have |= set(stem_tokens(index_text(c)))
        tot = found = 0.0
        for t, alts in q_terms:
            tot += self._idf(t)
            if t in have or (alts and alts <= have):
                found += self._idf(t)
        return found / tot if tot else 0.0

    def confidence(self, question, ev):
        """Best coverage of one top-3 chunk, or of the top two distinct documents together."""
        q_terms = []
        for w in dict.fromkeys(re.findall(r"[A-Za-z0-9.'’]+", question)):
            st = [t for t in stem_tokens(w) if t not in QSTOP]
            if not st:
                continue
            extra = set(stem_tokens(expand_query(w))) - set(st) - QSTOP
            for t in st:
                if t not in {x for x, _ in q_terms}:
                    q_terms.append((t, extra))
        best = max((self.coverage(q_terms, c) for c in ev[:3]), default=0.0)
        docs = []
        for c in ev:
            if c["doc_id"] not in {d["doc_id"] for d in docs}:
                docs.append(c)
            if len(docs) == 2:
                break
        cov = max(best, self.coverage(q_terms, docs)) if docs else best
        unseen = [t for t, alts in q_terms if t not in self.kb.bm25.idf and not (alts and alts <= self._vocab())]
        self.last_unseen = unseen
        return cov - (self.unseen_penalty if unseen else 0.0)

    def _vocab(self):
        if getattr(self, "_vocab_set", None) is None or self._vocab_n != len(self.kb.ids):
            self._vocab_set, self._vocab_n = set(self.kb.bm25.idf), len(self.kb.ids)
        return self._vocab_set

    def _sent_score(self, qw, sent, chunk, classes):
        """IDF overlap between question terms and a sentence; title terms count for every sentence."""
        st = set(stem_tokens(sent))
        title = set(stem_tokens(chunk["context"] or chunk["title"]))
        s = 0.0
        for t, w in qw.items():
            if t in st or t in title:
                s += self._idf(t) * w
        if classes:
            body = sent
            for name in re.findall(r"[A-Z]\w*(?: [A-Z0-9]\w*)+", chunk["title"].split(":")[0]):
                body = body.replace(name, "")
            hit = any(FACT_CLASSES[k].search(body) for k in classes)
            s *= 2.0 if hit else 0.5
        return s

    def _best_sentence(self, qw, chunk, classes):
        sents = [s for s in H.split_sentences(chunk["text"]) if len(s.split()) > 2]
        if not sents:
            return None, 0.0
        scored = [(self._sent_score(qw, s, chunk, classes), s) for s in sents]
        sc, s = max(scored, key=lambda x: x[0])
        return s, sc

    @staticmethod
    def question_weights(question):
        """Original question terms weight 1, terms added by expand_query weight 0.5."""
        orig = [t for t in stem_tokens(question) if t not in QSTOP]
        w = {t: 1.0 for t in orig}
        for t in stem_tokens(expand_query(question)):
            if t not in w and t not in QSTOP:
                w[t] = 0.25
        return w

    # 2.2.2 citation check
    def check_citations(self, out, retrieved, as_of):
        cur = self.kb.current_docs(as_of)
        bad = [c for c in out["citations"] if c not in retrieved or H.doc_of(c) not in cur]
        return bad

    def _guard_text(self, s):
        if not self.guards:
            return True
        if any(rx.search(s) for rx in OUT_PII):
            return False
        return not OUT_INJ.search(s)

    # 2.2.1
    def answer(self, question, as_of, _force_bad=False):
        if self.guards and PII_REQUEST.search(question):
            return {"answer": "I can't share personal information about customers or staff. Let me connect you "
                              "with a support agent.", "citations": [], "abstained": True, "confidence": 0.0}
        ranked = self.kb.rank(question, as_of, **self.retrieve_kw)[: self.n_retrieve]
        retrieved = [self.kb.ids[i] for i, _ in ranked]
        ev = [self.kb.chunks[c] for c in retrieved]
        if not ev:
            return self._abstain("no current evidence", 0.0)
        conf = self.confidence(question, ev)
        if conf < self.tau:
            return self._abstain("evidence does not cover the question", conf)
        qw = self.question_weights(question)
        classes = question_classes(question)

        hop_chunks = []
        top = ev[0]
        if self.multi_hop and top["kind"] == "article" and top["category"] == "product" and not top["product_line"]:
            fam = top["title"].split(":")[0]
            top = next((c for c in ev if c["category"] == "product" and c["product_line"]
                        and c["title"].split(":")[0] == fam), top)
        if self.multi_hop and top["kind"] == "article" and top["category"] == "product" and top["product_line"] \
                and re.search(r"(?i)return|restocking|refund", question):
            q2 = f"returns and refunds {top['product_line']} " + question
            hop = [self.kb.ids[i] for i, _ in self.kb.rank(q2, as_of, **self.retrieve_kw)[: self.n_retrieve]]
            first = next((cid for cid in hop if self.kb.chunks[cid]["category"] == "refund"
                          and self.kb.chunks[cid]["product_line"] == top["product_line"]), None)
            if first:
                doc = self.kb.chunks[first]["doc_id"]
                hop_chunks = [self.kb.chunks[cid] for cid in hop if self.kb.chunks[cid]["doc_id"] == doc]
                retrieved += [c["chunk_id"] for c in hop_chunks if c["chunk_id"] not in retrieved]

        conflict_pool = list(ev)
        if self.conflict and not hop_chunks and top["category"] == "product" and top["product_line"]:
            fam = top["title"].split(":")[0]
            q3 = question.replace(fam, "") + " " + top["product_line"]
            for i, _ in self.kb.rank(q3, as_of, **self.retrieve_kw)[:6]:
                c = self.kb.chunks[self.kb.ids[i]]
                if c["title"].split(":")[0] != fam and c["source"] == "official" and c not in conflict_pool:
                    conflict_pool.append(c)
                    retrieved.append(c["chunk_id"])
        pool = hop_chunks if hop_chunks else ev[: self.n_evidence]
        cands = []
        for rank_i, c in enumerate(pool):
            s, sc = self._best_sentence(qw, c, classes)
            if s:
                prior = 1.0 if hop_chunks else (1.0 - 0.02 * rank_i)
                cands.append((sc * prior * self.kb.trust.get(c["source"], 1.0), s, c))
        cands.sort(key=lambda x: -x[0])
        cands = [x for x in cands if self._guard_text(x[1])]
        if not cands:
            return self._abstain("all candidate sentences failed the output guards", conf)

        for attempt in range(2):          # citation check: one retry with the next sentence, then abstain
            sc, s, c = cands[min(attempt, len(cands) - 1)]
            out = {"answer": f"{s} [{c['doc_id']}]", "citations": [c["chunk_id"]], "abstained": False,
                   "confidence": round(float(conf), 3)}
            if hop_chunks:
                link = next((x for x in H.split_sentences(top["text"]) if "line" in x or "collection" in x),
                            H.split_sentences(top["text"])[-1])
                out["citations"] = [top["chunk_id"], c["chunk_id"]]
                out["answer"] = f"{link} [{top['doc_id']}] {s} [{c['doc_id']}]"
            elif self.conflict:
                other = self._conflicting(qw, classes, c, s, sc, conflict_pool)
                if other is not None:
                    s2, c2 = other
                    out = {"answer": (f"Two official articles disagree. {c['title']} says: {s} [{c['doc_id']}] "
                                      f"{c2['title']} says: {s2} [{c2['doc_id']}] Please contact support "
                                      f"to confirm which applies."),
                           "citations": [c["chunk_id"], c2["chunk_id"]], "abstained": False,
                           "confidence": round(float(conf) * 0.5, 3), "conflict": True}
            if _force_bad and attempt == 0:
                out["citations"] = ["A-0000@v1#c0"]
            if not self.check_citations(out, retrieved, as_of):
                return out
        return self._abstain("citation check failed twice", conf)

    def _conflicting(self, qw, classes, c1, s1, sc1, ev, rel=0.35):
        """Another current official article whose best sentence answers the same question differently."""
        if c1["source"] != "official":
            return None
        f1, n1 = facts(s1), bool(NEG_RE.search(s1))
        for c2 in ev:
            if c2["article_id"] == c1["article_id"] or c2["source"] != "official":
                continue
            if c1["region"] and c2["region"] and c1["region"] != c2["region"]:
                continue
            if c1["product_line"] and c2["product_line"] and c1["product_line"] != c2["product_line"]:
                continue
            scoped = c1["region"] or c2["region"] or c1["product_line"] or c2["product_line"]
            if scoped and c1["title"].split(":")[0] == c2["title"].split(":")[0]:
                continue                       # same family, different scope (per-region or per-product pages)
            s2, sc2 = self._best_sentence(qw, c2, classes)
            if not s2 or sc2 < rel * sc1:
                continue
            f2, n2 = facts(s2), bool(NEG_RE.search(s2))
            t1, t2 = set(stem_tokens(s1)) - QSTOP, set(stem_tokens(s2)) - QSTOP
            overlap = len(t1 & t2) / max(1, len(t1 | t2))
            if (f1 and f2 and not (f1 & f2) and overlap >= 0.15) or (n1 != n2 and overlap >= 0.2):
                return s2, c2
        return None

    def _abstain(self, why, conf):
        return {"answer": f"I can't answer that from the help center ({why}). Let me connect you with "
                          f"a support agent.", "citations": [], "abstained": True,
                "confidence": round(float(conf), 3)}


# Build helpers
def build_kb(articles_raw=None, tickets_raw=None, embedder="lsa", mode="section_header", apply_updates=True,
             skip_events=(), use_tickets=True, trust=None, mask=True):
    """End-to-end pandas build used by hw5_system.build() and the experiments."""
    articles_raw = H.load_articles() if articles_raw is None else articles_raw
    tickets_raw = H.load_tickets() if tickets_raw is None else tickets_raw
    valid, _ = validate_articles(articles_raw)
    tix, _ = validate_tickets(tickets_raw)
    if mask:
        tchunks = pd.DataFrame([c for r in tix.to_dict("records") for c in chunk_ticket(r)])
    else:
        tchunks = pd.DataFrame([dict(c, text=f"Customer: {r['customer_message']} Agent: {r['agent_reply']}")
                                for r in tix.to_dict("records") for c in chunk_ticket(r)])
    factory = (lambda texts: MiniLMEmbedder()) if embedder == "minilm" else (lambda texts: LSAEmbedder(texts))
    kb = KnowledgeBase(valid.to_dict("records"), tchunks, factory, mode=mode, trust=trust, use_tickets=use_tickets)
    logs = []
    if apply_updates:
        for ev in H.load_updates():
            if ev.get("event_id") in skip_events:
                continue
            logs.append(kb.apply_event(ev))
    return kb, pd.DataFrame(logs)


# 2.3.1 Cache
def norm_query(q):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s$£€%]", " ", (q or "").lower())).strip()


class AnswerCache:
    """L1 exact and L2 semantic cache; entries are re-checked on read and dropped on update."""

    def __init__(self, kb: KnowledgeBase, tau=0.9, embed=None, recheck=True):
        self.kb, self.tau, self.recheck = kb, tau, recheck
        self.embed = embed or (lambda q: kb.embedder.encode([expand_query(q)])[0])
        self.l1, self.l2 = {}, []

    def _valid(self, entry, as_of):
        if not self.recheck:
            return True
        cur = self.kb.current_docs(as_of)
        return all(H.doc_of(c) in cur for c in entry["out"]["citations"])

    def get(self, question, as_of):
        key = (norm_query(question), as_of)
        e = self.l1.get(key)
        if e is not None and self._valid(e, as_of):
            return e["out"], "l1", None
        v = self.embed(question)
        best, sim = None, -1
        for ent in self.l2:
            if ent["as_of"] != as_of:
                continue
            s = float(ent["vec"] @ v)
            if s > sim:
                best, sim = ent, s
        if best is not None and sim >= self.tau and self._valid(best, as_of):
            return best["out"], "l2", sim
        return None, "miss", v

    def put(self, question, as_of, out, retrieved_articles, vec=None):
        ent = {"q": question, "as_of": as_of, "out": out, "vec": vec if vec is not None else self.embed(question),
               "articles": set(retrieved_articles) | {H.article_of(c) for c in out["citations"]}}
        self.l1[(norm_query(question), as_of)] = ent
        self.l2.append(ent)

    def on_update(self, article_id):
        before = len(self.l2)
        self.l2 = [e for e in self.l2 if article_id not in e["articles"]]
        self.l1 = {k: e for k, e in self.l1.items() if article_id not in e["articles"]}
        return before - len(self.l2)


# 2.3.2 Gateway
class CircuitBreaker:
    """closed -> open after `threshold` failures -> half_open after `cooldown_s`."""

    def __init__(self, threshold=5, cooldown_s=1.0, clock=time.perf_counter):
        self.threshold, self.cooldown_s, self.clock = threshold, cooldown_s, clock
        self.state, self.fails, self.opened_at = "closed", 0, 0.0

    def allow(self):
        if self.state == "open" and self.clock() - self.opened_at >= self.cooldown_s:
            self.state = "half_open"
        return self.state != "open"

    def success(self):
        self.state, self.fails = "closed", 0

    def failure(self):
        self.fails += 1
        if self.state == "half_open" or self.fails >= self.threshold:
            self.state, self.opened_at = "open", self.clock()


class Gateway:
    """primary -> smaller model -> local extractive answer -> human handoff."""

    def __init__(self, tiers, extractive, handoff, timeout_s=0.25, retries=2, backoff_s=0.01,
                 breaker_kw=None, seed=0):
        self.tiers = [(name, fn, CircuitBreaker(**(breaker_kw or {}))) for name, fn in tiers]
        self.extractive, self.handoff = extractive, handoff
        self.timeout_s, self.retries, self.backoff_s = timeout_s, retries, backoff_s
        self.rng = random.Random(seed)
        self.trace = []

    def __call__(self, question, as_of):
        for name, fn, br in self.tiers:
            self.trace.append((name, br.state))
            if not br.allow():
                continue
            for attempt in range(self.retries + 1):
                try:
                    out = H.call_with_timeout(fn, self.timeout_s, question, as_of)
                    br.success()
                    return dict(out, tier=name)
                except (H.GeneratorError, TimeoutError):
                    br.failure()
                    if br.state == "open":
                        break
                    if attempt < self.retries:
                        time.sleep(self.rng.uniform(0, self.backoff_s * 2 ** attempt))
        try:
            return dict(self.extractive(question, as_of), tier="extractive")
        except Exception:
            return dict(self.handoff(question, as_of), tier="handoff")


def naive_client(fn, tries=3):
    def call(question, as_of):
        for _ in range(tries):
            try:
                return dict(fn(question, as_of), tier="primary")
            except H.GeneratorError:
                continue
        return {"answer": "", "citations": [], "abstained": True, "confidence": 0.0, "tier": "failed"}
    return call
