"""Citi Bike station-activity assistant (Q3): keyed router, hybrid retrieval fallback, freshness filter."""
import calendar
import datetime as dt
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ROOT))
import hw5lib as H  # noqa: E402
import northbeam as N  # noqa: E402

PROC = os.path.join(ROOT, "data", "processed")
PUBLISH_LAG_DAYS = 7
WINDOW = ("2025-10", "2026-09")      # months covered by the twelve downloaded files
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})


def published_on(month: str) -> str:
    y, m = map(int, month.split("-"))
    last = dt.date(y, m, calendar.monthrange(y, m)[1])
    return (last + dt.timedelta(days=PUBLISH_LAG_DAYS)).isoformat()


def month_label(month):
    y, m = map(int, month.split("-"))
    return f"{calendar.month_name[m]} {y}"


def norm_name(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ").replace("street", "st").replace("avenue", "ave")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


# Ingestion of the processed tables into documents
def validate_station_month(sm: pd.DataFrame):
    rules = {
        "missing_station_id": sm["station_id"].isna() | (sm["station_id"].astype(str).str.strip() == ""),
        "missing_name": sm["name"].isna(),
        "bad_month": ~sm["month"].astype(str).str.match(r"^20\d\d-(0[1-9]|1[0-2])$"),
        # trips that start before the first file's month (late-night spill-over into the October file)
        "outside_file_window": ~sm["month"].astype(str).between(WINDOW[0], WINDOW[1]),
        "nonpositive_starts": sm["starts"] <= 0,
        "share_out_of_range": ~sm["member_share"].between(0, 1) | ~sm["ebike_share"].between(0, 1),
    }
    viol = pd.Series(None, index=sm.index, dtype=object)
    for name, mask in rules.items():
        viol = viol.where(viol.notna() | ~mask, name)
    return sm[viol.isna()].copy(), sm[viol.notna()].assign(violation=viol[viol.notna()])


def build_docs(sm, names, days):
    docs = []
    for r in sm.itertuples():
        ml = month_label(r.month)
        text = (f"{r.name} (station {r.station_id}), {ml}: {int(r.starts):,} trips started and "
                f"{int(r.ends):,} trips ended at this station. "
                f"Members made {r.member_share:.0%} of the trips that started here in {ml}. "
                f"Electric bikes made {r.ebike_share:.0%} of those trips. "
                f"The median trip that started here lasted {r.median_min:.1f} minutes.")
        docs.append(dict(doc_id=f"SM-{r.station_id}@{r.month}", kind="station_month", station_id=r.station_id,
                         month=r.month, current_from=published_on(r.month), title=f"{r.name} {ml}", text=text))
    for sid, g in names.sort_values("first_month").groupby("station_id"):
        for k, r in enumerate(g.itertuples(), 1):
            text = (f"Station {sid} was listed as {r.name} from {month_label(r.first_month)} to "
                    f"{month_label(r.last_month)}.")
            if len(g) > 1:
                text += " The station id stayed the same when the name changed."
            docs.append(dict(doc_id=f"ST-{sid}@v{k}", kind="station_name", station_id=sid, month=r.first_month,
                             current_from=published_on(r.first_month), title=r.name, text=text))
    for r in days.itertuples():
        d = dt.date.fromisoformat(str(r.date))
        lab = f"{calendar.day_name[d.weekday()]}, {calendar.month_name[d.month]} {d.day}, {d.year}"
        text = f"On {lab} ({d.isoformat()}), riders took {int(r.trips):,} Citi Bike trips; members made {r.member_share:.0%} of them."
        if pd.notna(r.TMAX):
            text += (f" Central Park reached a high of {r.TMAX:.1f}°C and a low of {r.TMIN:.1f}°C"
                     f" with {r.PRCP:.1f} mm of precipitation.")
        else:
            text += " NOAA has no Central Park weather record for this day."
        docs.append(dict(doc_id=f"D-{d.isoformat()}", kind="day", station_id=None, month=d.isoformat()[:7],
                         current_from=published_on(d.isoformat()[:7]), title=lab, text=text))
    return pd.DataFrame(docs)


# Query path
METRICS = [
    ("ends", r"\b(ended|end|arriv\w*|dropped off|finished)\b"),
    ("member", r"\b(member|members|membership share|casual)\b"),
    ("ebike", r"\b(e-?bikes?|electric)\b"),
    ("median", r"\b(median|typical|how long|duration|minutes)\b"),
    ("weather", r"\b(temperature|weather|rain|precipitation|hot|cold|high of)\b"),
    ("starts", r"\b(trips?|rides?|started|departures?|left from|start)\b"),
]
METRIC_SENTENCE = {"starts": 0, "ends": 0, "member": 1, "ebike": 2, "median": 3}
OUT_OF_SCOPE = re.compile(r"(?i)\b(price|cost|membership fee|how many bikes are|available now|right now|"
                          r"docks? free|jersey city|hoboken|boston|chicago|stolen|accident|injur)\w*")


class CitiBikeAssistant:
    def __init__(self, proc_dir=PROC, router=True, freshness=True, abstain=True, method="hybrid"):
        sm = pd.read_parquet(os.path.join(proc_dir, "station_month.parquet"))
        sm["station_id"] = sm["station_id"].astype(str)
        self.sm, self.quarantine = validate_station_month(sm)
        names = pd.read_csv(os.path.join(proc_dir, "station_names.csv"), dtype={"station_id": str})
        self.names = names[names["station_id"].isin(set(self.sm["station_id"]))]
        days = pd.read_csv(os.path.join(proc_dir, "days.csv"))
        days = days[days["date"].astype(str).str[:7].between(*WINDOW)]
        self.names = self.names.assign(first_month=self.names["first_month"].clip(lower=WINDOW[0]))
        self.docs = build_docs(self.sm, self.names, days)
        self.by_id = self.docs.set_index("doc_id").to_dict("index")
        self.router, self.freshness, self.abstain, self.method = router, freshness, abstain, method
        texts = [f"{t} {x}" for t, x in zip(self.docs["title"], self.docs["text"])]
        self.ids = (self.docs["doc_id"] + "#c0").tolist()
        self.bm25 = H.BM25Retriever(self.ids, [" ".join(N.stem_tokens(t)) for t in texts])
        self.emb = N.LSAEmbedder(texts, dim=128)
        self.mat = self.emb.encode(texts)
        self.cur_from = self.docs["current_from"].to_numpy()
        # name index: normalised name -> station ids (renamed stations have several names)
        self.name_index = {}
        for r in self.names.itertuples():
            self.name_index.setdefault(norm_name(r.name), set()).add(r.station_id)
        self.months = sorted(self.sm["month"].unique())
        self.days = set(days["date"].astype(str))

    # parsing used by the router
    def find_station(self, q):
        nq = f" {norm_name(q)} "
        hits = [(len(n), n) for n in self.name_index if f" {n} " in nq]
        if not hits:
            return None, None
        n = max(hits)[1]
        ids = self.name_index[n]
        return (sorted(ids)[0] if len(ids) == 1 else None), n

    def find_month(self, q, as_of):
        ql = q.lower()
        if re.search(r"\b(last|latest|most recent) month\b", ql):
            avail = [m for m in self.months if published_on(m) <= as_of]
            return avail[-1] if avail else "none", True
        m = re.search(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?\s+(20\d\d)\b", ql)
        if m:
            return f"{int(m.group(2)):04d}-{MONTHS[m.group(1)]:02d}", False
        m = re.search(r"\b(20\d\d)-(0[1-9]|1[0-2])\b(?!-)", ql)
        if m:
            return f"{m.group(1)}-{m.group(2)}", False
        return None, False

    def find_day(self, q):
        m = re.search(r"\b(20\d\d-\d\d-\d\d)\b", q)
        if m:
            return m.group(1)
        m = re.search(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?\s+(\d{1,2}),?\s+(20\d\d)\b", q.lower())
        if m:
            return f"{int(m.group(3)):04d}-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
        return None

    @staticmethod
    def metric(q):
        for name, rx in METRICS:
            if re.search(rx, q.lower()):
                return name
        return "starts"

    # answers
    def _abstain(self, why, conf=0.0):
        return {"answer": f"I can't answer that from the Citi Bike records ({why}).", "citations": [],
                "abstained": True, "confidence": conf}

    def _from_doc(self, doc_id, metric, conf):
        d = self.by_id[doc_id]
        sents = H.split_sentences(d["text"])
        if d["kind"] == "station_month":
            s = sents[METRIC_SENTENCE.get(metric, 0)]
        elif d["kind"] == "day":
            s = sents[-1] if metric == "weather" and len(sents) > 1 else sents[0]
        else:
            s = " ".join(sents)
        return {"answer": f"{s} [{doc_id}]", "citations": [doc_id + "#c0"], "abstained": False,
                "confidence": round(float(conf), 3)}

    def answer(self, question, as_of):
        if self.abstain and OUT_OF_SCOPE.search(question):
            return self._abstain("the records hold completed trips per station and day, not this")
        if self.router:
            out = self._route(question, as_of)
            if out is not None:
                return out
        return self._retrieve_answer(question, as_of)

    def _route(self, q, as_of):
        metric = self.metric(q)
        day = self.find_day(q)
        if day:
            if day not in self.days:
                return self._abstain(f"no records for {day}")
            if self.freshness and published_on(day[:7]) > as_of:
                return self._abstain(f"{month_label(day[:7])} is not published until {published_on(day[:7])}")
            return self._from_doc(f"D-{day}", metric, 1.0)
        sid, matched = self.find_station(q)
        month, relative = self.find_month(q, as_of)
        if matched is None:
            if re.search(r"(?i)\b(station|dock|corner|st|ave|&)\b", q) and self.abstain:
                return self._abstain("no station with that name")
            return None
        if sid is None:
            ids = sorted(self.name_index[matched])
            return self._abstain(f"{len(ids)} stations share that name ({', '.join(ids)})", 0.2)
        if month is None:
            if re.search(r"(?i)\b(renamed|called|name|listed)\b", q):
                vs = [d for d in self.by_id if d.startswith(f"ST-{sid}@")]
                cur = [d for d in vs if self.by_id[d]["current_from"] <= as_of] or vs
                return self._from_doc(cur[-1], metric, 1.0)
            return None
        if month == "none" or month not in self.months:
            return self._abstain(f"no published data for {month}")
        if self.freshness and published_on(month) > as_of:
            return self._abstain(f"{month_label(month)} is not published until {published_on(month)}")
        doc = f"SM-{sid}@{month}"
        if doc not in self.by_id:
            return self._abstain(f"station {sid} has no trips in {month_label(month)}")
        return self._from_doc(doc, metric, 1.0)

    def retrieve(self, question, as_of, k=5):
        qs = " ".join(N.stem_tokens(question))
        b = self.bm25.scores(qs)
        allowed = (self.cur_from <= as_of) if self.freshness else np.ones(len(self.ids), bool)
        if self.method == "bm25":
            fused = np.where(allowed, b, -1)
        else:
            d = self.mat @ self.emb.encode([question])[0]
            fused = np.zeros(len(self.ids))
            for s in (b, d):
                s = np.where(allowed, s, -9)
                order = np.argsort(-s)[:100]
                fused[order] += 1.0 / (60 + np.arange(1, len(order) + 1))
            fused[~allowed] = 0
        top = np.argsort(-fused)[:k]
        return [self.ids[i] for i in top if fused[i] > 0]

    def _retrieve_answer(self, q, as_of):
        ids = self.retrieve(q, as_of, 5)
        if not ids:
            return self._abstain("no current document")
        qt = set(N.stem_tokens(q))
        top = self.by_id[H.doc_of(ids[0])]
        have = set(N.stem_tokens(top["title"] + " " + top["text"]))
        conf = len(qt & have) / max(1, len(qt))
        if self.abstain and conf < 0.5:
            return self._abstain("the best record does not match the question", conf)
        return self._from_doc(H.doc_of(ids[0]), self.metric(q), conf)
