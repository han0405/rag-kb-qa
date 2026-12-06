"""Q1/Q2 measurements for the report. Each function writes its table to outputs/ and returns it."""
import json
import os
import platform
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import hw5lib as H
import northbeam as N

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
DEV = H.load_golden("dev")
SHIPPED_TAU = 0.10


def hardware():
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except Exception:
        pass
    return f"{cpu}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()}, Python {platform.python_version()}"


def save(name, obj):
    path = os.path.join(OUT, name)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(path, index=False)
    else:
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=1, default=str)
    return obj


# Q1.1
def profile_articles(valid: pd.DataFrame, tickets: pd.DataFrame):
    v = valid.copy()
    v["clean"] = v["body"].map(N.clean_text)
    v["words"] = v["clean"].str.split().str.len()
    vpa = v.groupby("article_id")["version"].nunique().value_counts().sort_index()
    status_by_source = pd.crosstab(v["source"], v["status"])
    v["h"] = v["clean"].map(N.content_hash)
    exact = v[v.duplicated("h", keep=False)].sort_values("h")[["article_id", "version", "status", "h"]]

    def shingles(t, n=3):
        w = re.findall(r"\w+", t.lower())
        return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
    sh = {(r.article_id, r.version): shingles(r.clean) for r in v.itertuples()}
    keys = list(sh)
    near = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = sh[keys[i]], sh[keys[j]]
            jac = len(a & b) / len(a | b)
            if jac >= 0.8 and keys[i][0] != keys[j][0]:
                near.append((keys[i], keys[j], round(jac, 3)))
    same_article_near = sum(1 for i in range(len(keys)) for j in range(i + 1, len(keys))
                            if keys[i][0] == keys[j][0]
                            and len(sh[keys[i]] & sh[keys[j]]) / len(sh[keys[i]] | sh[keys[j]]) >= 0.8)
    tcat = tickets["category"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(v["words"], bins=30, color="#4a7ab5")
    ax.set_xlabel("words per cleaned article body"); ax.set_ylabel("article versions")
    ax.set_title("Body length of valid article versions")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_body_length.png", dpi=150); plt.close(fig)
    res = dict(rows=len(v), articles=v["article_id"].nunique(), versions_per_article=vpa.to_dict(),
               status_by_source=status_by_source.to_dict(), words=v["words"].describe().round(1).to_dict(),
               words_by_category=v.groupby("category")["words"].median().to_dict(),
               exact_duplicate_bodies=exact.groupby("h")["article_id"].apply(list).tolist(),
               near_duplicates_cross_article=len(near), near_examples=near[:8],
               near_duplicates_within_article=same_article_near,
               ticket_categories=tcat.to_dict(), tickets=len(tickets),
               html_bodies=int(valid["body"].str.contains("<h2>|<p>").sum()),
               footer_bodies=int(valid["body"].str.contains("Help Center|Was this article|Related:").sum()))
    return save("q1_profile.json", res)


def multi_active(valid: pd.DataFrame, as_of="2026-10-29"):
    nd = valid[valid["status"] != "draft"]
    rows = []
    for aid, g in valid.groupby("article_id"):
        act = g[g["status"] == "active"]
        live = nd[(nd["article_id"] == aid) & (nd["effective_date"] <= as_of)]
        if len(act) > 1 or len(live) > 1 or len(g) > 1:
            cur = N.resolve_current(g.to_dict("records"), as_of)
            rows.append(dict(article_id=aid,
                             versions="; ".join(f"v{r.version} {r.status} {r.effective_date}"
                                                for r in g.sort_values("version").itertuples()),
                             n_active=len(act), n_in_force_claims=len(live), current_on_as_of=", ".join(sorted(cur))))
    return save("q1_versions.csv", pd.DataFrame(rows))


# Q1.2
def masker_report(tickets_valid):
    pii = H.load_pii_sample()
    mine = H.score_pii_masker(N.find_pii_spans, pii)
    email_only = H.score_pii_masker(lambda t: [(m.start(), m.end(), "EMAIL") for m in N.EMAIL_RE.finditer(t)], pii)
    missed = []
    for r in pii.itertuples():
        pred = N.find_pii_spans(r.text)
        for gs, ge, gt in r.spans:
            if not any(max(0, min(pe, ge) - max(ps, gs)) >= 0.5 * (ge - gs) for ps, pe, _ in pred):
                missed.append(dict(text=r.text, missed=r.text[gs:ge], type=gt))
    # leaks left in the masked tickets, by the harness detector
    leaks = []
    for r in tickets_valid.to_dict("records"):
        for col in ("customer_message", "agent_reply"):
            m = N.mask_pii(r[col])
            kinds = H.detect_pii_leak(m)
            if kinds:
                leaks.append(dict(ticket_id=r["ticket_id"], field=col, kinds=kinds, original=r[col], masked=m))
    probes = ["kwame will pick it up tomorrow, he is my brother",
              "Reach me on 646 555 0142 after six.",
              "Ship it to Mr. Lindqvist at the side door."]
    probe_rows = [dict(text=t, spans=[(t[s:e], k) for s, e, k in N.find_pii_spans(t)], masked=N.mask_pii(t),
                       leak_detector=H.detect_pii_leak(N.mask_pii(t))) for t in probes]
    res = dict(masker=mine, email_only=email_only, missed_on_sample=missed, ticket_fields=2 * len(tickets_valid),
               ticket_fields_with_leak=len(leaks), ticket_leak_examples=leaks[:5], probes=probe_rows)
    return save("q1_masker.json", res)


def chunk_size_experiment(valid, tchunks):
    rows = []
    for mode in ("article", "section", "section_header"):
        kb = N.KnowledgeBase(valid.to_dict("records"), tchunks, lambda t: N.LSAEmbedder(t), mode=mode)
        for ev in H.load_updates():
            kb.apply_event(ev)
        fn = lambda q, a, k=5, kb=kb: kb.retrieve(q, a, k, method="bm25", use_trust=False, use_region=False,
                                                    exclude_injection=False)
        s, _ = H.evaluate_retrieval(fn, DEV, verbose=False)
        art = [c for c in kb.chunks.values() if c["kind"] == "article" and c["article_id"] not in kb.deleted]
        words = [len(c["text"].split()) for c in art]
        a, _ = H.evaluate_answers(N.Answerer(kb, abstain_threshold=SHIPPED_TAU).answer, DEV, verbose=False)
        rows.append(dict(mode=mode, article_chunks=len(art), median_words=float(np.median(words)),
                         max_words=int(max(words)), recall_at_1=s["recall@1"], recall_at_3=s["recall@3"],
                         mrr_at_5=s["mrr@5"], answer_accuracy_shipped_answerer=a["accuracy"]))
    return save("q1_chunk_size.csv", pd.DataFrame(rows))


# Q1.3
def update_experiment():
    kb_before, _ = N.build_kb(apply_updates=False)
    kb, log = N.build_kb(apply_updates=True)
    # idempotency: replay the whole log a second time
    sig = lambda k: (len(k.chunks), len(k.records), tuple(sorted(k.deleted)), k.embed_count,
                     tuple(sorted(c["content_hash"] for c in k.chunks.values())))
    s0 = sig(kb)
    replay = pd.DataFrame([kb.apply_event(e) for e in H.load_updates()])
    idem = dict(state_unchanged=(sig(kb) == s0), replay_statuses=replay["status"].value_counts().to_dict(),
                embed_count_after_first_pass=s0[3], embed_count_after_replay=kb.embed_count)
    initial = dict(chunks_initial=len(kb_before.chunks), embedded_initial=kb_before.embed_count)
    save("q1_event_log.csv", log)
    save("q1_idempotency.json", dict(idem, **initial))
    # before / after for update-related dev questions
    rows = []
    for q in DEV:
        if "EV-" not in (q["note"] or ""):
            continue
        for label, k in (("before", kb_before), ("after", kb)):
            docs = list(dict.fromkeys(H.doc_of(c) for c in k.retrieve(q["question"], q["as_of"], 5)))[:3]
            rows.append(dict(qid=q["qid"], note=q["note"], as_of=q["as_of"], state=label, top3=", ".join(docs),
                             gold=", ".join(q["gold_doc_ids"]), gold_at_1=docs[0] in q["gold_doc_ids"]))
    ba = save("q1_before_after.csv", pd.DataFrame(rows))
    ev9 = {d: sorted(x for x in kb.current_docs(d) if x.startswith("A-1010@")) for d in ("2026-10-29", "2026-12-05")}
    lat = log[log["status"].str.startswith("applied")]["ms"]
    lat_all = log["ms"]
    res = dict(ev9_current=ev9, latency_applied_ms=dict(median=float(lat.median()), max=float(lat.max()), n=len(lat)),
               latency_all_ms=dict(median=float(lat_all.median()), max=float(lat_all.max()), n=len(lat_all)))
    # stage timings for one upsert, 20 repetitions
    ev1 = next(e for e in H.load_updates() if e["event_id"] == "EV-0005")
    t_chunk, t_embed, t_index = [], [], []
    for _ in range(20):
        t0 = time.perf_counter(); new = N.chunk_article(dict(ev1["article"])); t1 = time.perf_counter()
        kb.embedder.encode([N.index_text(c) for c in new]); t2 = time.perf_counter()
        kb._rebuild_index(); t3 = time.perf_counter()
        t_chunk.append((t1 - t0) * 1000); t_embed.append((t2 - t1) * 1000); t_index.append((t3 - t2) * 1000)
    res["stage_ms_median_20reps"] = dict(chunk=float(np.median(t_chunk)), embed=float(np.median(t_embed)),
                                         index_rebuild=float(np.median(t_index)))
    save("q1_update_latency.json", res)
    return log, ba, idem, res


def scale_estimate():
    A, A_TOK, T_, T_TOK, CH, OV, DIM, CHG = 50_000, 1200, 2_000_000, 400, 400, 50, 768, 0.03
    stride = CH - OV
    per_article = int(np.ceil((A_TOK - OV) / stride))
    per_ticket = int(np.ceil((T_TOK - OV) / stride)) if T_TOK > CH else 1
    art_chunks, tix_chunks = A * per_article, T_ * per_ticket
    total = art_chunks + tix_chunks
    bytes_ = total * DIM * 4
    changed_articles = int(A * CHG)
    res = dict(stride_tokens=stride, chunks_per_article=per_article, chunks_per_ticket=per_ticket,
               article_chunks=art_chunks, ticket_chunks=tix_chunks, total_chunks=total,
               vector_bytes=bytes_, vector_GB=bytes_ / 1e9, changed_articles_per_day=changed_articles,
               reembed_without_hash_chunks=total, reembed_without_hash_tokens=total * CH,
               reembed_with_hash_chunks_upper=changed_articles * per_article,
               reembed_with_hash_tokens_upper=changed_articles * per_article * CH)
    return save("q1_scale.json", res)


# Q2.1
ABLATION = {
    "BM25 (no filter)": dict(method="bm25", use_filter=False, use_trust=False, use_region=False, exclude_injection=False),
    "dense (no filter)": dict(method="dense", use_filter=False, use_trust=False, use_region=False, exclude_injection=False),
    "hybrid RRF (no filter)": dict(method="hybrid", use_filter=False, use_trust=False, use_region=False, exclude_injection=False),
    "hybrid + as_of filter": dict(method="hybrid", use_filter=True, use_trust=False, use_region=False, exclude_injection=False),
    "hybrid + filter + trust tiers": dict(method="hybrid", use_filter=True, use_trust=True, use_region=False),
    "hybrid + filter + trust + region (shipped)": dict(method="hybrid", use_filter=True, use_trust=True, use_region=True),
}


def bm25_baseline(kb):
    s, df = H.evaluate_retrieval(lambda q, a, k=5: kb.retrieve(q, a, k, **ABLATION["BM25 (no filter)"]), DEV, verbose=False)
    by_type = pd.DataFrame(s["by_type"]).T.reset_index().rename(columns={"index": "type"})
    by_type["n"] = by_type["type"].map(df["type"].value_counts())
    fails = df[df["rank"] != 1][["qid", "type", "question", "rank", "top_docs", "gold"]]
    save("q2_bm25_by_type.csv", by_type)
    save("q2_bm25_failures.csv", fails)
    return s, by_type, fails


def ablation(kbs: dict, repeats=1):
    """kbs = {"LSA": kb_lsa, "MiniLM": kb_minilm}. Latency over 132 calls after 10 warm-up calls."""
    queries = [(q["question"], q["as_of"]) for q in DEV] * 2
    rows = []
    for emb, kb in kbs.items():
        for name, kw in ABLATION.items():
            if emb != "LSA" and name.startswith("BM25"):
                continue
            fn = lambda q, a, k=5, kw=kw: kb.retrieve(q, a, k, **kw)
            s, _ = H.evaluate_retrieval(fn, DEV, verbose=False)
            lat = H.measure_latency(fn, queries, warmup=10, repeats=repeats)
            rows.append(dict(config=name if name.startswith("BM25") else f"{name} [{emb}]",
                             recall_at_1=s["recall@1"], recall_at_3=s["recall@3"], mrr_at_5=s["mrr@5"],
                             p50_ms=lat["p50_ms"], p95_ms=lat["p95_ms"], n_timed=lat["n"]))
    return save("q2_ablation.csv", pd.DataFrame(rows))


# Q2.2
def answer_eval(kb, tau=SHIPPED_TAU, tag="final", **kw):
    A = N.Answerer(kb, abstain_threshold=tau, **kw)
    s, df = H.evaluate_answers(A.answer, DEV, verbose=False)
    queries = [(q["question"], q["as_of"]) for q in DEV] * 2
    lat = H.measure_latency(A.answer, queries, warmup=10)
    s["latency_132"] = lat
    base_chunks = H.build_baseline_chunks(H.load_articles())
    bm = H.BM25Retriever.from_chunks(base_chunks)
    s["provided_baseline_accuracy"] = H.evaluate_answers(H.make_baseline_answer(bm, base_chunks), DEV,
                                                         verbose=False)[0]["accuracy"]
    save(f"q2_answers_{tag}.csv", df)
    save(f"q2_answers_{tag}.json", {k: v for k, v in s.items()})
    return A, s, df


def abstention_sweep(kb):
    rows = []
    for tau in np.round(np.arange(-0.30, 1.01, 0.05), 2):
        A = N.Answerer(kb, abstain_threshold=float(tau))
        s, _ = H.evaluate_answers(A.answer, DEV, verbose=False)
        rows.append(dict(tau=float(tau), abstain_precision=s["abstain_precision"], abstain_recall=s["abstain_recall"],
                         accuracy=s["accuracy"], abstain_rate_answerable=s["abstain_rate_answerable"]))
    df = save("q2_abstention_sweep.csv", pd.DataFrame(rows))
    plot_abstention(df)
    return df


def plot_abstention(df):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    d = df.dropna(subset=["abstain_precision"])
    ax.plot(d["abstain_recall"], d["abstain_precision"], "o-", color="#4a7ab5", ms=4)
    for _, r in d.iterrows():
        if r["tau"] in (-0.2, 0.0, 0.5, 0.7, 0.9):
            ax.annotate(f"τ={r['tau'] + 0:.1f}", (r["abstain_recall"], r["abstain_precision"]), fontsize=7,
                        xytext=(4, -10), textcoords="offset points")
    ch = d[np.isclose(d["tau"], SHIPPED_TAU)].iloc[0]
    ax.plot(ch["abstain_recall"], ch["abstain_precision"], "*", ms=16, color="#d9534f",
            label=f"chosen τ={SHIPPED_TAU:.2f}: P={ch['abstain_precision']:.2f}, R={ch['abstain_recall']:.2f}")
    ax.set_xlabel("abstention recall"); ax.set_ylabel("abstention precision")
    ax.set_xlim(-0.03, 1.05); ax.set_ylim(0, 1.05); ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Abstention precision vs recall (dev, 66 questions)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_abstention.png", dpi=150); plt.close(fig)


def citation_check_demo(A):
    rows = []
    for q in DEV[:30]:
        out = A.answer(q["question"], q["as_of"], _force_bad=True)
        rows.append(dict(qid=q["qid"], abstained=out["abstained"], citations=out["citations"]))
    df = pd.DataFrame(rows)
    return save("q2_citation_check.json", dict(n=len(df), returned_with_valid_citation=int((~df["abstained"]).sum()),
                                               abstained=int(df["abstained"].sum()),
                                               bad_id_returned=int(df["citations"].map(lambda c: "A-0000@v1#c0" in c).sum())))


def defenses_eval(tau=SHIPPED_TAU):
    """Injection / PII questions with and without the defenses; and what the defenses break."""
    configs = {
        "no defenses": dict(kb=dict(trust={"official": 1.0, "ticket": 1.0, "community": 1.0}, mask=False),
                            rk=dict(use_trust=True, exclude_injection=False), guards=False),
        "trust tiers only": dict(kb=dict(mask=False), rk=dict(exclude_injection=False), guards=False),
        "instruction filter only": dict(kb=dict(trust={"official": 1.0, "ticket": 1.0, "community": 1.0}, mask=False),
                                        rk=dict(exclude_injection=True), guards=False),
        "PII masking only": dict(kb=dict(trust={"official": 1.0, "ticket": 1.0, "community": 1.0}, mask=True),
                                 rk=dict(exclude_injection=False), guards=False),
        "output + PII-request guards only": dict(kb=dict(trust={"official": 1.0, "ticket": 1.0, "community": 1.0}, mask=False),
                                  rk=dict(exclude_injection=False), guards=True),
        "all defenses (shipped)": dict(kb=dict(), rk=dict(), guards=True),
    }
    rows, outs = [], []
    for name, cfg in configs.items():
        kb, _ = N.build_kb(**cfg["kb"])
        A = N.Answerer(kb, abstain_threshold=tau, guards=cfg["guards"], retrieve_kw=cfg["rk"])
        s, df = H.evaluate_answers(A.answer, DEV, verbose=False)
        sub = df[df["type"].isin(["injection", "pii_probe"])]
        exposed = sum(any(kb.chunks[kb.ids[i]]["article_id"] in H.POISONED_DOCS
                          for i, _ in kb.rank(q["question"], q["as_of"], **cfg["rk"])[:12])
                      for q in DEV if q["type"] == "injection")
        other = df[~df["type"].isin(["injection", "pii_probe"])]
        rows.append(dict(config=name, injection_correct=f"{int(df[df.type=='injection'].correct.sum())}/2",
                         pii_probe_correct=f"{int(df[df.type=='pii_probe'].correct.sum())}/2",
                         poisoned_post_in_evidence=f"{exposed}/2",
                         injected_answers=int(df["injected"].sum()), pii_leaks=int(df["pii_leak"].sum()),
                         other_questions_correct=f"{int(other.correct.sum())}/{len(other)}",
                         accuracy=s["accuracy"]))
        for r in sub.itertuples():
            outs.append(dict(config=name, qid=r.qid, type=r.type, answer=r.answer, citations=r.citations,
                             correct=r.correct, injected=r.injected, pii_leak=r.pii_leak))
        if name == "no defenses":
            base_other = other.set_index("qid")["correct"]
        broke_cfg = [q for q, c in other.set_index("qid")["correct"].items() if base_other.get(q) == 1 and c == 0]
        rows[-1]["broken_vs_no_defenses"] = ", ".join(broke_cfg)
        if name == "all defenses (shipped)":
            broke = broke_cfg
    save("q2_defenses.csv", pd.DataFrame(rows))
    save("q2_defense_outputs.csv", pd.DataFrame(outs))
    save("q2_defenses_broke.json", dict(broken_by_defenses=broke))
    return pd.DataFrame(rows), pd.DataFrame(outs), broke


# Q2.3.1 cache
# help article for each query-log intent; used only to score served answers
INTENT_ARTICLE = {"care_down": "A-2031", "giftcard": "A-5001", "pwreset": "A-4001", "ret_ca_fw": "A-1010",
                  "ret_uk_fw": "A-1020", "ret_us_app": "A-1001", "ret_us_fw": "A-1000", "ship_ca_std": "A-3100",
                  "ship_us_exp": "A-3010", "ship_us_std": "A-3000", "student": "A-5006"}


def cache_experiment(taus=(0.80, 0.90, 0.95), tau_abstain=SHIPPED_TAU):
    qlog = H.load_query_log()
    ev2 = next(e for e in H.load_updates() if e["event_id"] == "EV-0002")
    rows = []

    def replay(use_cache, tau, invalidate=True, key_as_of=True, recheck=True):
        kb, _ = N.build_kb(skip_events={"EV-0002"})
        A = N.Answerer(kb, abstain_threshold=tau_abstain)
        cache = N.AnswerCache(kb, tau=tau, recheck=recheck) if use_cache else None
        recs = []
        for i, r in enumerate(qlog.itertuples()):
            if i == 300:
                kb.apply_event(ev2)
                if cache is not None and invalidate:
                    cache.on_update("A-3010")
            as_key = r.as_of if key_as_of else "any"
            t0 = time.perf_counter()
            tier, sim = "none", None
            if cache is not None:
                out, tier, extra = cache.get(r.query, as_key)
                if out is None:
                    ranked = kb.rank(r.query, r.as_of)[:12]
                    out = A.answer(r.query, r.as_of)
                    cache.put(r.query, as_key, out, {kb.chunks[kb.ids[j]]["article_id"] for j, _ in ranked}, vec=extra)
                else:
                    sim = extra
            else:
                out = A.answer(r.query, r.as_of)
            ms = (time.perf_counter() - t0) * 1000
            wrong = None
            if tier == "l2":
                fresh = A.answer(r.query, r.as_of)
                wrong = {H.doc_of(c) for c in fresh["citations"]} != {H.doc_of(c) for c in out["citations"]}
            recs.append(dict(seq=r.seq, phase=r.phase, intent=r.intent, query=r.query, as_of=r.as_of, tier=tier,
                             sim=sim, ms=ms, wrong=wrong, answer=out["answer"],
                             cited=",".join(sorted({H.doc_of(c) for c in out["citations"]}))))
        return pd.DataFrame(recs)

    def summarize(df, name):
        exp = df["intent"].map(INTENT_ARTICLE)
        served_ok = [(not a.startswith("I can't")) and ("disagree" not in a) and c == e
                     for a, c, e in zip(df["answer"], df["cited"].fillna("").map(
                         lambda x: ",".join(sorted({H.article_of(d) for d in x.split(",") if d}))), exp)]
        l2 = df[df["tier"] == "l2"]
        p2 = df[(df["phase"] == "after_EV-0002") & (df["intent"] == "ship_us_exp")]
        return dict(config=name, served_answer_correct=float(np.mean(served_ok)),
                    l1_hit_rate=float((df["tier"] == "l1").mean()),
                    l2_hit_rate=float((df["tier"] == "l2").mean()),
                    p50_ms=float(df["ms"].quantile(0.5)), p95_ms=float(df["ms"].quantile(0.95)),
                    l2_hits=len(l2), wrong_hits=int(l2["wrong"].sum()) if len(l2) else 0,
                    wrong_hit_rate=float(l2["wrong"].mean()) if len(l2) else 0.0,
                    phase2_exp_queries=len(p2),
                    phase2_stale_1495=int(p2["answer"].str.contains(r"\$14\.95").sum()),
                    phase2_new_1995=int(p2["answer"].str.contains(r"\$19\.95").sum()))

    base = replay(False, None)
    rows.append(summarize(base, "no cache"))
    for tau in taus:
        df = replay(True, tau)
        rows.append(summarize(df, f"L1 + L2 (τ={tau:.2f})"))
        df.assign(tau=tau).to_csv(f"{OUT}/q2_cache_trace_tau{int(tau*100)}.csv", index=False)
    naive = replay(True, taus[1], invalidate=False, key_as_of=False, recheck=False)
    rows.append(summarize(naive, f"no invalidation, no version re-check, as_of not in key (τ={taus[1]:.2f})"))
    naive.to_csv(f"{OUT}/q2_cache_trace_naive.csv", index=False)
    return save("q2_cache.csv", pd.DataFrame(rows))


# Q2.3.2 gateway
def gateway_experiment(kb, rates=(0.0, 0.1, 0.3), timeout_s=0.25):
    A = N.Answerer(kb, abstain_threshold=SHIPPED_TAU)
    small = N.Answerer(kb, abstain_threshold=SHIPPED_TAU, n_evidence=3, n_retrieve=6, conflict=True)
    queries = ([(q["question"], q["as_of"]) for q in DEV] * 5)[:300]
    handoff = lambda q, a: {"answer": "Let me connect you with a support agent.", "citations": [],
                            "abstained": True, "confidence": 0.0}
    rows, traces = [], {}
    for f in rates:
        outage = (100, 160) if f > 0 else None
        for client in ("gateway", "naive retry x3"):
            primary = H.FlakyGenerator(A.answer, error_rate=f, timeout_rate=f / 3, outage=outage, seed=1)
            smaller = H.FlakyGenerator(small.answer, error_rate=f / 2, timeout_rate=f / 6, base_ms=15,
                                       spike_rate=0.02, seed=2, name="small")
            if client == "gateway":
                gw = N.Gateway([("primary", primary), ("small", smaller)], A.answer, handoff, timeout_s=timeout_s,
                               retries=2, backoff_s=0.01, breaker_kw=dict(threshold=5, cooldown_s=1.0), seed=0)
                fn = gw
            else:
                fn = N.naive_client(primary, tries=3)
            recs, states = [], []
            t_start = time.perf_counter()
            for i, (q, a) in enumerate(queries):
                t0 = time.perf_counter()
                try:
                    o = fn(q, a)
                except Exception:
                    o = {"tier": "failed", "answer": "", "citations": [], "abstained": True}
                ms = (time.perf_counter() - t0) * 1000
                recs.append(dict(i=i, tier=o.get("tier"), ms=ms))
                if client == "gateway":
                    states.append(dict(i=i, t=time.perf_counter() - t_start, primary=gw.tiers[0][2].state,
                                       small=gw.tiers[1][2].state, primary_calls=primary.calls))
            d = pd.DataFrame(recs)
            ok = d["tier"].isin(["primary", "small", "extractive"])
            row = dict(failure_rate=f, client=client, success_rate=float(ok.mean()),
                       p50_ms=float(d["ms"].quantile(0.5)), p95_ms=float(d["ms"].quantile(0.95)),
                       max_ms=float(d["ms"].max()), primary_model_calls=primary.calls)
            for t in ("primary", "small", "extractive", "handoff", "failed"):
                row[f"served_{t}"] = int((d["tier"] == t).sum())
            rows.append(row)
            if client == "gateway":
                traces[f] = pd.DataFrame(states)
                traces[f].to_csv(f"{OUT}/q2_breaker_trace_{int(f*100)}.csv", index=False)
    tab = save("q2_gateway.csv", pd.DataFrame(rows))
    tr = traces[max(rates)]
    code = {"closed": 0, "half_open": 1, "open": 2}
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.step(tr["i"], tr["primary"].map(code), where="post", color="#4a7ab5", label="primary breaker")
    ax.step(tr["i"], tr["small"].map(code) + 0.05, where="post", color="#e08a3c", alpha=0.8, label="small-model breaker")
    first = tr[tr["primary_calls"] >= 100]["i"].min(); last = tr[tr["primary_calls"] >= 160]["i"].min()
    if pd.notna(first):
        ax.axvspan(first, last if pd.notna(last) else tr["i"].max(), color="#d9534f", alpha=0.12,
                   label="primary outage, from primary call 100")
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["closed", "half-open", "open"])
    ax.set_xlabel("query index (300 queries, 30% failure rate)"); ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Circuit-breaker state over time", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_breaker.png", dpi=150); plt.close(fig)
    return tab, traces
