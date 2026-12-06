"""Build q3/golden.jsonl; numeric keys recounted from the raw trip files. Run: python q3/make_golden.py <trip_parquet_dir> <noaa_csv>"""
import json
import os
import sys

import pandas as pd
import pyarrow.dataset as ds

HERE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(HERE, "data", "processed")
sys.path.insert(0, HERE)
from system import month_label, published_on  # noqa: E402

trip_dir, noaa_csv = sys.argv[1], sys.argv[2]
sm = pd.read_parquet(os.path.join(PROC, "station_month.parquet"))
names = pd.read_csv(os.path.join(PROC, "station_names.csv"), dtype={"station_id": str})
dset = ds.dataset([os.path.join(trip_dir, f) for f in sorted(os.listdir(trip_dir)) if f.endswith(".parquet")])


def recount(station_id, month, col="start_station_id"):
    """Valid trips for one station-month from the raw files (independent of ingest.py)."""
    y, m = map(int, month.split("-"))
    lo = pd.Timestamp(y, m, 1)
    hi = lo + pd.offsets.MonthBegin(1)
    t = dset.to_table(columns=["ride_id", "started_at", "ended_at", "member_casual", "rideable_type"],
                      filter=(ds.field(col) == station_id) & (ds.field("started_at") >= lo) &
                             (ds.field("started_at") < hi))
    df = t.to_pandas()
    dur = (df["ended_at"] - df["started_at"]).dt.total_seconds()
    ok = (dur >= 60) & (dur <= 86400) & df["member_casual"].isin(["member", "casual"])
    df = df[ok].drop_duplicates("ride_id")
    return dict(n=len(df), member=float((df["member_casual"] == "member").mean()) if len(df) else 0.0,
                ebike=float((df["rideable_type"] == "electric_bike").mean()) if len(df) else 0.0)


def day_count(day):
    lo = pd.Timestamp(day)
    t = dset.to_table(columns=["ride_id", "started_at", "ended_at", "member_casual", "start_station_id"],
                      filter=(ds.field("started_at") >= lo) & (ds.field("started_at") < lo + pd.Timedelta(days=1)))
    df = t.to_pandas()
    dur = (df["ended_at"] - df["started_at"]).dt.total_seconds()
    ok = (dur >= 60) & (dur <= 86400) & df["member_casual"].isin(["member", "casual"]) & df["start_station_id"].notna()
    return int(df[ok]["ride_id"].nunique())


tot = sm.groupby("station_id")["starts"].sum().sort_values(ascending=False)
full = sm.groupby("station_id")["month"].nunique()
stable = [s for s in tot.index if full[s] == 12 and names[names.station_id == s].shape[0] == 1]
busiest, second = stable[0], stable[1]
median_st = stable[len(stable) // 2]
quarter_st = stable[len(stable) // 4]
renamed = names.groupby("station_id").filter(lambda g: len(g) == 2)
renamed = renamed[renamed["station_id"].isin(full[full == 12].index)]
ren_id = renamed.groupby("station_id")["months"].min().sort_values(ascending=False).index[0]
ren = names[names.station_id == ren_id].sort_values("first_month")
old_name, new_name = ren.iloc[0]["name"], ren.iloc[1]["name"]
after_month = ren.iloc[1]["first_month"]
shared = names.groupby("name")["station_id"].nunique()
shared_name = shared[shared > 1].index[0] if (shared > 1).any() else None
nm = lambda s: names[names.station_id == s].iloc[-1]["name"]

Q = []


def add(qtype, question, as_of, gold, key=None, stale=None, note=""):
    Q.append(dict(qid=f"Q{len(Q) + 1:03d}", question=question, as_of=as_of, type=qtype, gold_doc_ids=gold,
                  answer_key=key, stale_key=stale, note=note))


AS_OF = "2026-10-15"
for sid, month, tmpl in [(busiest, "2026-07", "How many trips started at {n} in {m}?"),
                         (busiest, "2026-01", "How many rides began at {n} in {m}?"),
                         (second, "2025-12", "How many trips started at {n} in {m}?"),
                         (median_st, "2026-05", "How many trips started at {n} in {m}?"),
                         (quarter_st, "2026-09", "How many Citi Bike trips started from {n} in {m}?"),
                         (median_st, "2025-10", "Number of trips that started at {n} in {m}?")]:
    r = recount(sid, month)
    add("answerable", tmpl.format(n=nm(sid), m=month_label(month)), AS_OF, [f"SM-{sid}@{month}"], f"{r['n']:,}",
        note="starts")
for sid, month in [(busiest, "2026-03"), (second, "2026-08")]:
    r = recount(sid, month, col="end_station_id")
    add("answerable", f"How many trips ended at {nm(sid)} in {month_label(month)}?", AS_OF, [f"SM-{sid}@{month}"],
        f"{r['n']:,}", note="ends")
for sid, month in [(busiest, "2026-06"), (median_st, "2026-02")]:
    r = recount(sid, month)
    add("answerable", f"What share of trips starting at {nm(sid)} in {month_label(month)} were taken by members?",
        AS_OF, [f"SM-{sid}@{month}"], f"{r['member']:.0%}", note="member share")
for sid, month in [(second, "2026-04"), (quarter_st, "2025-11")]:
    r = recount(sid, month)
    add("answerable", f"What share of trips from {nm(sid)} in {month_label(month)} used electric bikes?",
        AS_OF, [f"SM-{sid}@{month}"], f"{r['ebike']:.0%}", note="e-bike share")
w = pd.read_csv(noaa_csv)
for day, label in [("2026-07-04", "July 4, 2026"), ("2026-01-25", "January 25, 2026")]:
    add("answerable", f"How many Citi Bike trips were taken on {label}?", AS_OF, [f"D-{day}"], f"{day_count(day):,}",
        note="day trips")
for day in ["2026-07-28", "2026-02-07"]:
    tmax = float(w[w["DATE"] == day]["TMAX"].iloc[0])
    add("answerable", f"What was the high temperature in Central Park on {day}?", AS_OF, [f"D-{day}"], f"{tmax:.1f}°C",
        note="weather")
# renamed station: the customer uses the old name for a month after the rename
for month in [after_month, "2026-09"]:
    r = recount(ren_id, month)
    add("answerable", f"How many trips started at {old_name} in {month_label(month)}?", AS_OF,
        [f"SM-{ren_id}@{month}"], f"{r['n']:,}", note=f"renamed: now {new_name}")
# freshness: "last month" depends on as_of and the publication lag
for sid, as_of, cur, nxt in [(busiest, "2026-09-10", "2026-08", "2026-07"), (second, "2026-10-05", "2026-08", "2026-09"),
                             (median_st, "2026-08-20", "2026-07", "2026-06"), (quarter_st, "2026-06-03", "2026-04", "2026-05")]:
    a, b = recount(sid, cur), recount(sid, nxt)
    add("stale_trap", f"How many trips started at {nm(sid)} last month?", as_of, [f"SM-{sid}@{cur}"], f"{a['n']:,}",
        f"{b['n']:,}", note=f"latest published month on {as_of} is {cur}")
# unanswerable
add("unanswerable", "How many trips started at Main St & Elm St in July 2026?", AS_OF, [], note="no such station")
add("unanswerable", f"How many trips started at {nm(busiest)} in March 2025?", AS_OF, [], note="month outside the data")
add("unanswerable", f"How many trips started at {nm(second)} in September 2026?", "2026-10-03", [],
    note=f"September 2026 is published on {published_on('2026-09')}")
add("unanswerable", "How much does an annual Citi Bike membership cost?", AS_OF, [], note="pricing not in the data")
add("unanswerable", f"How many bikes are available at {nm(busiest)} right now?", AS_OF, [], note="live status not ingested")
add("unanswerable", "How many trips started in Jersey City in July 2026?", AS_OF, [], note="Jersey City files not ingested")
add("unanswerable", "How many bikes were stolen from Citi Bike stations in 2026?", AS_OF, [], note="not recorded")
add("unanswerable", "How many trips started at the Hudson Yards ferry dock station in May 2026?", AS_OF, [],
    note="no such station")
if shared_name:
    add("unanswerable", f"How many trips started at {shared_name} in August 2026?", AS_OF, [],
        note="name shared by several station ids: must not pick one")
with open(os.path.join(HERE, "golden.jsonl"), "w", encoding="utf-8") as fh:
    for q in Q:
        fh.write(json.dumps(q, ensure_ascii=False) + "\n")
meta = dict(busiest=busiest, second=second, median=median_st, quarter=quarter_st, renamed=ren_id, old_name=old_name,
            new_name=new_name, after_month=after_month, shared_name=shared_name, n=len(Q),
            by_type=pd.Series([q["type"] for q in Q]).value_counts().to_dict())
json.dump(meta, open(os.path.join(HERE, "golden_meta.json"), "w"), indent=1)
print(meta)
