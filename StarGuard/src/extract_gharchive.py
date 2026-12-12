"""Download GH Archive star events from BigQuery into day-partitioned Parquet (from notebook 01).

  python src/extract_gharchive.py --project YOUR_GCP_PROJECT --out data/events

Without --run it only prints the bytes each monthly query would scan (dry run).
"""
import argparse
from pathlib import Path

import pandas as pd
from google.cloud import bigquery

MAX_TOTAL_BYTES = 150 * 2**30


def month_chunks(start, end):
    d = start
    while d <= end:
        month_end = min(d + pd.offsets.MonthEnd(0), end)
        yield d, month_end
        d = month_end + pd.Timedelta(days=1)


def chunk_sql(d1, d2):
    return f"""
SELECT actor.id AS actor_id, repo.id AS repo_id, repo.name AS repo_name, created_at
FROM `githubarchive.day.{d1:%Y%m}*`
WHERE _TABLE_SUFFIX BETWEEN '{d1:%d}' AND '{d2:%d}' AND type = 'WatchEvent'"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", required=True)
    p.add_argument("--out", default="data/events")
    p.add_argument("--start", default="2024-02-16")
    p.add_argument("--end", default="2024-07-31")
    p.add_argument("--run", action="store_true", help="execute the queries (billed)")
    a = p.parse_args()

    client = bigquery.Client(project=a.project)
    chunks = list(month_chunks(pd.Timestamp(a.start), pd.Timestamp(a.end)))
    dry = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    sizes = [client.query(chunk_sql(*c), job_config=dry).total_bytes_processed for c in chunks]
    print(f"Estimated scan: {sum(sizes) / 2**30:.1f} GiB")
    if sum(sizes) > MAX_TOTAL_BYTES:
        raise SystemExit("Estimate is above the 150 GiB cap; nothing was run.")
    if not a.run:
        return
    for (d1, d2), size in zip(chunks, sizes):
        cfg = bigquery.QueryJobConfig(maximum_bytes_billed=int(size * 1.1) + 2**20)
        df = client.query(chunk_sql(d1, d2), job_config=cfg).to_dataframe()
        df["date"] = pd.to_datetime(df["created_at"], utc=True).dt.strftime("%Y-%m-%d")
        for day, rows in df.groupby("date"):
            folder = Path(a.out) / f"date={day}"
            folder.mkdir(parents=True, exist_ok=True)
            rows.drop(columns="date").to_parquet(folder / f"part-{d1:%Y%m%d}.parquet", index=False,
                                                 coerce_timestamps="us", allow_truncated_timestamps=True)
        print(f"{d1:%Y-%m-%d} to {d2:%Y-%m-%d}: {len(df):,} rows")


if __name__ == "__main__":
    main()
