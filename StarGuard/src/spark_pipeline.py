"""Command-line version of the StarGuard Spark preprocessing pipeline.

Condensed from notebooks 01 (cohort, group A/B features) and 04 (MinHash LSH) so the
Spark stages can be read and run without Colab. The numbers in the report come from
the notebooks, not from this script.

  Input : Parquet star events with columns actor_id, repo_id, repo_name, created_at
  Output: <out>/cohort, <out>/features (partitioned by cutoff), <out>/similar_accounts

  spark-submit src/spark_pipeline.py --events data/events --out out \
      --entry-start 2024-03-01 --entry-end 2024-07-18 [--labels labels.csv]

--labels is an optional CSV with a repo_id column listing StarScout campaign repositories.
"""
import argparse

import numpy as np
import pandas as pd
from pyspark.ml.feature import HashingTF, MinHashLSH
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

CUTOFFS = {"1h": 1, "6h": 6, "24h": 24, "72h": 72, "7d": 168}
LOOKBACK_DAYS = 14
OBS_DAYS = 14
MIN_STARS = 50

A_COLS = ["log_stars", "max_hour_burst", "burst_share", "gap_entropy", "log_gap_median", "gap_cv",
          "gap_le60_share", "time_to_10th_h", "time_to_25th_h", "late_share", "tod_entropy", "tod_top_share"]
B_COLS = ["new_actor_share", "low_hist_share", "log_prior_median", "dup_share", "rel_actor_id_median", "young_actor_share"]
MIRROR_COLS = ["new_actor_share", "low_hist_share", "log_prior_median"]          # features that mirror StarScout's low-activity rule
TIMING_ONLY = [c for c in A_COLS if c not in ("log_stars", "max_hour_burst")]    # rule-free timing, no volume (config 8)
FEATS = A_COLS + B_COLS


def ts_lit(t):
    return F.to_timestamp(F.lit(str(t)))


def build_cohort_spark(ev_df, entry_start, entry_end, obs_days=OBS_DAYS, min_stars=MIN_STARS):
    """Returns (eligible, cohort) Spark DataFrames. Needs columns repo_id, repo_name, ts."""
    agg = ev_df.groupBy("repo_id").agg(F.min("ts").alias("t0"), F.count(F.lit(1)).alias("n_total"))
    cand = agg.filter((F.col("t0") >= ts_lit(entry_start)) & (F.col("t0") < ts_lit(entry_end)) & (F.col("n_total") >= min_stars)).cache()
    obs = (ev_df.join(F.broadcast(cand.select("repo_id", "t0")), "repo_id")
           .filter(F.col("ts") < F.col("t0") + F.expr(f"INTERVAL {obs_days} DAYS"))
           .groupBy("repo_id").agg(F.count(F.lit(1)).alias("stars_obs"), F.max_by("repo_name", "ts").alias("repo_name")))
    cohort_ = cand.join(obs, "repo_id").filter(F.col("stars_obs") >= min_stars)
    return cand, cohort_


def repo_features(g, k):
    """g: events of ONE repository with columns h (hours since t0), actor_id, prior_stars, hod, rel_id, young; sorted by h."""
    g = g[g.h < k]
    h = g.h.values; n = len(h)
    pri = g.prior_stars.values; aid = g.actor_id.values; hod = g.hod.values.astype(int)
    bc = np.bincount(np.floor(h).astype(int)); bc = bc[bc > 0]
    gaps = np.diff(h) * 3600.0
    if len(gaps) > 0:
        gm = gaps.mean()
        gap_cv = gaps.std() / gm if gm > 0 else 0.0
        log_gap_median = np.log1p(np.median(gaps))
        gap_le60 = float((gaps <= 60).mean())
        hist, _ = np.histogram(np.log10(1 + gaps), bins=np.arange(0, 7.01, 0.5))
        pg = hist[hist > 0] / hist.sum()
        gap_entropy = float(-(pg * np.log2(pg)).sum())
    else:
        gap_cv = log_gap_median = gap_le60 = gap_entropy = np.nan
    th = np.bincount(hod, minlength=24); pt = th[th > 0] / n
    return {
        "log_stars": np.log1p(n), "max_hour_burst": int(bc.max()), "burst_share": bc.max() / n,
        "gap_entropy": gap_entropy, "log_gap_median": log_gap_median, "gap_cv": gap_cv, "gap_le60_share": gap_le60,
        "time_to_10th_h": float(h[9]) if n >= 10 else float(k), "time_to_25th_h": float(h[24]) if n >= 25 else float(k),
        "late_share": float((h >= k / 2).mean()),
        "tod_entropy": float(-(pt * np.log2(pt)).sum()), "tod_top_share": float(th.max() / n),
        "new_actor_share": float((pri == 0).mean()), "low_hist_share": float((pri <= 2).mean()),
        "log_prior_median": float(np.log1p(np.median(pri))), "dup_share": 1.0 - len(np.unique(aid)) / n,
        "rel_actor_id_median": float(np.median(g.rel_id.values)), "young_actor_share": float(g.young.values.mean()),
    }


def build_features(ev, cohort):
    """Past-only timing (A) and account (B) features for every repository and cutoff."""
    max_h = max(CUTOFFS.values())
    day_q = (ev.withColumn("d", F.to_date("ts")).groupBy("d")
             .agg(F.percentile_approx("actor_id", F.array(F.lit(0.5), F.lit(0.9)), 10000).alias("q"))
             .select("d", F.col("q")[0].alias("q50"), F.col("q")[1].alias("q90")))
    stars = (ev.select("repo_id", "actor_id", "ts")
             .join(F.broadcast(cohort.select("repo_id", "t0")), "repo_id")
             .withColumn("h", (F.col("ts").cast("double") - F.col("t0").cast("double")) / 3600.0)
             .filter((F.col("h") >= 0) & (F.col("h") < max_h)))
    # Stars by the same account in the previous 14 days, strictly before the current second.
    hist = (ev.select("actor_id", "ts")
            .join(stars.select("actor_id").distinct(), "actor_id", "left_semi")
            .withColumn("tsl", F.col("ts").cast("long")))
    w = Window.partitionBy("actor_id").orderBy("tsl").rangeBetween(-LOOKBACK_DAYS * 86400, -1)
    prior = (hist.withColumn("prior_stars", F.count(F.lit(1)).over(w))
             .select("actor_id", "ts", "prior_stars").dropDuplicates(["actor_id", "ts"]))
    joined = (stars.join(prior, ["actor_id", "ts"], "left").fillna({"prior_stars": 0})
              .withColumn("d", F.to_date("ts")).join(F.broadcast(day_q), "d", "left")
              .withColumn("hod", F.hour("ts"))
              .withColumn("rel_id", F.col("actor_id") / F.col("q50"))
              .withColumn("young", (F.col("actor_id") > F.col("q90")).cast("int"))
              .select("repo_id", "actor_id", "h", "prior_stars", "hod", "rel_id", "young"))
    feats = A_COLS + B_COLS
    schema = "repo_id long, cutoff string, " + ", ".join(f"{c} double" for c in feats)

    def per_repo(pdf):
        pdf = pdf.sort_values("h", kind="mergesort")
        rid = int(pdf["repo_id"].iloc[0])
        rows = []
        for name, k in CUTOFFS.items():
            r = {c: float(v) for c, v in repo_features(pdf, k).items()}
            r.update(repo_id=rid, cutoff=name)
            rows.append(r)
        return pd.DataFrame(rows)[["repo_id", "cutoff"] + feats]

    return joined.groupBy("repo_id").applyInPandas(per_repo, schema=schema)


def similar_accounts(ev, jaccard=0.6, popularity_cap=500, hash_tables=4):
    """MinHash LSH over the set of repositories each account starred."""
    popular = ev.groupBy("repo_id").agg(F.countDistinct("actor_id").alias("n")).filter(F.col("n") > popularity_cap)
    sets = (ev.join(popular, "repo_id", "left_anti")
            .groupBy("actor_id").agg(F.collect_set(F.col("repo_id").cast("string")).alias("toks"))
            .filter(F.size("toks") >= 2))
    vec = (HashingTF(inputCol="toks", outputCol="vec", numFeatures=1 << 22, binary=True)
           .transform(sets).select("actor_id", "vec").cache())
    model = MinHashLSH(inputCol="vec", outputCol="hashes", numHashTables=hash_tables, seed=42).fit(vec)
    return (model.approxSimilarityJoin(vec, vec, (1 - jaccard) + 1e-9, distCol="distance")
            .filter(F.col("datasetA.actor_id") < F.col("datasetB.actor_id"))
            .select(F.col("datasetA.actor_id").alias("actor_a"), F.col("datasetB.actor_id").alias("actor_b"),
                    (1 - F.col("distance")).alias("jaccard")))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--entry-start", required=True)
    p.add_argument("--entry-end", required=True)
    p.add_argument("--labels")
    p.add_argument("--lsh-days", type=int, default=1, help="days of events used by the LSH stage")
    a = p.parse_args()

    spark = (SparkSession.builder.appName("StarGuard")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    ev = (spark.read.parquet(a.events)
          .select(F.col("repo_id").cast("long"), F.col("actor_id").cast("long"),
                  "repo_name", F.col("created_at").alias("ts")))

    _, cohort = build_cohort_spark(ev, a.entry_start, a.entry_end)
    if a.labels:
        labels = (spark.read.csv(a.labels, header=True)
                  .select(F.col("repo_id").cast("long")).distinct().withColumn("label", F.lit(1)))
        cohort = cohort.join(F.broadcast(labels), "repo_id", "left").fillna({"label": 0})
    cohort = cohort.cache()
    cohort.write.mode("overwrite").parquet(f"{a.out}/cohort")

    build_features(ev, cohort).write.mode("overwrite").partitionBy("cutoff").parquet(f"{a.out}/features")

    start = F.to_timestamp(F.lit(a.entry_start))
    block = ev.filter((F.col("ts") >= start) & (F.col("ts") < start + F.expr(f"INTERVAL {a.lsh_days} DAYS")))
    similar_accounts(block).write.mode("overwrite").parquet(f"{a.out}/similar_accounts")

    print("Cohort repositories:", cohort.count())
    spark.stop()


if __name__ == "__main__":
    main()
