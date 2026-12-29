import os
import glob
import polars as pl
import pandas as pd

os.makedirs("data/processed", exist_ok=True)


def aggregate_trials_pl(df: pl.DataFrame, group_cols: list, modality: str) -> pd.DataFrame:
    """
    Vectorized Polars feature extractor:
    1. Raw & log1p within-participant Z-scoring (removes eye-vs-mouse speed & skew gap)
    2. Length-normalized reading times (ms per character -> isolates cognitive load from word length)
    3. Scale-invariant psycholinguistic ratios (skip, regression, reread, go-past excess)
    4. Distributional shape features (std, IQR, skew, extreme spikes)
    """
    num_cols = ["first_dur", "gaze_dur", "go_past", "total_dur", "fp_fix", "fp_reg"]
    df = df.with_columns([
        pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).clip(lower_bound=0.0) for c in num_cols
    ] + [
        pl.col("word").cast(pl.Utf8).fill_null("").str.len_chars().clip(lower_bound=1).cast(pl.Float64).alias("word_len"),
        pl.col("is_correct").cast(pl.Float64, strict=False).round(0).cast(pl.Int64).alias("is_correct"),
    ])

    # Length-normalized durations (ms per character)
    df = df.with_columns([
        (pl.col("gaze_dur") / pl.col("word_len")).alias("gaze_per_char"),
        (pl.col("total_dur") / pl.col("word_len")).alias("total_per_char"),
    ])

    # 1. Within-participant Z-scores (raw + log1p for heavy right-skew)
    z_targets = ["first_dur", "gaze_dur", "go_past", "total_dur", "gaze_per_char", "total_per_char"]
    for col in z_targets:
        pos_val = pl.when(pl.col(col) > 0).then(pl.col(col)).otherwise(None)
        log_pos = pl.when(pl.col(col) > 0).then(pl.col(col).log1p()).otherwise(None)

        df = df.with_columns([
            pos_val.mean().over("participant_id").alias(f"_{col}_m"),
            pos_val.std().over("participant_id").fill_null(1.0).alias(f"_{col}_s"),
            log_pos.mean().over("participant_id").alias(f"_{col}_lm"),
            log_pos.std().over("participant_id").fill_null(1.0).alias(f"_{col}_ls"),
        ])

        df = df.with_columns([
            pl.when((pl.col(col) > 0) & (pl.col(f"_{col}_s") > 1e-6))
            .then((pl.col(col) - pl.col(f"_{col}_m")) / pl.col(f"_{col}_s"))
            .otherwise(None)
            .alias(f"{col}_z"),

            pl.when((pl.col(col) > 0) & (pl.col(f"_{col}_ls") > 1e-6))
            .then((pl.col(col).log1p() - pl.col(f"_{col}_lm")) / pl.col(f"_{col}_ls"))
            .otherwise(None)
            .alias(f"{col}_logz"),
        ])

    # 2. Scale-invariant word-level ratios
    df = df.with_columns([
        (pl.col("total_dur") - pl.col("gaze_dur")).clip(lower_bound=0.0).alias("reread_dur"),
        (pl.col("go_past") - pl.col("gaze_dur")).clip(lower_bound=0.0).alias("gopast_excess"),
    ])
    df = df.with_columns([
        pl.when(pl.col("total_dur") > 0)
        .then(pl.col("reread_dur") / pl.col("total_dur"))
        .otherwise(0.0)
        .alias("reread_ratio"),
        pl.when(pl.col("gaze_dur") > 0)
        .then(pl.col("gopast_excess") / pl.col("gaze_dur"))
        .otherwise(0.0)
        .alias("go_past_ratio"),
    ])

    # 3. Trial-level aggregation
    agg_df = df.group_by(group_cols).agg([
        pl.lit(modality).alias("modality"),
        pl.len().alias("n_words"),
        pl.col("word_len").mean().alias("mean_word_len"),

        # Core behavioral rates & ratios
        (1.0 - pl.col("fp_fix").mean()).alias("skip_rate"),
        pl.col("fp_reg").mean().alias("reg_rate"),
        (pl.col("reread_dur") > 0).mean().alias("reread_word_rate"),
        pl.col("reread_ratio").mean().alias("mean_reread_ratio"),
        (pl.col("reread_dur").sum() / (pl.col("total_dur").sum() + 1e-6)).alias("second_pass_share"),
        pl.col("go_past_ratio").mean().alias("mean_gopast_ratio"),
        pl.col("go_past_ratio").quantile(0.90).alias("p90_gopast_ratio"),
        (pl.col("gopast_excess").sum() / (pl.col("gaze_dur").sum() + 1e-6)).alias("gopast_excess_share"),

        # Original raw Z-score features (kept for backend/app.py compatibility)
        pl.col("gaze_dur_z").mean().fill_null(0.0).alias("mean_gaze_z"),
        pl.col("gaze_dur_z").std().fill_null(0.0).alias("std_gaze_z"),
        pl.col("gaze_dur_z").quantile(0.90).fill_null(0.0).alias("p90_gaze_z"),
        pl.col("go_past_z").mean().fill_null(0.0).alias("mean_gopast_z"),
        pl.col("go_past_z").quantile(0.90).fill_null(0.0).alias("p90_gopast_z"),
        pl.col("total_dur_z").mean().fill_null(0.0).alias("mean_total_z"),
        pl.col("total_dur_z").quantile(0.90).fill_null(0.0).alias("p90_total_z"),
        (pl.col("gaze_dur_z") > 1.5).mean().fill_null(0.0).alias("lexical_spike_rate"),

        # New upgraded psycholinguistic features (log-Z, FFD, ms/char, dispersion, extreme spikes)
        pl.col("first_dur_logz").mean().fill_null(0.0).alias("mean_first_logz"),
        pl.col("gaze_dur_logz").mean().fill_null(0.0).alias("mean_gaze_logz"),
        pl.col("go_past_logz").mean().fill_null(0.0).alias("mean_gopast_logz"),
        pl.col("total_dur_logz").mean().fill_null(0.0).alias("mean_total_logz"),
        pl.col("total_dur_logz").std().fill_null(0.0).alias("std_total_logz"),
        (pl.col("total_dur_logz").quantile(0.75) - pl.col("total_dur_logz").quantile(0.25))
            .fill_null(0.0).alias("iqr_total_logz"),
        pl.col("total_dur_logz").skew().fill_nan(0.0).fill_null(0.0).alias("skew_total_logz"),
        pl.col("gaze_per_char_logz").mean().fill_null(0.0).alias("mean_gaze_per_char_logz"),
        pl.col("total_per_char_logz").mean().fill_null(0.0).alias("mean_total_per_char_logz"),
        (pl.col("total_dur_logz") > 2.0).mean().fill_null(0.0).alias("extreme_spike_rate"),

        pl.col("is_correct").first().alias("is_correct"),
    ])

    pdf = agg_df.to_pandas()
    num_out = pdf.select_dtypes(include=["float64", "float32"]).columns
    pdf[num_out] = pdf[num_out].replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
    return pdf


def process_onestop():
    print("1. Reading OneStop ia_Paragraph.csv with Polars...")
    path = "data/onestop/precomputed_reading_measures/ia_Paragraph.csv"
    usecols = [
        "participant_id", "article_id", "paragraph_id", "difficulty_level",
        "repeated_reading_trial", "IA_LABEL", "IA_FIRST_FIXATION_DURATION",
        "IA_FIRST_RUN_DWELL_TIME", "IA_REGRESSION_PATH_DURATION", "IA_DWELL_TIME",
        "IA_SKIP", "IA_REGRESSION_OUT", "is_correct"
    ]
    df = pl.read_csv(
        path,
        columns=usecols,
        null_values=[".", "NA", "nan", ""],
        infer_schema_length=10000,
    ).drop_nulls(subset=["is_correct"])

    print(f"   Loaded {df.height:,} word rows. Aggregating to paragraph trials...")

    df = df.rename({
        "IA_LABEL": "word",
        "IA_FIRST_FIXATION_DURATION": "first_dur",
        "IA_FIRST_RUN_DWELL_TIME": "gaze_dur",
        "IA_REGRESSION_PATH_DURATION": "go_past",
        "IA_DWELL_TIME": "total_dur",
        "IA_REGRESSION_OUT": "fp_reg",
    }).with_columns(
        (1.0 - pl.col("IA_SKIP").cast(pl.Float64, strict=False).fill_null(0.0)).alias("fp_fix")
    )

    group_cols = ["participant_id", "article_id", "paragraph_id", "difficulty_level", "repeated_reading_trial"]
    out = aggregate_trials_pl(df, group_cols, modality="eye_tracking")
    out.to_csv("data/processed/onestop_aligned.csv", index=False)
    print(f"   Saved OneStop aligned: {out.shape} | Accuracy: {out['is_correct'].mean():.3f} | Struggle: {(1 - out['is_correct']).mean():.3f}")
    return out


def process_motr():
    print("\n2. Reading MoTR mouse-tracking files...")
    files = glob.glob("data/motr/experiments/**/reader_*_reading_measures.csv", recursive=True)
    print(f"   Found {len(files)} MoTR participant files.")

    dfs = []
    for f in files:
        tmp = pl.read_csv(f, null_values=[".", "NA", "nan", ""], infer_schema_length=5000)
        norm_path = f.replace("\\", "/")
        exp_name = "provo" if "/provo/" in norm_path else "attachment"
        reader_id = os.path.basename(f).replace("_reading_measures.csv", "")
        tmp = tmp.with_columns([
            pl.lit(exp_name).alias("experiment"),
            pl.lit(f"{exp_name}_{reader_id}").alias("participant_id"),
        ])
        dfs.append(tmp)

    df = pl.concat(dfs, how="diagonal_relaxed").drop_nulls(subset=["correctness"])
    print(f"   Loaded {df.height:,} word rows. Aggregating to paragraph trials...")

    df = df.rename({
        "first_duration": "first_dur",
        "gaze_duration": "gaze_dur",
        "go_past_time": "go_past",
        "total_duration": "total_dur",
        "FPFix": "fp_fix",
        "FPReg": "fp_reg",
        "correctness": "is_correct",
    })

    group_cols = ["experiment", "participant_id", "para_nr", "cond_id"]
    out = aggregate_trials_pl(df, group_cols, modality="mouse_tracking")
    out.to_csv("data/processed/motr_aligned.csv", index=False)
    print(f"   Saved MoTR aligned:    {out.shape} | Accuracy: {out['is_correct'].mean():.3f} | Struggle: {(1 - out['is_correct']).mean():.3f}")
    print("\n   MoTR breakdown by experiment:")
    print(out.groupby("experiment")["is_correct"].agg(["count", "mean"]))
    return out


if __name__ == "__main__":
    process_onestop()
    process_motr()