#!/usr/bin/env python3

import os
import re
import sys
import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = (
    os.getcwd()
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "CNN_10seed_final_consensus_score",
    "CNN_LOCO_10seed_final_window_scores.tsv",
)

OUTDIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "00_input_audit",
)

os.makedirs(
    OUTDIR,
    exist_ok=True,
)


# ============================================================
# Output files
# ============================================================

ALL_POSITIVE_WINDOWS_OUT = os.path.join(
    OUTDIR,
    "Fig2_enhancer_like_all_10seed_scored_windows.tsv",
)

TOP_SCORE_TIES_OUT = os.path.join(
    OUTDIR,
    "Fig2_consensus_top_score_ties.tsv",
)

REGION_AUDIT_OUT = os.path.join(
    OUTDIR,
    "Fig2_consensus_top1_region_audit.tsv",
)

UNIQUE_TOP1_OUT = os.path.join(
    OUTDIR,
    "Fig2_consensus_unique_top1_windows.tsv",
)

SUMMARY_OUT = os.path.join(
    OUTDIR,
    "Fig2_consensus_top1_audit_summary.tsv",
)


# ============================================================
# Helpers
# ============================================================

def parse_region_id(seq_id):
    """
    Convert:
        co_dACR_K27ac_union_000029__w004
    into:
        co_dACR_K27ac_union_000029
    """

    seq_id = str(seq_id)

    match = re.match(
        r"^(.+)__w[0-9]+$",
        seq_id,
    )

    if match is None:
        raise ValueError(
            f"Cannot parse region ID from seq_id: {seq_id}"
        )

    return match.group(1)


def parse_window_number(seq_id):

    seq_id = str(seq_id)

    match = re.search(
        r"__w([0-9]+)$",
        seq_id,
    )

    if match is None:
        raise ValueError(
            f"Cannot parse window number from seq_id: {seq_id}"
        )

    return int(
        match.group(1)
    )


# ============================================================
# Read input
# ============================================================

if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(
        INPUT_FILE
    )


df = pd.read_csv(
    INPUT_FILE,
    sep="\t",
)


# ============================================================
# Required columns
# ============================================================

required_columns = [
    "seq_id",
    "true_label",
    "fold",
    "heldout_chr",
    "cnn_ensemble_prob",
    "cnn_seed_sd",
    "cnn_seed_range",
    "cnn_chr_percentile",
    "cnn_seed_percentile_mean",
    "cnn_consensus_rank_mean",
    "cnn_consensus_percentile",
    "cnn_seed_percentile_sd",
    "cnn_seed_percentile_range",
]


missing = [
    x
    for x in required_columns
    if x not in df.columns
]


if missing:

    raise ValueError(
        "Missing required columns: "
        + ", ".join(missing)
    )


# ============================================================
# Basic QC
# ============================================================

if df["seq_id"].duplicated().any():

    duplicated_ids = (
        df.loc[
            df["seq_id"].duplicated(
                keep=False
            ),
            "seq_id",
        ]
        .drop_duplicates()
        .tolist()
    )

    raise ValueError(
        "Duplicated seq_id values detected. "
        f"First examples: {duplicated_ids[:10]}"
    )


if not set(
    df["true_label"].dropna().unique()
).issubset(
    {0, 1}
):

    raise ValueError(
        "true_label contains values other than 0/1."
    )


# ============================================================
# Region IDs
# ============================================================

df["region_id"] = (
    df["seq_id"]
    .map(
        parse_region_id
    )
)

df["window_number"] = (
    df["seq_id"]
    .map(
        parse_window_number
    )
)


# ============================================================
# Check region-level label consistency
# ============================================================

label_counts = (
    df.groupby(
        "region_id",
        sort=False,
    )["true_label"]
    .nunique()
)


bad_regions = (
    label_counts[
        label_counts > 1
    ]
)


if len(bad_regions) > 0:

    raise ValueError(
        f"{len(bad_regions)} regions contain mixed labels."
    )


# ============================================================
# Positive enhancer-like windows only
#
# These are already the CNN-positive biological class used in
# the formal binary CNN framework.
#
# No new enhancer definition is created here.
# ============================================================

pos = (
    df.loc[
        df["true_label"] == 1
    ]
    .copy()
)


if len(pos) == 0:

    raise ValueError(
        "No true_label == 1 windows found."
    )


# ============================================================
# Numerical QC
# ============================================================

for col in [
    "cnn_ensemble_prob",
    "cnn_seed_sd",
    "cnn_consensus_rank_mean",
    "cnn_consensus_percentile",
    "cnn_seed_percentile_sd",
]:

    if pos[col].isna().any():

        raise ValueError(
            f"NA values detected in {col}"
        )

    if not np.isfinite(
        pos[col].to_numpy()
    ).all():

        raise ValueError(
            f"Non-finite values detected in {col}"
        )


# ============================================================
# Sort for transparent output
# ============================================================

pos = pos.sort_values(
    [
        "heldout_chr",
        "region_id",
        "window_number",
    ]
).reset_index(
    drop=True
)


pos.to_csv(
    ALL_POSITIVE_WINDOWS_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Identify top consensus score within each region
#
# Important:
# We DO NOT resolve ties here.
#
# First determine whether ties exist and how frequent they are.
# ============================================================

region_max = (
    pos.groupby(
        "region_id",
        sort=False,
    )["cnn_consensus_percentile"]
    .max()
    .rename(
        "region_max_consensus_percentile"
    )
)


pos = pos.merge(
    region_max,
    left_on="region_id",
    right_index=True,
    how="left",
    validate="many_to_one",
)


# Use exact equality because the values being compared come
# directly from the same stored column, not from recomputation.

pos["is_region_top_consensus"] = (
    pos["cnn_consensus_percentile"]
    ==
    pos["region_max_consensus_percentile"]
)


top_candidates = (
    pos.loc[
        pos["is_region_top_consensus"]
    ]
    .copy()
)


# ============================================================
# Count top ties
# ============================================================

top_counts = (
    top_candidates.groupby(
        "region_id",
        sort=False,
    )
    .size()
    .rename(
        "n_top_tied_windows"
    )
)


region_window_counts = (
    pos.groupby(
        "region_id",
        sort=False,
    )
    .size()
    .rename(
        "n_windows"
    )
)


region_audit = pd.concat(
    [
        region_window_counts,
        region_max,
        top_counts,
    ],
    axis=1,
).reset_index()


region_audit[
    "has_top_tie"
] = (
    region_audit[
        "n_top_tied_windows"
    ]
    > 1
)


region_audit = region_audit.sort_values(
    [
        "has_top_tie",
        "region_id",
    ],
    ascending=[
        False,
        True,
    ],
).reset_index(
    drop=True
)


region_audit.to_csv(
    REGION_AUDIT_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Export tied top candidates
# ============================================================

tied_region_ids = set(
    region_audit.loc[
        region_audit[
            "has_top_tie"
        ],
        "region_id",
    ]
)


tie_df = (
    top_candidates.loc[
        top_candidates[
            "region_id"
        ].isin(
            tied_region_ids
        )
    ]
    .sort_values(
        [
            "region_id",
            "window_number",
        ]
    )
    .copy()
)


tie_df.to_csv(
    TOP_SCORE_TIES_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Export only regions with a unique top consensus window
#
# IMPORTANT:
# Tied regions are deliberately not resolved yet.
# ============================================================

unique_region_ids = set(
    region_audit.loc[
        ~region_audit[
            "has_top_tie"
        ],
        "region_id",
    ]
)


unique_top1 = (
    top_candidates.loc[
        top_candidates[
            "region_id"
        ].isin(
            unique_region_ids
        )
    ]
    .copy()
)


# Sanity check: exactly one row per retained region

unique_counts = (
    unique_top1.groupby(
        "region_id"
    )
    .size()
)


if not (
    unique_counts == 1
).all():

    raise RuntimeError(
        "Unique-top1 output contains duplicated regions."
    )


unique_top1 = unique_top1.sort_values(
    [
        "heldout_chr",
        "region_id",
    ]
).reset_index(
    drop=True
)


unique_top1.to_csv(
    UNIQUE_TOP1_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Summary
# ============================================================

n_all_windows = len(df)

n_positive_windows = len(pos)

n_positive_regions = (
    pos["region_id"]
    .nunique()
)

n_unique_top_regions = len(
    unique_region_ids
)

n_tied_regions = len(
    tied_region_ids
)

n_tied_top_windows = len(
    tie_df
)


summary = pd.DataFrame(
    [
        {
            "metric":
                "all_windows",
            "value":
                n_all_windows,
        },
        {
            "metric":
                "enhancer_like_windows",
            "value":
                n_positive_windows,
        },
        {
            "metric":
                "enhancer_like_regions",
            "value":
                n_positive_regions,
        },
        {
            "metric":
                "regions_with_unique_top_consensus_window",
            "value":
                n_unique_top_regions,
        },
        {
            "metric":
                "regions_with_top_score_ties",
            "value":
                n_tied_regions,
        },
        {
            "metric":
                "top_tied_windows_total",
            "value":
                n_tied_top_windows,
        },
        {
            "metric":
                "median_windows_per_enhancer_like_region",
            "value":
                float(
                    region_window_counts.median()
                ),
        },
        {
            "metric":
                "mean_windows_per_enhancer_like_region",
            "value":
                float(
                    region_window_counts.mean()
                ),
        },
        {
            "metric":
                "median_top_consensus_percentile",
            "value":
                float(
                    region_max.median()
                ),
        },
        {
            "metric":
                "mean_top_consensus_percentile",
            "value":
                float(
                    region_max.mean()
                ),
        },
    ]
)


summary.to_csv(
    SUMMARY_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Console report
# ============================================================

print()
print("=" * 72)
print("FIG2 10-SEED CONSENSUS TOP-WINDOW INPUT AUDIT")
print("=" * 72)

print(
    f"All CNN windows:                         "
    f"{n_all_windows}"
)

print(
    f"Enhancer-like windows (true_label=1):   "
    f"{n_positive_windows}"
)

print(
    f"Enhancer-like regions:                  "
    f"{n_positive_regions}"
)

print(
    f"Regions with unique top window:         "
    f"{n_unique_top_regions}"
)

print(
    f"Regions with tied top windows:          "
    f"{n_tied_regions}"
)

print(
    f"Total tied top-window candidates:       "
    f"{n_tied_top_windows}"
)

print(
    f"Median windows / enhancer-like region:  "
    f"{region_window_counts.median():.1f}"
)

print(
    f"Mean windows / enhancer-like region:    "
    f"{region_window_counts.mean():.3f}"
)

print(
    f"Median top consensus percentile:        "
    f"{region_max.median():.6f}"
)

print(
    f"Mean top consensus percentile:          "
    f"{region_max.mean():.6f}"
)

print()
print("Outputs:")

for path in [
    ALL_POSITIVE_WINDOWS_OUT,
    REGION_AUDIT_OUT,
    TOP_SCORE_TIES_OUT,
    UNIQUE_TOP1_OUT,
    SUMMARY_OUT,
]:

    print(
        f"  {path}"
    )

print("=" * 72)
print("DONE")
print("=" * 72)
