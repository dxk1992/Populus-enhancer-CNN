#!/usr/bin/env python3

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


import os
import re
import numpy as np
import pandas as pd


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = (
    os.getcwd()
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "00_input_audit",
    "Fig2_enhancer_like_all_10seed_scored_windows.tsv",
)

OUTDIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "01_representative_windows",
)

os.makedirs(
    OUTDIR,
    exist_ok=True,
)


# ============================================================
# Outputs
# ============================================================

FINAL_OUT = os.path.join(
    OUTDIR,
    "Fig2_enhancer_like_consensus_top1_windows.tsv",
)

TIE_AUDIT_OUT = os.path.join(
    OUTDIR,
    "Fig2_consensus_top1_tie_resolution.tsv",
)

SUMMARY_OUT = os.path.join(
    OUTDIR,
    "Fig2_consensus_top1_final_summary.tsv",
)


# ============================================================
# Helper
# ============================================================

def parse_window_number(seq_id):

    match = re.search(
        r"__w([0-9]+)$",
        str(seq_id),
    )

    if match is None:
        raise ValueError(
            f"Cannot parse window number: {seq_id}"
        )

    return int(
        match.group(1)
    )


# ============================================================
# Read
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

required = [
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
    "region_id",
]


missing = [
    x
    for x in required
    if x not in df.columns
]


if missing:
    raise ValueError(
        "Missing columns: "
        + ", ".join(missing)
    )


# ============================================================
# Basic QC
# ============================================================

if not (
    df["true_label"] == 1
).all():

    raise ValueError(
        "Input contains non-enhancer-like rows."
    )


if df["seq_id"].duplicated().any():

    raise ValueError(
        "Duplicated seq_id detected."
    )


if "window_number" not in df.columns:

    df["window_number"] = (
        df["seq_id"]
        .map(
            parse_window_number
        )
    )


# ============================================================
# Define transparent selection hierarchy
#
# Primary:
#   1. highest cnn_consensus_percentile
#
# Exact ties only:
#   2. highest cnn_ensemble_prob
#   3. lowest cnn_seed_percentile_sd
#   4. lowest cnn_seed_sd
#   5. lowest window number
#
# The final window-number rule is only a deterministic fallback.
# ============================================================

sorted_df = (
    df.sort_values(
        [
            "region_id",
            "cnn_consensus_percentile",
            "cnn_ensemble_prob",
            "cnn_seed_percentile_sd",
            "cnn_seed_sd",
            "window_number",
        ],
        ascending=[
            True,   # region
            False,  # consensus percentile: higher
            False,  # ensemble probability: higher
            True,   # seed percentile SD: lower
            True,   # seed probability SD: lower
            True,   # deterministic fallback
        ],
        kind="mergesort",
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# Detect exact primary-score ties for audit
# ============================================================

region_max = (
    df.groupby(
        "region_id"
    )["cnn_consensus_percentile"]
    .transform(
        "max"
    )
)


top_primary = (
    df.loc[
        df["cnn_consensus_percentile"]
        ==
        region_max
    ]
    .copy()
)


tie_counts = (
    top_primary.groupby(
        "region_id"
    )
    .size()
)


tie_regions = set(
    tie_counts[
        tie_counts > 1
    ].index
)


tie_audit = (
    sorted_df.loc[
        sorted_df[
            "region_id"
        ].isin(
            tie_regions
        )
    ]
    .copy()
)


# Rank within tied regions under the final hierarchy

if len(tie_audit) > 0:

    tie_audit[
        "tie_break_rank"
    ] = (
        tie_audit.groupby(
            "region_id"
        )
        .cumcount()
        + 1
    )

    tie_audit[
        "selected_after_tie_break"
    ] = (
        tie_audit[
            "tie_break_rank"
        ]
        == 1
    )


tie_audit.to_csv(
    TIE_AUDIT_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Final one-window-per-region set
# ============================================================

final_df = (
    sorted_df
    .drop_duplicates(
        subset=[
            "region_id"
        ],
        keep="first",
    )
    .copy()
)


# ============================================================
# Final QC
# ============================================================

n_regions_input = (
    df["region_id"]
    .nunique()
)

n_regions_final = (
    final_df["region_id"]
    .nunique()
)


if n_regions_input != EXPECTED_POSITIVE_REGIONS:

    raise ValueError(
        "Expected the full set of enhancer-like regions, "
        f"found {n_regions_input}."
    )


if n_regions_final != EXPECTED_POSITIVE_REGIONS:

    raise ValueError(
        "Final output does not contain the expected regions: "
        f"{n_regions_final}"
    )


if len(final_df) != EXPECTED_POSITIVE_REGIONS:

    raise ValueError(
        "Final output does not contain exactly "
        "formal windows."
    )


if final_df[
    "region_id"
].duplicated().any():

    raise ValueError(
        "Duplicated region_id remains in final output."
    )


if final_df[
    "seq_id"
].duplicated().any():

    raise ValueError(
        "Duplicated seq_id remains in final output."
    )


# ============================================================
# Add explicit provenance columns
# ============================================================

final_df[
    "Fig2_window_selection_method"
] = (
    "top_10seed_LOCO_consensus_percentile_per_region"
)


final_df[
    "Fig2_primary_selection_score"
] = (
    "cnn_consensus_percentile"
)


final_df[
    "Fig2_tie_break_rule"
] = (
    "ensemble_prob_desc__seed_percentile_sd_asc__"
    "seed_sd_asc__window_number_asc"
)


final_df[
    "had_primary_score_tie"
] = (
    final_df[
        "region_id"
    ].isin(
        tie_regions
    )
)


# ============================================================
# Sort final output
# ============================================================

final_df = (
    final_df.sort_values(
        [
            "heldout_chr",
            "region_id",
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# Write
# ============================================================

final_df.to_csv(
    FINAL_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Summary
# ============================================================

summary = pd.DataFrame(
    [
        {
            "metric":
                "enhancer_like_regions_input",
            "value":
                n_regions_input,
        },
        {
            "metric":
                "final_representative_windows",
            "value":
                len(final_df),
        },
        {
            "metric":
                "regions_with_primary_score_tie",
            "value":
                len(tie_regions),
        },
        {
            "metric":
                "median_consensus_percentile",
            "value":
                float(
                    final_df[
                        "cnn_consensus_percentile"
                    ].median()
                ),
        },
        {
            "metric":
                "mean_consensus_percentile",
            "value":
                float(
                    final_df[
                        "cnn_consensus_percentile"
                    ].mean()
                ),
        },
        {
            "metric":
                "median_ensemble_probability",
            "value":
                float(
                    final_df[
                        "cnn_ensemble_prob"
                    ].median()
                ),
        },
        {
            "metric":
                "mean_ensemble_probability",
            "value":
                float(
                    final_df[
                        "cnn_ensemble_prob"
                    ].mean()
                ),
        },
        {
            "metric":
                "median_seed_percentile_sd",
            "value":
                float(
                    final_df[
                        "cnn_seed_percentile_sd"
                    ].median()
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
print("FIG2 FINAL 10-SEED CONSENSUS REPRESENTATIVE WINDOWS")
print("=" * 72)

print(
    "Enhancer-like regions:                 ",
    n_regions_input,
)

print(
    "Final representative windows:          ",
    len(final_df),
)

print(
    "Regions with primary-score ties:        ",
    len(tie_regions),
)

print(
    "Median consensus percentile:            "
    f"{final_df['cnn_consensus_percentile'].median():.6f}"
)

print(
    "Mean consensus percentile:              "
    f"{final_df['cnn_consensus_percentile'].mean():.6f}"
)

print(
    "Median ensemble probability:            "
    f"{final_df['cnn_ensemble_prob'].median():.6f}"
)


if len(tie_regions) > 0:

    print()
    print("Resolved tied regions:")

    selected_ties = (
        final_df.loc[
            final_df[
                "had_primary_score_tie"
            ]
        ]
    )

    for _, row in selected_ties.iterrows():

        print(
            f"  {row['region_id']} -> "
            f"{row['seq_id']}"
        )


print()
print("Final master:")
print(
    FINAL_OUT
)

print()
print("Tie audit:")
print(
    TIE_AUDIT_OUT
)

print()
print("Summary:")
print(
    SUMMARY_OUT
)

print("=" * 72)
print("DONE")
print("=" * 72)
