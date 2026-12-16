#!/usr/bin/env python3

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = (
    os.getcwd()
)

HARMONIZED_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "CNN_10seed_harmonization_audit",
    "CNN_LOCO_10seed_harmonized_master.tsv",
)

REPRESENTATIVE_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "01_representative_windows",
    "Fig2_enhancer_like_consensus_top1_windows.tsv",
)

OUTDIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "03_representative_seed_selection",
)

os.makedirs(
    OUTDIR,
    exist_ok=True,
)

OUTFILE = os.path.join(
    OUTDIR,
    "Fig2_representative_seed_LOO9_consensus_agreement.tsv",
)

SUMMARY_OUT = os.path.join(
    OUTDIR,
    "Fig2_representative_seed_selection_summary.tsv",
)


# ============================================================
# Formal CNN seeds
# ============================================================

SEEDS = [
    42,
    123,
    2026,
    664684501,
    859609197,
    105651906,
    977183659,
    1487811888,
    691137218,
    1193477591,
]


# ============================================================
# Helpers
# ============================================================

def percentile_rank(values):

    s = pd.Series(
        values
    )

    ranks = s.rank(
        method="average",
        ascending=True,
    )

    n = len(
        s
    )

    if n == 1:

        return pd.Series(
            [0.5],
            index=s.index,
            dtype=float,
        )

    return (
        ranks - 0.5
    ) / n


def safe_spearman(x, y):

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    if len(x) != len(y):

        raise ValueError(
            "Spearman vectors have different lengths."
        )

    if np.std(x) == 0 or np.std(y) == 0:

        return np.nan, np.nan

    result = spearmanr(
        x,
        y,
    )

    return (
        float(result.statistic),
        float(result.pvalue),
    )


# ============================================================
# Read data
# ============================================================

harm = pd.read_csv(
    HARMONIZED_FILE,
    sep="\t",
)

rep = pd.read_csv(
    REPRESENTATIVE_FILE,
    sep="\t",
)


# ============================================================
# Required columns
# ============================================================

required_harm = [
    "seq_id",
]

for seed in SEEDS:

    required_harm.append(
        f"percentile_seed_{seed}"
    )


missing = [
    col
    for col in required_harm
    if col not in harm.columns
]

if missing:

    raise ValueError(
        "Harmonized master missing columns:\n"
        +
        "\n".join(
            missing
        )
    )


required_rep = [
    "seq_id",
    "region_id",
    "fold",
    "heldout_chr",
    "cnn_consensus_percentile",
]


missing = [
    col
    for col in required_rep
    if col not in rep.columns
]

if missing:

    raise ValueError(
        "Representative master missing columns:\n"
        +
        "\n".join(
            missing
        )
    )


# ============================================================
# Basic QC
# ============================================================

if harm[
    "seq_id"
].duplicated().any():

    raise ValueError(
        "Duplicated seq_id in harmonized master."
    )


if rep[
    "seq_id"
].duplicated().any():

    raise ValueError(
        "Duplicated seq_id in representative master."
    )


if len(
    rep
) != EXPECTED_POSITIVE_REGIONS:

    raise ValueError(
        "Expected the full set of representative windows, "
        f"found {len(rep)}."
    )


# ============================================================
# Join per-seed percentile scores onto the exact formal
# Fig2 representative windows
# ============================================================

seed_cols = [
    f"percentile_seed_{seed}"
    for seed in SEEDS
]


dat = rep.merge(
    harm[
        [
            "seq_id",
            *seed_cols,
        ]
    ],
    on="seq_id",
    how="left",
    validate="one_to_one",
)


if dat[
    seed_cols
].isna().any().any():

    bad = dat.loc[
        dat[
            seed_cols
        ].isna().any(
            axis=1
        ),
        "seq_id",
    ].head(
        20
    ).tolist()

    raise RuntimeError(
        "Some representative windows are missing "
        "per-seed percentile scores. Examples:\n"
        +
        "\n".join(
            bad
        )
    )


# ============================================================
# Candidate representative seed evaluation
#
# For each candidate seed:
#
# 1. Remove that seed.
# 2. Average percentile rankings from the other 9 seeds.
# 3. Re-rank this LOO9 mean within each held-out chromosome,
#    mirroring the formal consensus-score logic.
# 4. Compare the candidate seed's percentile ranking against
#    the independent LOO9 consensus.
#
# This prevents self-inclusion in seed selection.
# ============================================================

rows = []


for candidate_seed in SEEDS:

    candidate_col = (
        f"percentile_seed_{candidate_seed}"
    )

    other_cols = [
        f"percentile_seed_{seed}"
        for seed in SEEDS
        if seed != candidate_seed
    ]


    current = dat[
        [
            "seq_id",
            "heldout_chr",
            "cnn_consensus_percentile",
            candidate_col,
            *other_cols,
        ]
    ].copy()


    # --------------------------------------------
    # LOO9 mean seed percentile
    # --------------------------------------------

    current[
        "loo9_seed_percentile_mean"
    ] = current[
        other_cols
    ].mean(
        axis=1
    )


    # --------------------------------------------
    # Re-percentile within chromosome
    #
    # Mirrors:
    # seed percentile
    # -> mean seed percentiles
    # -> chromosome percentile of consensus
    # --------------------------------------------

    current[
        "loo9_consensus_percentile"
    ] = np.nan


    for chrom, idx in current.groupby(
        "heldout_chr"
    ).groups.items():

        current.loc[
            idx,
            "loo9_consensus_percentile",
        ] = percentile_rank(
            current.loc[
                idx,
                "loo9_seed_percentile_mean",
            ]
        ).to_numpy()


    # --------------------------------------------
    # Primary statistic:
    # candidate seed vs independent LOO9 consensus
    # --------------------------------------------

    rho_loo9, p_loo9 = safe_spearman(
        current[
            candidate_col
        ],
        current[
            "loo9_consensus_percentile"
        ],
    )


    # --------------------------------------------
    # Secondary audit:
    # candidate seed vs original full consensus
    # --------------------------------------------

    rho_full, p_full = safe_spearman(
        current[
            candidate_col
        ],
        current[
            "cnn_consensus_percentile"
        ],
    )


    # --------------------------------------------
    # Absolute percentile difference
    # --------------------------------------------

    abs_diff = np.abs(
        current[
            candidate_col
        ].to_numpy()
        -
        current[
            "loo9_consensus_percentile"
        ].to_numpy()
    )


    rows.append(
        {
            "seed":
                candidate_seed,

            "n_representative_windows":
                len(
                    current
                ),

            "Spearman_seed_vs_LOO9_consensus":
                rho_loo9,

            "P_seed_vs_LOO9_consensus":
                p_loo9,

            "median_abs_percentile_difference_LOO9":
                float(
                    np.median(
                        abs_diff
                    )
                ),

            "mean_abs_percentile_difference_LOO9":
                float(
                    np.mean(
                        abs_diff
                    )
                ),

            "Spearman_seed_vs_full10_consensus":
                rho_full,

            "P_seed_vs_full10_consensus":
                p_full,
        }
    )


# ============================================================
# Rank candidates
#
# Primary:
# highest correlation with independent LOO9 consensus.
#
# Secondary:
# smallest median absolute percentile difference.
# ============================================================

out = pd.DataFrame(
    rows
)


out = out.sort_values(
    [
        "Spearman_seed_vs_LOO9_consensus",
        "median_abs_percentile_difference_LOO9",
    ],
    ascending=[
        False,
        True,
    ],
).reset_index(
    drop=True
)


out[
    "representative_seed_rank"
] = (
    np.arange(
        len(out)
    )
    + 1
)


out[
    "selected_representative_seed"
] = (
    out[
        "representative_seed_rank"
    ]
    == 1
)


out.to_csv(
    OUTFILE,
    sep="\t",
    index=False,
)


# ============================================================
# Summary
# ============================================================

best = out.iloc[
    0
]


summary = pd.DataFrame(
    [
        {
            "metric":
                "n_representative_windows",
            "value":
                len(
                    dat
                ),
        },
        {
            "metric":
                "n_candidate_seeds",
            "value":
                len(
                    SEEDS
                ),
        },
        {
            "metric":
                "selected_representative_seed",
            "value":
                int(
                    best[
                        "seed"
                    ]
                ),
        },
        {
            "metric":
                "selected_seed_Spearman_vs_LOO9_consensus",
            "value":
                float(
                    best[
                        "Spearman_seed_vs_LOO9_consensus"
                    ]
                ),
        },
        {
            "metric":
                "selected_seed_median_abs_percentile_difference_LOO9",
            "value":
                float(
                    best[
                        "median_abs_percentile_difference_LOO9"
                    ]
                ),
        },
        {
            "metric":
                "selected_seed_Spearman_vs_full10_consensus",
            "value":
                float(
                    best[
                        "Spearman_seed_vs_full10_consensus"
                    ]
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
# Console
# ============================================================

print()
print("=" * 80)
print("FIG2 REPRESENTATIVE CNN SEED SELECTION")
print("=" * 80)

print()
print(
    "Selection population:",
    len(
        dat
    ),
    "formal Fig2 representative enhancer-like windows",
)

print()
print(
    out.to_string(
        index=False
    )
)

print()
print("-" * 80)

print(
    "Selected representative seed:",
    int(
        best[
            "seed"
        ]
    ),
)

print(
    "Spearman vs independent LOO9 consensus:",
    f"{best['Spearman_seed_vs_LOO9_consensus']:.6f}",
)

print(
    "Median absolute percentile difference:",
    f"{best['median_abs_percentile_difference_LOO9']:.6f}",
)

print(
    "Spearman vs full 10-seed consensus:",
    f"{best['Spearman_seed_vs_full10_consensus']:.6f}",
)

print()
print(
    "Output:",
    OUTFILE
)

print(
    "Summary:",
    SUMMARY_OUT
)

print("=" * 80)
