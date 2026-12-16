#!/usr/bin/env python3

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


import os
import re
import argparse

import numpy as np
import pandas as pd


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


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--formal_enhancer_windows",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "00_input_audit/"
            "Fig2_enhancer_like_all_10seed_scored_windows.tsv"
        ),
    )

    parser.add_argument(
        "--all_windows",
        default=(
            "input/"
            "dl_input/"
            "all_windows.tsv"
        ),
    )

    parser.add_argument(
        "--harmonized_master",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "CNN_10seed_harmonization_audit/"
            "CNN_LOCO_10seed_harmonized_master.tsv"
        ),
    )

    parser.add_argument(
        "--outdir",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "07_canonical_windows"
        ),
    )

    return parser.parse_args()


def parse_window_number(window_id):

    m = re.search(
        r"__w([0-9]+)$",
        str(window_id),
    )

    if m is None:
        return np.nan

    return int(
        m.group(1)
    )


def main():

    args = parse_args()

    os.makedirs(
        args.outdir,
        exist_ok=True,
    )

    print()
    print("=" * 88)
    print("FIG2 CANONICAL-WINDOW PREPARATION AND AUDIT")
    print("=" * 88)


    # ========================================================
    # 1. Formal enhancer-like regions
    # ========================================================

    print()
    print("Reading formal enhancer-like windows:")
    print(args.formal_enhancer_windows)

    formal = pd.read_csv(
        args.formal_enhancer_windows,
        sep="\t",
    )

    required_formal = [
        "seq_id",
        "region_id",
        "true_label",
    ]

    missing = [
        x
        for x in required_formal
        if x not in formal.columns
    ]

    if missing:

        raise ValueError(
            "Missing columns in formal enhancer-window table:\n"
            +
            "\n".join(missing)
        )

    if not (
        formal["true_label"] == 1
    ).all():

        raise ValueError(
            "Formal enhancer-window input contains rows "
            "with true_label != 1."
        )

    formal_regions = (
        formal[
            ["region_id"]
        ]
        .drop_duplicates()
        .sort_values("region_id")
        .reset_index(drop=True)
    )

    n_regions = len(
        formal_regions
    )

    print(
        "Formal enhancer-like regions:",
        n_regions,
    )

    if n_regions != EXPECTED_POSITIVE_REGIONS:

        raise ValueError(
            f"Expected the full set of enhancer-like regions; found {n_regions}"
        )


    # ========================================================
    # 2. Read original window-definition table
    # ========================================================

    print()
    print("Reading all_windows.tsv:")
    print(args.all_windows)

    windows = pd.read_csv(
        args.all_windows,
        sep="\t",
    )

    required_windows = [
        "region_id",
        "chr",
        "orig_start",
        "orig_end",
        "canonical_start",
        "canonical_end",
        "label_group",
        "window_id",
        "window_start",
        "window_end",
        "window_size",
    ]

    missing = [
        x
        for x in required_windows
        if x not in windows.columns
    ]

    if missing:

        raise ValueError(
            "Missing columns in all_windows.tsv:\n"
            +
            "\n".join(missing)
        )

    if windows[
        "window_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicated window_id values detected in all_windows.tsv."
        )


    # Restrict only to the exact formal enhancer-like regions.
    windows = windows.loc[
        windows["region_id"].isin(
            set(
                formal_regions["region_id"]
            )
        )
    ].copy()

    print(
        "Sliding windows belonging to formal regions:",
        len(windows),
    )

    print(
        "Regions recovered in all_windows.tsv:",
        windows["region_id"].nunique(),
    )

    if windows[
        "region_id"
    ].nunique() != EXPECTED_POSITIVE_REGIONS:

        raise ValueError(
            "Not all formal enhancer-like regions were found "
            "in all_windows.tsv."
        )


    # ========================================================
    # 3. Audit canonical coordinates
    # ========================================================

    coord_cols = [
        "chr",
        "orig_start",
        "orig_end",
        "canonical_start",
        "canonical_end",
    ]

    canonical_count = (
        windows.groupby(
            "region_id"
        )[coord_cols]
        .nunique(
            dropna=False
        )
    )

    bad_regions = canonical_count.loc[
        (
            canonical_count > 1
        ).any(
            axis=1
        )
    ]

    if len(
        bad_regions
    ) > 0:

        bad_out = os.path.join(
            args.outdir,
            "Fig2_canonical_coordinate_inconsistency.tsv",
        )

        bad_regions.to_csv(
            bad_out,
            sep="\t",
        )

        raise ValueError(
            "Some regions have inconsistent canonical coordinates "
            "across their sliding windows.\n"
            f"See: {bad_out}"
        )


    canonical_regions = (
        windows[
            [
                "region_id",
                "chr",
                "orig_start",
                "orig_end",
                "canonical_start",
                "canonical_end",
                "label_group",
            ]
        ]
        .drop_duplicates(
            subset=[
                "region_id"
            ]
        )
        .copy()
    )


    canonical_regions[
        "canonical_width"
    ] = (
        canonical_regions[
            "canonical_end"
        ]
        -
        canonical_regions[
            "canonical_start"
        ]
    )


    print()
    print("Canonical width distribution:")

    print(
        canonical_regions[
            "canonical_width"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )


    # ========================================================
    # 4. Does canonical interval already exist as one of the
    #    formal sliding windows?
    # ========================================================

    windows[
        "is_exact_canonical_window"
    ] = (
        (
            windows[
                "window_start"
            ]
            ==
            windows[
                "canonical_start"
            ]
        )
        &
        (
            windows[
                "window_end"
            ]
            ==
            windows[
                "canonical_end"
            ]
        )
    )


    exact_counts = (
        windows.groupby(
            "region_id"
        )[
            "is_exact_canonical_window"
        ]
        .sum()
    )


    n_zero = int(
        (
            exact_counts == 0
        ).sum()
    )

    n_one = int(
        (
            exact_counts == 1
        ).sum()
    )

    n_multiple = int(
        (
            exact_counts > 1
        ).sum()
    )


    print()
    print("Exact canonical-window matching:")
    print(
        "  Regions with 0 exact window:",
        n_zero,
    )
    print(
        "  Regions with 1 exact window:",
        n_one,
    )
    print(
        "  Regions with >1 exact window:",
        n_multiple,
    )


    audit_counts = (
        exact_counts
        .rename(
            "n_exact_canonical_windows"
        )
        .reset_index()
    )

    audit_counts_out = os.path.join(
        args.outdir,
        "Fig2_canonical_exact_window_match_audit.tsv",
    )

    audit_counts.to_csv(
        audit_counts_out,
        sep="\t",
        index=False,
    )


    # ========================================================
    # 5. Extract exact canonical rows
    # ========================================================

    exact = windows.loc[
        windows[
            "is_exact_canonical_window"
        ]
    ].copy()


    if len(
        exact
    ) > 0:

        exact[
            "window_number"
        ] = exact[
            "window_id"
        ].map(
            parse_window_number
        )


        print()
        print("Which sliding-window number equals canonical?")

        print(
            exact[
                "window_number"
            ]
            .value_counts(
                dropna=False
            )
            .sort_index()
            .to_string()
        )


    # ========================================================
    # IMPORTANT:
    #
    # Formal primary route can directly reuse old 10-seed
    # predictions ONLY if every formal region has exactly one
    # canonical interval represented among existing windows.
    # ========================================================

    if not (
        n_zero == 0
        and
        n_one == EXPECTED_POSITIVE_REGIONS
        and
        n_multiple == 0
    ):

        unmatched_regions = audit_counts.loc[
            audit_counts[
                "n_exact_canonical_windows"
            ]
            !=
            1
        ].copy()

        unmatched_out = os.path.join(
            args.outdir,
            "Fig2_canonical_regions_without_unique_existing_window.tsv",
        )

        unmatched_regions.to_csv(
            unmatched_out,
            sep="\t",
            index=False,
        )


        # Still write the region coordinate table.
        canonical_coord_out = os.path.join(
            args.outdir,
            "Fig2_canonical_region_coordinates.tsv",
        )

        canonical_regions.to_csv(
            canonical_coord_out,
            sep="\t",
            index=False,
        )


        print()
        print("=" * 88)
        print("CANONICAL WINDOWS ARE NOT ALL DIRECTLY REPRESENTED")
        print("=" * 88)
        print()
        print(
            "Do NOT reuse the old 10-seed prediction table yet."
        )
        print(
            "Canonical sequences will need to be explicitly extracted "
            "and scored."
        )
        print()
        print(
            "Canonical coordinate table:"
        )
        print(
            canonical_coord_out
        )
        print()
        print(
            "Non-unique / unmatched regions:"
        )
        print(
            unmatched_out
        )
        print("=" * 88)

        return


    # ========================================================
    # 6. All canonical intervals already exist.
    #
    #    Now we can directly reuse their exact existing CNN
    #    scores instead of rerunning the 10 CNNs.
    # ========================================================

    print()
    print(
        "PASS: every enhancer-like region has exactly one "
        "existing window equal to its canonical interval."
    )


    canonical = exact[
        [
            "region_id",
            "chr",
            "orig_start",
            "orig_end",
            "canonical_start",
            "canonical_end",
            "label_group",
            "window_id",
            "window_start",
            "window_end",
            "window_size",
            "window_number",
        ]
    ].copy()


    canonical = canonical.rename(
        columns={
            "window_id":
                "seq_id",
        }
    )


    if len(
        canonical
    ) != EXPECTED_POSITIVE_REGIONS:

        raise RuntimeError(
            f"Expected the full set of canonical rows; found {len(canonical)}"
        )


    if canonical[
        "region_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicated region_id in canonical-window table."
        )


    if canonical[
        "seq_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicated seq_id in canonical-window table."
        )


    # ========================================================
    # 7. Join exact existing 10-seed scores
    # ========================================================

    print()
    print("Reading harmonized 10-seed master:")
    print(args.harmonized_master)


    harmonized = pd.read_csv(
        args.harmonized_master,
        sep="\t",
    )


    required_harmonized = [
        "seq_id",
        "true_label",
        "cnn_ensemble_prob",
        "cnn_ensemble_median_prob",
        "cnn_seed_sd",
        "cnn_seed_range",
        "cnn_chr_percentile",
        "cnn_seed_percentile_mean",
        "cnn_seed_percentile_sd",
        "cnn_seed_percentile_range",
        "fold",
        "heldout_chr",
    ]


    for seed in SEEDS:

        required_harmonized.extend(
            [
                f"prob_seed_{seed}",
                f"percentile_seed_{seed}",
            ]
        )


    missing = [
        x
        for x in required_harmonized
        if x not in harmonized.columns
    ]

    if missing:

        raise ValueError(
            "Missing required columns in harmonized master:\n"
            +
            "\n".join(missing)
        )


    harmonized = harmonized[
        required_harmonized
    ].copy()


    scored = canonical.merge(
        harmonized,
        on="seq_id",
        how="left",
        validate="one_to_one",
    )


    score_cols = [
        "cnn_ensemble_prob",
        "cnn_seed_sd",
    ]


    for seed in SEEDS:

        score_cols.extend(
            [
                f"prob_seed_{seed}",
                f"percentile_seed_{seed}",
            ]
        )


    if scored[
        score_cols
    ].isna().any().any():

        bad = scored.loc[
            scored[
                score_cols
            ].isna().any(
                axis=1
            ),
            [
                "region_id",
                "seq_id",
            ],
        ]

        raise RuntimeError(
            "Some canonical windows do not have existing "
            "10-seed predictions:\n"
            +
            bad.head(
                20
            ).to_string(
                index=False
            )
        )


    # ========================================================
    # 8. Reconstruct the exact formal 10-seed consensus
    #
    # The previous harmonization master already contains the
    # individual chromosome percentiles.
    #
    # For the canonical subset we preserve the already defined
    # formal cnn_consensus_percentile if available in the
    # formal scored enhancer-window table.
    #
    # Do NOT invent a new consensus definition here.
    # ========================================================

    consensus_cols = [
        "seq_id",
        "cnn_consensus_rank_mean",
        "cnn_consensus_percentile",
    ]


    missing_consensus = [
        x
        for x in consensus_cols
        if x not in formal.columns
    ]


    if missing_consensus:

        raise ValueError(
            "Formal enhancer-window table does not contain the "
            "existing consensus columns required to preserve "
            "the exact Fig1/Fig2 consensus definition:\n"
            +
            "\n".join(
                missing_consensus
            )
        )


    scored = scored.merge(
        formal[
            consensus_cols
        ],
        on="seq_id",
        how="left",
        validate="one_to_one",
    )


    if scored[
        "cnn_consensus_percentile"
    ].isna().any():

        raise RuntimeError(
            "Missing formal consensus percentile for canonical windows."
        )


    # ========================================================
    # 9. Primary full canonical set
    # ========================================================

    scored = scored.sort_values(
        [
            "region_id",
        ]
    ).reset_index(
        drop=True
    )


    full_out = os.path.join(
        args.outdir,
        "Fig2_canonical_windows_10seed_scored.tsv",
    )


    scored.to_csv(
        full_out,
        sep="\t",
        index=False,
    )


    summary_rows = [
        {
            "metric":
                "n_formal_enhancer_like_regions",
            "value":
                EXPECTED_POSITIVE_REGIONS,
        },
        {
            "metric":
                "n_canonical_windows",
            "value":
                len(
                    scored
                ),
        },
        {
            "metric":
                "n_regions_with_exact_existing_canonical_window",
            "value":
                n_one,
        },
        {
            "metric":
                "median_canonical_width_bp",
            "value":
                float(
                    scored[
                        "window_size"
                    ].median()
                ),
        },
        {
            "metric":
                "median_canonical_consensus_percentile",
            "value":
                float(
                    scored[
                        "cnn_consensus_percentile"
                    ].median()
                ),
        },
        {
            "metric":
                "median_canonical_ensemble_prob",
            "value":
                float(
                    scored[
                        "cnn_ensemble_prob"
                    ].median()
                ),
        },
    ]
    summary = pd.DataFrame(summary_rows)
    summary_out = os.path.join(args.outdir, "Fig2_canonical_window_preparation_summary.tsv")
    summary.to_csv(summary_out, sep="\t", index=False)
    print("Canonical-window preparation complete:", full_out)


if __name__ == "__main__":
    main()
