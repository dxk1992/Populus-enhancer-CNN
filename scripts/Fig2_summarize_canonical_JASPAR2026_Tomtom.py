#!/usr/bin/env python3

import os
import re
import argparse

import numpy as np
import pandas as pd


# ============================================================
# Formal settings
# ============================================================

SIGNIFICANCE_Q = 0.05
N_EXPECTED_PATTERNS = 11


# ============================================================
# Parse JASPAR MEME motif names
# ============================================================

def read_jaspar_meme_metadata(meme_file):

    rows = []

    with open(
        meme_file,
        "r",
        encoding="utf-8",
    ) as handle:

        for line in handle:

            line = line.strip()

            if not line.startswith(
                "MOTIF "
            ):
                continue

            parts = line.split(
                None,
                2,
            )

            if len(parts) < 2:
                continue

            motif_id = parts[1]

            if len(parts) >= 3:
                motif_name = parts[2]
            else:
                motif_name = motif_id

            rows.append(
                {
                    "Target_ID":
                        motif_id,

                    "JASPAR_motif_name":
                        motif_name,
                }
            )

    metadata = pd.DataFrame(
        rows
    )

    if metadata.empty:
        raise RuntimeError(
            "No MOTIF entries were found in JASPAR MEME file."
        )

    metadata = metadata.drop_duplicates(
        subset=[
            "Target_ID"
        ]
    )

    return metadata


# ============================================================
# Natural canonical pattern order
# ============================================================

def pattern_number(motif_id):

    match = re.search(
        r"pattern_(\d+)$",
        str(motif_id),
    )

    if match is None:
        return 999999

    return int(
        match.group(1)
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tomtom",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "12_canonical_JASPAR2026_Tomtom_annotation/"
            "tomtom/"
            "tomtom.tsv"
        ),
    )

    parser.add_argument(
        "--jaspar_meme",
        default=(
            "input/"
            "motif/"
            "JASPAR2026_CORE_plants_non-redundant_pfms_meme.txt"
        ),
    )

    parser.add_argument(
        "--pattern_master",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "11_canonical_pattern_export/"
            "canonical_positive_pattern_master.tsv"
        ),
    )

    parser.add_argument(
        "--outdir",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "12_canonical_JASPAR2026_Tomtom_annotation/"
            "summary"
        ),
    )

    args = parser.parse_args()

    os.makedirs(
        args.outdir,
        exist_ok=True,
    )

    print()
    print("=" * 90)
    print("FIG2 CANONICAL P0-P10 JASPAR2026 TOMTOM ANNOTATION")
    print("=" * 90)

    print()
    print(
        "Tomtom:",
        args.tomtom,
    )

    print(
        "JASPAR:",
        args.jaspar_meme,
    )

    print(
        "Significant match definition:",
        f"q < {SIGNIFICANCE_Q}",
    )

    # ========================================================
    # Read canonical pattern metadata
    # ========================================================

    master = pd.read_csv(
        args.pattern_master,
        sep="\t",
    )

    required_master = [
        "motif_id",
        "route",
        "pattern",
        "seqlet_support",
        "consensus_sequence",
    ]

    missing = [
        x
        for x in required_master
        if x not in master.columns
    ]

    if missing:
        raise ValueError(
            "Missing pattern-master columns: "
            +
            ", ".join(
                missing
            )
        )

    canonical = master.loc[
        master[
            "route"
        ]
        ==
        "canonical_full"
    ].copy()

    canonical[
        "pattern_number"
    ] = canonical[
        "motif_id"
    ].map(
        pattern_number
    )

    canonical = canonical.sort_values(
        "pattern_number"
    ).reset_index(
        drop=True
    )

    if len(
        canonical
    ) != N_EXPECTED_PATTERNS:

        raise RuntimeError(
            f"Expected {N_EXPECTED_PATTERNS} canonical patterns; "
            f"found {len(canonical)}."
        )

    canonical_ids = set(
        canonical[
            "motif_id"
        ].astype(
            str
        )
    )

    # ========================================================
    # Read JASPAR motif names
    # ========================================================

    jaspar_metadata = read_jaspar_meme_metadata(
        args.jaspar_meme
    )

    print()
    print(
        "JASPAR CORE Plants motifs:",
        len(
            jaspar_metadata
        ),
    )

    # ========================================================
    # Read Tomtom
    # ========================================================

    tomtom = pd.read_csv(
        args.tomtom,
        sep="\t",
        comment="#",
    )

    required_tomtom = [
        "Query_ID",
        "Target_ID",
        "Optimal_offset",
        "p-value",
        "E-value",
        "q-value",
        "Overlap",
        "Query_consensus",
        "Target_consensus",
        "Orientation",
    ]

    missing = [
        x
        for x in required_tomtom
        if x not in tomtom.columns
    ]

    if missing:
        raise ValueError(
            "Missing Tomtom columns: "
            +
            ", ".join(
                missing
            )
        )

    numeric_columns = [
        "Optimal_offset",
        "p-value",
        "E-value",
        "q-value",
        "Overlap",
    ]

    for column in numeric_columns:

        tomtom[
            column
        ] = pd.to_numeric(
            tomtom[
                column
            ],
            errors="coerce",
        )

    if tomtom[
        [
            "p-value",
            "E-value",
            "q-value",
            "Overlap",
        ]
    ].isna().any().any():

        raise RuntimeError(
            "NA detected in required Tomtom numeric fields."
        )

    # ========================================================
    # Confirm only formal canonical queries are present
    # ========================================================

    observed_query_ids = set(
        tomtom[
            "Query_ID"
        ].astype(
            str
        )
    )

    unexpected = (
        observed_query_ids
        -
        canonical_ids
    )

    if unexpected:

        raise RuntimeError(
            "Unexpected query IDs in Tomtom results: "
            +
            ", ".join(
                sorted(
                    unexpected
                )
            )
        )

    missing_queries = (
        canonical_ids
        -
        observed_query_ids
    )

    if missing_queries:

        raise RuntimeError(
            "Canonical queries missing from Tomtom results: "
            +
            ", ".join(
                sorted(
                    missing_queries
                )
            )
        )

    # ========================================================
    # Add JASPAR motif names
    # ========================================================

    hits = tomtom.merge(
        jaspar_metadata,
        on="Target_ID",
        how="left",
    )

    hits[
        "JASPAR_motif_name"
    ] = hits[
        "JASPAR_motif_name"
    ].fillna(
        hits[
            "Target_ID"
        ]
    )

    hits[
        "significant_q_lt_0p05"
    ] = (
        hits[
            "q-value"
        ]
        <
        SIGNIFICANCE_Q
    )

    # ========================================================
    # Deterministic ranking
    # ========================================================

    hits = hits.sort_values(
        [
            "Query_ID",
            "q-value",
            "p-value",
            "E-value",
            "Overlap",
            "Target_ID",
        ],
        ascending=[
            True,
            True,
            True,
            True,
            False,
            True,
        ],
        kind="mergesort",
    ).reset_index(
        drop=True
    )

    hits[
        "rank_within_query"
    ] = (
        hits.groupby(
            "Query_ID"
        )
        .cumcount()
        +
        1
    )

    # ========================================================
    # Significant hits
    # ========================================================

    significant = hits.loc[
        hits[
            "significant_q_lt_0p05"
        ]
    ].copy()

    # ========================================================
    # Top 5 hits
    # ========================================================

    top5 = hits.loc[
        hits[
            "rank_within_query"
        ]
        <=
        5
    ].copy()

    # ========================================================
    # Best hit for each query
    # ========================================================

    best = (
        hits
        .sort_values(
            [
                "Query_ID",
                "rank_within_query",
            ]
        )
        .groupby(
            "Query_ID",
            as_index=False,
            sort=False,
        )
        .first()
    )

    # ========================================================
    # Formal annotation summary
    # ========================================================

    summary_rows = []

    for _, pattern_row in canonical.iterrows():

        query_id = str(
            pattern_row[
                "motif_id"
            ]
        )

        query_hits = hits.loc[
            hits[
                "Query_ID"
            ]
            ==
            query_id
        ].copy()

        query_sig = query_hits.loc[
            query_hits[
                "significant_q_lt_0p05"
            ]
        ].copy()

        if query_hits.empty:

            summary_rows.append(
                {
                    "motif_id":
                        query_id,

                    "pattern":
                        pattern_row[
                            "pattern"
                        ],

                    "seqlet_support":
                        pattern_row[
                            "seqlet_support"
                        ],

                    "de_novo_consensus":
                        pattern_row[
                            "consensus_sequence"
                        ],

                    "annotation_status":
                        "unresolved",

                    "n_significant_hits_q_lt_0p05":
                        0,

                    "best_JASPAR_ID":
                        np.nan,

                    "best_JASPAR_name":
                        np.nan,

                    "best_qvalue":
                        np.nan,

                    "best_pvalue":
                        np.nan,

                    "best_Evalue":
                        np.nan,

                    "best_overlap":
                        np.nan,

                    "best_orientation":
                        np.nan,

                    "best_target_consensus":
                        np.nan,
                }
            )

            continue

        best_row = query_hits.iloc[
            0
        ]

        significant_best = (
            float(
                best_row[
                    "q-value"
                ]
            )
            <
            SIGNIFICANCE_Q
        )

        if significant_best:

            status = "matched"

        else:

            status = "unresolved"

        summary_rows.append(
            {
                "motif_id":
                    query_id,

                "pattern":
                    pattern_row[
                        "pattern"
                    ],

                "seqlet_support":
                    pattern_row[
                        "seqlet_support"
                    ],

                "de_novo_consensus":
                    pattern_row[
                        "consensus_sequence"
                    ],

                "annotation_status":
                    status,

                "n_significant_hits_q_lt_0p05":
                    len(
                        query_sig
                    ),

                "best_JASPAR_ID":
                    best_row[
                        "Target_ID"
                    ],

                "best_JASPAR_name":
                    best_row[
                        "JASPAR_motif_name"
                    ],

                "best_qvalue":
                    best_row[
                        "q-value"
                    ],

                "best_pvalue":
                    best_row[
                        "p-value"
                    ],

                "best_Evalue":
                    best_row[
                        "E-value"
                    ],

                "best_overlap":
                    best_row[
                        "Overlap"
                    ],

                "best_orientation":
                    best_row[
                        "Orientation"
                    ],

                "best_target_consensus":
                    best_row[
                        "Target_consensus"
                    ],
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary[
        "pattern_number"
    ] = summary[
        "motif_id"
    ].map(
        pattern_number
    )

    summary = summary.sort_values(
        "pattern_number"
    ).drop(
        columns=[
            "pattern_number"
        ]
    ).reset_index(
        drop=True
    )

    # ========================================================
    # Write files
    # ========================================================

    all_out = os.path.join(
        args.outdir,
        "canonical_P0_P10_JASPAR2026_Tomtom_all_hits.tsv",
    )

    significant_out = os.path.join(
        args.outdir,
        "canonical_P0_P10_JASPAR2026_Tomtom_significant_q0p05.tsv",
    )

    top5_out = os.path.join(
        args.outdir,
        "canonical_P0_P10_JASPAR2026_Tomtom_top5_hits.tsv",
    )

    best_out = os.path.join(
        args.outdir,
        "canonical_P0_P10_JASPAR2026_Tomtom_best_hits.tsv",
    )

    summary_out = os.path.join(
        args.outdir,
        "canonical_P0_P10_JASPAR2026_annotation_summary.tsv",
    )

    hits.to_csv(
        all_out,
        sep="\t",
        index=False,
    )

    significant.to_csv(
        significant_out,
        sep="\t",
        index=False,
    )

    top5.to_csv(
        top5_out,
        sep="\t",
        index=False,
    )

    best.to_csv(
        best_out,
        sep="\t",
        index=False,
    )

    summary.to_csv(
        summary_out,
        sep="\t",
        index=False,
    )

    # ========================================================
    # Console
    # ========================================================

    print()
    print("=" * 90)
    print("CANONICAL JASPAR2026 ANNOTATION COMPLETE")
    print("=" * 90)

    print()
    print(
        summary[
            [
                "pattern",
                "seqlet_support",
                "annotation_status",
                "best_JASPAR_ID",
                "best_JASPAR_name",
                "best_qvalue",
                "best_overlap",
                "best_orientation",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Matched patterns (q < 0.05):",
        int(
            (
                summary[
                    "annotation_status"
                ]
                ==
                "matched"
            ).sum()
        ),
        "/",
        len(
            summary
        ),
    )

    print(
        "Unresolved patterns:",
        int(
            (
                summary[
                    "annotation_status"
                ]
                ==
                "unresolved"
            ).sum()
        ),
    )

    print()
    print(
        "Formal annotation summary:"
    )

    print(
        summary_out
    )

    print("=" * 90)


if __name__ == "__main__":

    main()
