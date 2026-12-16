#!/usr/bin/env python3

import os
import argparse

import h5py
import numpy as np
import pandas as pd


# ============================================================
# Canonical interpretation
# ============================================================

ROUTES = {

    "canonical_full": (
        "results/"
        "deep_learning_sequence_grammar/"
        "Fig2_10seed_consensus_interpretation/"
        "09_canonical_TFMoDISco/"
        "ALL/"
        "ALL_TFMoDISco_results.h5"
    ),

}


BASES = np.asarray(
    [
        "A",
        "C",
        "G",
        "T",
    ]
)


EXPECTED_PATTERN_COUNTS = {

    "canonical_full":
        11,

}


# ============================================================
# Helpers
# ============================================================

def decode_array(arr):

    result = []

    for value in np.asarray(
        arr
    ).reshape(
        -1
    ):

        if isinstance(
            value,
            bytes,
        ):

            result.append(
                value.decode(
                    "utf-8"
                )
            )

        elif isinstance(
            value,
            np.bytes_,
        ):

            result.append(
                value.decode(
                    "utf-8"
                )
            )

        else:

            result.append(
                str(
                    value
                )
            )

    return result


def natural_pattern_key(
    pattern_name,
):

    try:

        return int(
            pattern_name
            .split(
                "_"
            )[
                -1
            ]
        )

    except Exception:

        return 999999


# ============================================================
# Locate positive TF-MoDISco metacluster
# ============================================================

def get_positive_metacluster(
    h5,
):

    root = (
        "metacluster_idx_to_submetacluster_results"
    )


    if root not in h5:

        raise KeyError(
            f"Missing H5 group: {root}"
        )


    candidates = []


    for metacluster in h5[
        root
    ].keys():

        activity_hits = []


        def visitor(
            name,
            obj,
        ):

            if not isinstance(
                obj,
                h5py.Dataset,
            ):

                return


            if name.endswith(
                "activity_pattern"
            ):

                activity_hits.append(
                    name
                )


        group = h5[
            f"{root}/{metacluster}"
        ]


        group.visititems(
            visitor
        )


        if len(
            activity_hits
        ) == 0:

            continue


        activity_path = (
            f"{root}/"
            f"{metacluster}/"
            f"{activity_hits[0]}"
        )


        activity = np.asarray(
            h5[
                activity_path
            ][()]
        ).reshape(
            -1
        )


        if (
            len(
                activity
            )
            ==
            1
            and
            float(
                activity[
                    0
                ]
            )
            >
            0
        ):

            candidates.append(
                metacluster
            )


    if len(
        candidates
    ) != 1:

        raise RuntimeError(
            "Expected exactly one positive metacluster; "
            f"found: {candidates}"
        )


    return candidates[
        0
    ]


# ============================================================
# Extract sequence matrix
# ============================================================

def get_sequence_matrix(
    pattern_group,
):

    preferred_paths = [

        "sequence/fwd",

        "sequence",
    ]


    for path in preferred_paths:

        try:

            obj = pattern_group[
                path
            ]

        except Exception:

            continue


        if isinstance(
            obj,
            h5py.Dataset,
        ):

            arr = np.asarray(
                obj[()]
            )


            if (
                arr.ndim
                ==
                2
                and
                4
                in
                arr.shape
            ):

                return arr


    hits = []


    def visitor(
        name,
        obj,
    ):

        if not isinstance(
            obj,
            h5py.Dataset,
        ):

            return


        if (
            len(
                obj.shape
            )
            ==
            2
            and
            4
            in
            obj.shape
            and
            "sequence"
            in
            name.lower()
        ):

            hits.append(
                name
            )


    pattern_group.visititems(
        visitor
    )


    if len(
        hits
    ) == 0:

        raise RuntimeError(
            "Could not locate sequence matrix "
            "inside TF-MoDISco pattern."
        )


    return np.asarray(
        pattern_group[
            hits[
                0
            ]
        ][()]
    )


# ============================================================
# Orient matrix to L x 4
# ============================================================

def orient_matrix(
    matrix,
):

    matrix = np.asarray(
        matrix,
        dtype=float,
    )


    if matrix.ndim != 2:

        raise ValueError(
            "Pattern matrix must be 2D; "
            f"found shape={matrix.shape}"
        )


    if matrix.shape[
        1
    ] == 4:

        return matrix


    if matrix.shape[
        0
    ] == 4:

        return matrix.T


    raise ValueError(
        "Could not orient pattern matrix: "
        f"{matrix.shape}"
    )


# ============================================================
# Convert aggregated sequence matrix to PWM
# ============================================================

def matrix_to_pwm(
    matrix,
):

    matrix = np.asarray(
        matrix,
        dtype=float,
    )


    if (
        matrix.ndim != 2
        or
        matrix.shape[
            1
        ]
        !=
        4
    ):

        raise ValueError(
            "Expected L x 4 matrix; "
            f"found {matrix.shape}"
        )


    row_sums = matrix.sum(
        axis=1,
        keepdims=True,
    )


    pwm = np.zeros_like(
        matrix,
        dtype=float,
    )


    valid = (
        row_sums[
            :,
            0
        ]
        >
        0
    )


    pwm[
        valid
    ] = (
        matrix[
            valid
        ]
        /
        row_sums[
            valid
        ]
    )


    pwm[
        ~valid
    ] = 0.25


    # Tiny numerical pseudocount.
    eps = 1e-6


    pwm = (
        pwm
        +
        eps
    )


    pwm = (
        pwm
        /
        pwm.sum(
            axis=1,
            keepdims=True,
        )
    )


    return pwm


# ============================================================
# Consensus and information content
# ============================================================

def consensus_from_pwm(
    pwm,
):

    idx = np.argmax(
        pwm,
        axis=1,
    )


    return "".join(
        BASES[
            idx
        ]
    )


def information_content(
    pwm,
):

    pwm = np.asarray(
        pwm,
        dtype=float,
    )


    with np.errstate(
        divide="ignore",
        invalid="ignore",
    ):

        log_term = np.where(
            pwm > 0,
            np.log2(
                pwm
                /
                0.25
            ),
            0.0,
        )


    ic = np.sum(
        pwm
        *
        log_term,
        axis=1,
    )


    return ic


# ============================================================
# Pattern seqlet support
# ============================================================

def get_pattern_support(
    pattern_group,
):

    preferred_paths = [

        "seqlets_and_alnmts/seqlets",

        "seqlets",
    ]


    for path in preferred_paths:

        try:

            obj = pattern_group[
                path
            ]

        except Exception:

            continue


        if (
            isinstance(
                obj,
                h5py.Dataset,
            )
            and
            len(
                obj.shape
            )
            >=
            1
        ):

            return int(
                obj.shape[
                    0
                ]
            )


    counts = []


    def visitor(
        name,
        obj,
    ):

        if not isinstance(
            obj,
            h5py.Dataset,
        ):

            return


        if (
            "seqlet"
            in
            name.lower()
            and
            len(
                obj.shape
            )
            >=
            1
            and
            obj.shape[
                0
            ]
            >
            0
        ):

            counts.append(
                int(
                    obj.shape[
                        0
                    ]
                )
            )


    pattern_group.visititems(
        visitor
    )


    if len(
        counts
    ) == 0:

        return np.nan


    values, frequencies = np.unique(
        counts,
        return_counts=True,
    )


    return int(
        values[
            np.argmax(
                frequencies
            )
        ]
    )


# ============================================================
# Write one PWM table
# ============================================================

def write_pwm_table(
    pwm,
    outfile,
):

    df = pd.DataFrame(
        pwm,
        columns=[
            "A",
            "C",
            "G",
            "T",
        ],
    )


    df.insert(
        0,
        "position",
        np.arange(
            1,
            len(
                df
            )
            +
            1,
        ),
    )


    df.to_csv(
        outfile,
        sep="\t",
        index=False,
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--outdir",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "11_canonical_pattern_export"
        ),
    )


    args = parser.parse_args()


    os.makedirs(
        args.outdir,
        exist_ok=True,
    )


    pwm_dir = os.path.join(
        args.outdir,
        "pattern_pwm",
    )


    os.makedirs(
        pwm_dir,
        exist_ok=True,
    )


    combined_meme = os.path.join(
        args.outdir,
        "canonical_positive_patterns.meme",
    )


    master_out = os.path.join(
        args.outdir,
        "canonical_positive_pattern_master.tsv",
    )


    summary_out = os.path.join(
        args.outdir,
        "canonical_positive_pattern_summary.tsv",
    )


    all_patterns = []


    print()

    print(
        "="
        *
        88
    )

    print(
        "FIG2 CANONICAL TF-MoDISco PATTERN EXPORT"
    )

    print(
        "="
        *
        88
    )


    # ========================================================
    # Read each formal TF-MoDISco run
    # ========================================================

    for route, h5_file in ROUTES.items():

        print()

        print(
            "-"
            *
            88
        )

        print(
            "Route:",
            route,
        )

        print(
            "H5:",
            h5_file,
        )


        if not os.path.exists(
            h5_file
        ):

            raise FileNotFoundError(
                h5_file
            )


        with h5py.File(
            h5_file,
            "r",
        ) as h5:

            positive_metacluster = (
                get_positive_metacluster(
                    h5
                )
            )


            print(
                "Positive metacluster:",
                positive_metacluster,
            )


            pattern_root = (
                "metacluster_idx_to_submetacluster_results/"
                f"{positive_metacluster}/"
                "seqlets_to_patterns_result/"
                "patterns"
            )


            if pattern_root not in h5:

                raise KeyError(
                    f"Missing pattern group: {pattern_root}"
                )


            patterns_group = h5[
                pattern_root
            ]


            if "all_pattern_names" not in patterns_group:

                raise KeyError(
                    "Missing all_pattern_names under "
                    f"{pattern_root}"
                )


            pattern_names = decode_array(
                patterns_group[
                    "all_pattern_names"
                ][()]
            )


            pattern_names = sorted(
                pattern_names,
                key=natural_pattern_key,
            )


            print(
                "Positive final patterns:",
                len(
                    pattern_names
                ),
            )


            for pattern_name in pattern_names:

                if pattern_name not in patterns_group:

                    raise KeyError(
                        f"Pattern {pattern_name} "
                        f"not found in {pattern_root}"
                    )


                pattern_group = patterns_group[
                    pattern_name
                ]


                raw_matrix = get_sequence_matrix(
                    pattern_group
                )


                raw_matrix = orient_matrix(
                    raw_matrix
                )


                pwm = matrix_to_pwm(
                    raw_matrix
                )


                consensus = consensus_from_pwm(
                    pwm
                )


                ic = information_content(
                    pwm
                )


                support = get_pattern_support(
                    pattern_group
                )


                motif_id = (
                    f"{route}"
                    f"__"
                    f"{pattern_name}"
                )


                pwm_file = os.path.join(
                    pwm_dir,
                    f"{motif_id}.tsv",
                )


                write_pwm_table(
                    pwm,
                    pwm_file,
                )


                all_patterns.append(
                    {
                        "motif_id":
                            motif_id,

                        "route":
                            route,

                        "metacluster":
                            positive_metacluster,

                        "pattern":
                            pattern_name,

                        "seqlet_support":
                            support,

                        "pattern_width":
                            int(
                                pwm.shape[
                                    0
                                ]
                            ),

                        "consensus_sequence":
                            consensus,

                        "total_information_content_bits":
                            float(
                                np.sum(
                                    ic
                                )
                            ),

                        "mean_position_information_content_bits":
                            float(
                                np.mean(
                                    ic
                                )
                            ),

                        "max_position_information_content_bits":
                            float(
                                np.max(
                                    ic
                                )
                            ),

                        "pwm_file":
                            pwm_file,

                        "_pwm":
                            pwm,
                    }
                )


                print(
                    f"  {motif_id}: "
                    f"support={support} "
                    f"width={pwm.shape[0]} "
                    f"total_IC={np.sum(ic):.3f} "
                    f"consensus={consensus}"
                )


    # ========================================================
    # QC pattern counts
    # ========================================================

    route_counts = {}


    for row in all_patterns:

        route = row[
            "route"
        ]


        route_counts[
            route
        ] = (
            route_counts.get(
                route,
                0,
            )
            +
            1
        )


    print()

    print(
        "Pattern counts by route:"
    )


    for route in ROUTES:

        observed = route_counts.get(
            route,
            0,
        )


        expected = EXPECTED_PATTERN_COUNTS[
            route
        ]


        print(
            f"  {route}: "
            f"{observed} "
            f"(expected {expected})"
        )


        if observed != expected:

            raise RuntimeError(
                f"{route}: "
                f"expected {expected} positive patterns, "
                f"found {observed}"
            )


    total_patterns = len(
        all_patterns
    )


    if total_patterns != 11:

        raise RuntimeError(
            "Expected 11 total positive patterns; "
            f"found {total_patterns}"
        )


    # ========================================================
    # Write combined MEME file
    # ========================================================

    print()

    print(
        "Writing combined MEME file:"
    )

    print(
        combined_meme
    )


    with open(
        combined_meme,
        "w",
    ) as out:

        out.write(
            "MEME version 4\n\n"
        )


        out.write(
            "ALPHABET= ACGT\n\n"
        )


        out.write(
            "strands: + -\n\n"
        )


        out.write(
            "Background letter frequencies\n"
        )


        out.write(
            "A 0.25 C 0.25 G 0.25 T 0.25\n\n"
        )


        for row in all_patterns:

            pwm = row[
                "_pwm"
            ]


            motif_id = row[
                "motif_id"
            ]


            support = row[
                "seqlet_support"
            ]


            if pd.isna(
                support
            ):

                nsites = 1

            else:

                nsites = int(
                    support
                )


            width = int(
                pwm.shape[
                    0
                ]
            )


            out.write(
                f"MOTIF {motif_id}\n"
            )


            out.write(
                "letter-probability matrix: "
                f"alength= 4 "
                f"w= {width} "
                f"nsites= {nsites} "
                "E= 0\n"
            )


            for position in pwm:

                out.write(
                    " ".join(
                        [
                            f"{float(x):.8f}"
                            for x in position
                        ]
                    )
                )

                out.write(
                    "\n"
                )


            out.write(
                "\n"
            )


    # ========================================================
    # Write master table
    # ========================================================

    master_rows = []


    for row in all_patterns:

        output_row = {
            key:
                value

            for key, value in row.items()

            if key != "_pwm"
        }


        master_rows.append(
            output_row
        )


    master = pd.DataFrame(
        master_rows
    )


    master.to_csv(
        master_out,
        sep="\t",
        index=False,
    )


    # ========================================================
    # Summary
    # ========================================================

    summary_rows = []


    for route in ROUTES:

        sub = master.loc[
            master[
                "route"
            ]
            ==
            route
        ].copy()


        summary_rows.append(
            {
                "route":
                    route,

                "n_positive_patterns":
                    len(
                        sub
                    ),

                "sum_seqlet_support":
                    float(
                        pd.to_numeric(
                            sub[
                                "seqlet_support"
                            ],
                            errors="coerce",
                        ).sum()
                    ),

                "median_seqlet_support":
                    float(
                        pd.to_numeric(
                            sub[
                                "seqlet_support"
                            ],
                            errors="coerce",
                        ).median()
                    ),

                "median_pattern_width":
                    float(
                        sub[
                            "pattern_width"
                        ].median()
                    ),

                "median_total_information_content_bits":
                    float(
                        sub[
                            "total_information_content_bits"
                        ].median()
                    ),
            }
        )


    summary = pd.DataFrame(
        summary_rows
    )


    summary.to_csv(
        summary_out,
        sep="\t",
        index=False,
    )


    # ========================================================
    # Final report
    # ========================================================

    print()

    print(
        "="
        *
        88
    )

    print(
        "CANONICAL PATTERN EXPORT COMPLETE"
    )

    print(
        "="
        *
        88
    )


    print(
        "Total positive patterns:",
        total_patterns,
    )


    print()

    print(
        summary.to_string(
            index=False
        )
    )


    print()

    print(
        "Combined MEME:"
    )

    print(
        combined_meme
    )


    print()

    print(
        "Pattern master:"
    )

    print(
        master_out
    )


    print()

    print(
        "Summary:"
    )

    print(
        summary_out
    )


    print()

    print(
        "PWM directory:"
    )

    print(
        pwm_dir
    )


    print(
        "="
        *
        88
    )


if __name__ == "__main__":

    main()
