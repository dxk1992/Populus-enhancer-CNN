#!/usr/bin/env python3

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


import os

# ============================================================
# TensorFlow / TF-MoDISco compatibility settings
# ============================================================

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

# TF-MoDISco 0.5.6.5 was written for TensorFlow 1.x.
# Keep exactly the compatibility strategy that previously worked.
tf.compat.v1.disable_eager_execution()
tf.compat.v1.disable_v2_behavior()

TF1_ATTRS = [
    "placeholder",
    "Session",
    "global_variables_initializer",
    "local_variables_initializer",
    "variables_initializer",
    "get_variable",
    "variable_scope",
    "reset_default_graph",
    "ConfigProto",
    "Graph",
    "set_random_seed",
    "random_normal_initializer",
    "random_uniform_initializer",
    "truncated_normal_initializer",
    "constant_initializer",
    "zeros_initializer",
    "ones_initializer",
]

for attr in TF1_ATTRS:

    if (
        not hasattr(tf, attr)
        and
        hasattr(tf.compat.v1, attr)
    ):

        setattr(
            tf,
            attr,
            getattr(
                tf.compat.v1,
                attr,
            ),
        )


if not hasattr(
    tf,
    "log",
):

    tf.log = tf.math.log


if not hasattr(
    tf,
    "to_float",
):

    tf.to_float = (
        lambda x, name=None:
        tf.cast(
            x,
            tf.float32,
            name=name,
        )
    )


if not hasattr(
    tf,
    "to_int32",
):

    tf.to_int32 = (
        lambda x, name=None:
        tf.cast(
            x,
            tf.int32,
            name=name,
        )
    )


# ============================================================
# Patch legacy tf.nn.conv1d(value=..., stride=...)
# ============================================================

_orig_tf_nn_conv1d = tf.nn.conv1d


def _conv1d_compat(
    value=None,
    filters=None,
    stride=None,
    strides=None,
    padding="VALID",
    use_cudnn_on_gpu=None,
    data_format="NWC",
    dilations=None,
    name=None,
    input=None,
    **kwargs
):

    if input is None:

        input = value


    if strides is None:

        strides = stride


    if strides is None:

        strides = 1


    call_kwargs = {
        "input":
            input,

        "filters":
            filters,

        "stride":
            strides,

        "padding":
            padding,

        "data_format":
            data_format,

        "name":
            name,
    }


    if dilations is not None:

        call_kwargs[
            "dilations"
        ] = dilations


    return _orig_tf_nn_conv1d(
        **call_kwargs
    )


tf.nn.conv1d = _conv1d_compat


# ============================================================
# Standard imports
# ============================================================

import argparse
import numpy as np
import pandas as pd
import h5py

import modisco

from modisco.tfmodisco_workflow import workflow
from modisco.tfmodisco_workflow import seqlets_to_patterns


# ============================================================
# Constants
# ============================================================

EXPECTED_N_FULL = EXPECTED_POSITIVE_REGIONS
EXPECTED_SEQUENCE_LENGTH = 500
EXPECTED_CHANNELS = 4
REPRESENTATIVE_SEED = 123


# ============================================================
# NPZ loader
# ============================================================

def load_npz(
    npz_file,
    cluster,
):

    print()
    print(
        "Reading canonical DeepSHAP NPZ:"
    )

    print(
        npz_file
    )


    data = np.load(
        npz_file,
        allow_pickle=True,
    )


    required_keys = [
        "window_ids",
        "region_ids",
        "label_groups",
        "consensus_percentiles",
        "ensemble_probs",
        "stored_seed123_probs",
        "representative_seed_probs",
        "representative_seed",
        "sequences",
        "onehot",
        "shap",
        "additivity_abs_errors",
        "additivity_relative_errors",
        "prediction_abs_differences",
    ]


    missing = [
        k
        for k in required_keys
        if k not in data.files
    ]


    if missing:

        raise ValueError(
            "Canonical DeepSHAP NPZ is missing required keys:\n"
            +
            "\n".join(
                missing
            )
        )


    window_ids = (
        data[
            "window_ids"
        ]
        .astype(
            str
        )
    )


    region_ids = (
        data[
            "region_ids"
        ]
        .astype(
            str
        )
    )


    label_groups = (
        data[
            "label_groups"
        ]
        .astype(
            str
        )
    )


    consensus_percentiles = (
        data[
            "consensus_percentiles"
        ]
        .astype(
            np.float32
        )
    )


    ensemble_probs = (
        data[
            "ensemble_probs"
        ]
        .astype(
            np.float32
        )
    )


    stored_seed123_probs = (
        data[
            "stored_seed123_probs"
        ]
        .astype(
            np.float32
        )
    )


    representative_seed_probs = (
        data[
            "representative_seed_probs"
        ]
        .astype(
            np.float32
        )
    )


    representative_seed = (
        data[
            "representative_seed"
        ]
        .astype(
            int
        )
    )


    sequences = (
        data[
            "sequences"
        ]
        .astype(
            str
        )
    )


    onehot = (
        data[
            "onehot"
        ]
        .astype(
            np.float32
        )
    )


    shap_values = (
        data[
            "shap"
        ]
        .astype(
            np.float32
        )
    )


    additivity_abs_errors = (
        data[
            "additivity_abs_errors"
        ]
        .astype(
            np.float32
        )
    )


    additivity_relative_errors = (
        data[
            "additivity_relative_errors"
        ]
        .astype(
            np.float32
        )
    )


    prediction_abs_differences = (
        data[
            "prediction_abs_differences"
        ]
        .astype(
            np.float32
        )
    )


    # ========================================================
    # Structural QC
    # ========================================================

    n = len(
        window_ids
    )


    one_dim_arrays = {
        "region_ids":
            region_ids,

        "label_groups":
            label_groups,

        "consensus_percentiles":
            consensus_percentiles,

        "ensemble_probs":
            ensemble_probs,

        "stored_seed123_probs":
            stored_seed123_probs,

        "representative_seed_probs":
            representative_seed_probs,

        "sequences":
            sequences,

        "additivity_abs_errors":
            additivity_abs_errors,

        "additivity_relative_errors":
            additivity_relative_errors,

        "prediction_abs_differences":
            prediction_abs_differences,
    }


    for name, arr in one_dim_arrays.items():

        if len(
            arr
        ) != n:

            raise ValueError(
                f"Length mismatch: "
                f"window_ids={n}, "
                f"{name}={len(arr)}"
            )


    if len(
        np.unique(
            window_ids
        )
    ) != n:

        raise ValueError(
            "Duplicated window_ids detected."
        )


    if len(
        np.unique(
            region_ids
        )
    ) != n:

        raise ValueError(
            "Duplicated region_ids detected."
        )


    if representative_seed.shape != (
        1,
    ):

        raise ValueError(
            "Unexpected representative_seed shape: "
            f"{representative_seed.shape}"
        )


    if int(
        representative_seed[
            0
        ]
    ) != REPRESENTATIVE_SEED:

        raise ValueError(
            "Expected representative seed 123; "
            f"found {representative_seed}"
        )


    print()
    print(
        "Original onehot shape:",
        onehot.shape,
    )

    print(
        "Original SHAP shape:",
        shap_values.shape,
    )


    if onehot.ndim != 3:

        raise ValueError(
            "Unexpected onehot dimension: "
            f"{onehot.shape}"
        )


    if shap_values.ndim != 3:

        raise ValueError(
            "Unexpected SHAP dimension: "
            f"{shap_values.shape}"
        )


    if onehot.shape != shap_values.shape:

        raise ValueError(
            "onehot and SHAP shapes differ:\n"
            f"onehot={onehot.shape}\n"
            f"shap={shap_values.shape}"
        )


    if onehot.shape[
        0
    ] != n:

        raise ValueError(
            "N mismatch between metadata and arrays."
        )


    # Stored from PyTorch as N x 4 x 500.
    if onehot.shape[
        1
    ] == EXPECTED_CHANNELS:

        onehot = np.transpose(
            onehot,
            (
                0,
                2,
                1,
            ),
        )


    if shap_values.shape[
        1
    ] == EXPECTED_CHANNELS:

        shap_values = np.transpose(
            shap_values,
            (
                0,
                2,
                1,
            ),
        )


    print()
    print(
        "TF-MoDISco onehot shape:",
        onehot.shape,
    )

    print(
        "TF-MoDISco SHAP shape:",
        shap_values.shape,
    )


    expected_shape = (
        n,
        EXPECTED_SEQUENCE_LENGTH,
        EXPECTED_CHANNELS,
    )


    if onehot.shape != expected_shape:

        raise ValueError(
            "Unexpected final onehot shape: "
            f"{onehot.shape}; "
            f"expected {expected_shape}"
        )


    if shap_values.shape != expected_shape:

        raise ValueError(
            "Unexpected final SHAP shape: "
            f"{shap_values.shape}; "
            f"expected {expected_shape}"
        )


    if not np.isfinite(
        onehot
    ).all():

        raise ValueError(
            "Non-finite values in onehot."
        )


    if not np.isfinite(
        shap_values
    ).all():

        raise ValueError(
            "Non-finite values in SHAP."
        )


    for name, arr in [
        (
            "consensus_percentiles",
            consensus_percentiles,
        ),
        (
            "ensemble_probs",
            ensemble_probs,
        ),
        (
            "stored_seed123_probs",
            stored_seed123_probs,
        ),
        (
            "representative_seed_probs",
            representative_seed_probs,
        ),
        (
            "additivity_abs_errors",
            additivity_abs_errors,
        ),
        (
            "additivity_relative_errors",
            additivity_relative_errors,
        ),
        (
            "prediction_abs_differences",
            prediction_abs_differences,
        ),
    ]:

        if not np.isfinite(
            arr
        ).all():

            raise ValueError(
                f"Non-finite values in {name}."
            )


    seq_lengths = np.asarray(
        [
            len(
                x
            )
            for x in sequences
        ],
        dtype=int,
    )


    if not (
        seq_lengths
        ==
        EXPECTED_SEQUENCE_LENGTH
    ).all():

        raise ValueError(
            "At least one sequence is not exactly 500 bp."
        )


    # ========================================================
    # Optional cluster filtering
    # ========================================================

    cluster_upper = cluster.upper()


    if cluster_upper != "ALL":

        keep = (
            label_groups
            ==
            cluster
        )


        print()
        print(
            f"Filtering label group {cluster}: "
            f"{int(keep.sum())} windows retained"
        )


        if keep.sum() == 0:

            raise ValueError(
                f"No windows found for label group {cluster}"
            )


        onehot = onehot[
            keep
        ]

        shap_values = shap_values[
            keep
        ]

        window_ids = window_ids[
            keep
        ]

        region_ids = region_ids[
            keep
        ]

        label_groups = label_groups[
            keep
        ]

        consensus_percentiles = consensus_percentiles[
            keep
        ]

        ensemble_probs = ensemble_probs[
            keep
        ]

        stored_seed123_probs = stored_seed123_probs[
            keep
        ]

        representative_seed_probs = representative_seed_probs[
            keep
        ]

        sequences = sequences[
            keep
        ]

        additivity_abs_errors = additivity_abs_errors[
            keep
        ]

        additivity_relative_errors = additivity_relative_errors[
            keep
        ]

        prediction_abs_differences = prediction_abs_differences[
            keep
        ]


    else:

        print()
        print(
            "Using all canonical enhancer-like windows."
        )


    return {
        "onehot":
            onehot.astype(
                np.float32
            ),

        "shap_values":
            shap_values.astype(
                np.float32
            ),

        "window_ids":
            window_ids,

        "region_ids":
            region_ids,

        "label_groups":
            label_groups,

        "consensus_percentiles":
            consensus_percentiles,

        "ensemble_probs":
            ensemble_probs,

        "stored_seed123_probs":
            stored_seed123_probs,

        "representative_seed_probs":
            representative_seed_probs,

        "sequences":
            sequences,

        "additivity_abs_errors":
            additivity_abs_errors,

        "additivity_relative_errors":
            additivity_relative_errors,

        "prediction_abs_differences":
            prediction_abs_differences,
    }


# ============================================================
# Metadata writer
# ============================================================

def save_metadata(
    run_data,
    out_file,
):

    meta = pd.DataFrame(
        {
            "window_id":
                run_data[
                    "window_ids"
                ],

            "region_id":
                run_data[
                    "region_ids"
                ],

            "label_group":
                run_data[
                    "label_groups"
                ],

            "cnn_consensus_percentile":
                run_data[
                    "consensus_percentiles"
                ],

            "cnn_ensemble_prob":
                run_data[
                    "ensemble_probs"
                ],

            "stored_seed123_prob":
                run_data[
                    "stored_seed123_probs"
                ],

            "representative_seed123_prob":
                run_data[
                    "representative_seed_probs"
                ],

            "DeepSHAP_additivity_abs_error":
                run_data[
                    "additivity_abs_errors"
                ],

            "DeepSHAP_additivity_relative_error":
                run_data[
                    "additivity_relative_errors"
                ],

            "seed123_prediction_abs_difference":
                run_data[
                    "prediction_abs_differences"
                ],

            "sequence":
                run_data[
                    "sequences"
                ],
        }
    )


    meta.to_csv(
        out_file,
        sep="\t",
        index=False,
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--npz",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "08_canonical_seed123_DeepSHAP/"
            "formal_SHAP/"
            "channel_level_SHAP_seed123_canonical_windows.npz"
        ),
        help=(
            "Canonical-window DeepSHAP NPZ."
        ),
    )


    parser.add_argument(
        "--cluster",
        default="ALL",
        choices=["ALL"],
        help=(
            "ALL canonical enhancer-like windows."
        ),
    )


    parser.add_argument(
        "--outdir",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "09_canonical_TFMoDISco"
        ),
    )


    # Formal parameters.
    # Keep identical to the previous formal top1 TF-MoDISco
    # analysis so pattern repertoires are directly comparable.

    parser.add_argument(
        "--sliding_window_size",
        type=int,
        default=15,
    )


    parser.add_argument(
        "--flank_size",
        type=int,
        default=5,
    )


    parser.add_argument(
        "--target_seqlet_fdr",
        type=float,
        default=0.05,
    )


    parser.add_argument(
        "--trim_to_window_size",
        type=int,
        default=15,
    )


    parser.add_argument(
        "--initial_flank_to_add",
        type=int,
        default=5,
    )


    parser.add_argument(
        "--final_flank_to_add",
        type=int,
        default=5,
    )


    parser.add_argument(
        "--final_min_cluster_size",
        type=int,
        default=60,
    )


    parser.add_argument(
        "--kmer_len",
        type=int,
        default=8,
    )


    parser.add_argument(
        "--num_gaps",
        type=int,
        default=3,
    )


    parser.add_argument(
        "--num_mismatches",
        type=int,
        default=2,
    )


    parser.add_argument(
        "--n_cores",
        type=int,
        default=8,
    )


    args = parser.parse_args()


    cluster_tag = (
        args.cluster
        .upper()
    )


    run_outdir = os.path.join(
        args.outdir,
        cluster_tag,
    )


    os.makedirs(
        run_outdir,
        exist_ok=True,
    )


    # ========================================================
    # Header
    # ========================================================

    print()
    print("=" * 88)
    print("FIG2 CANONICAL-FULL TF-MoDISco")
    print("=" * 88)

    print(
        "Analysis:",
        "formal canonical-primary TF-MoDISco",
    )

    print(
        "Input NPZ:",
        args.npz,
    )

    print(
        "Cluster:",
        cluster_tag,
    )

    print(
        "Output directory:",
        run_outdir,
    )


    # ========================================================
    # Read input
    # ========================================================

    run_data = load_npz(
        args.npz,
        args.cluster,
    )


    onehot = run_data[
        "onehot"
    ]


    shap_values = run_data[
        "shap_values"
    ]


    n_sequences = onehot.shape[
        0
    ]


    print()
    print(
        "Final n sequences:",
        n_sequences,
    )

    print(
        "Sequence length:",
        onehot.shape[
            1
        ],
    )

    print(
        "Channels:",
        onehot.shape[
            2
        ],
    )


    if (
        cluster_tag == "ALL"
        and
        n_sequences != EXPECTED_N_FULL
    ):

        raise ValueError(
            "Canonical-full analysis must contain exactly "
            f"{EXPECTED_N_FULL} sequences; "
            f"found {n_sequences}."
        )


    # ========================================================
    # SHAP -> TF-MoDISco
    #
    # actual contribution:
    #
    #     full SHAP × observed one-hot base
    #
    # hypothetical contribution:
    #
    #     full four-channel SHAP
    #
    # This is intentionally identical to the previous formal
    # TF-MoDISco route.
    # ========================================================

    contrib_scores = (
        shap_values
        *
        onehot
    )


    hypothetical_contribs = (
        shap_values
    )


    if not np.isfinite(
        contrib_scores
    ).all():

        raise ValueError(
            "Non-finite actual contribution scores."
        )


    if not np.isfinite(
        hypothetical_contribs
    ).all():

        raise ValueError(
            "Non-finite hypothetical contribution scores."
        )


    print()
    print(
        "Actual contribution method:",
        "SHAP x observed one-hot",
    )

    print(
        "Hypothetical contribution method:",
        "full four-channel SHAP",
    )


    print()
    print(
        "SHAP min/max:",
        float(
            np.min(
                shap_values
            )
        ),
        float(
            np.max(
                shap_values
            )
        ),
    )


    print(
        "Actual contrib min/max:",
        float(
            np.min(
                contrib_scores
            )
        ),
        float(
            np.max(
                contrib_scores
            )
        ),
    )


    # ========================================================
    # Metadata
    # ========================================================

    meta_out = os.path.join(
        run_outdir,
        f"{cluster_tag}_TFMoDISco_input_metadata.tsv",
    )


    save_metadata(
        run_data,
        meta_out,
    )


    print()
    print(
        "Metadata written:"
    )

    print(
        meta_out
    )


    # ========================================================
    # Parameter report
    # ========================================================

    print()
    print(
        "Formal TF-MoDISco parameters:"
    )

    print(
        "  sliding_window_size =",
        args.sliding_window_size,
    )

    print(
        "  flank_size =",
        args.flank_size,
    )

    print(
        "  target_seqlet_fdr =",
        args.target_seqlet_fdr,
    )

    print(
        "  trim_to_window_size =",
        args.trim_to_window_size,
    )

    print(
        "  initial_flank_to_add =",
        args.initial_flank_to_add,
    )

    print(
        "  final_flank_to_add =",
        args.final_flank_to_add,
    )

    print(
        "  final_min_cluster_size =",
        args.final_min_cluster_size,
    )

    print(
        "  kmer_len =",
        args.kmer_len,
    )

    print(
        "  num_gaps =",
        args.num_gaps,
    )

    print(
        "  num_mismatches =",
        args.num_mismatches,
    )

    print(
        "  n_cores =",
        args.n_cores,
    )


    # ========================================================
    # Run TF-MoDISco
    # ========================================================

    print()
    print(
        "Running TF-MoDISco..."
    )


    tfmodisco_results = workflow.TfModiscoWorkflow(

        sliding_window_size=
            args.sliding_window_size,

        flank_size=
            args.flank_size,

        target_seqlet_fdr=
            args.target_seqlet_fdr,

        seqlets_to_patterns_factory=
            seqlets_to_patterns
            .TfModiscoSeqletsToPatternsFactory(

                trim_to_window_size=
                    args.trim_to_window_size,

                initial_flank_to_add=
                    args.initial_flank_to_add,

                final_flank_to_add=
                    args.final_flank_to_add,

                final_min_cluster_size=
                    args.final_min_cluster_size,

                kmer_len=
                    args.kmer_len,

                num_gaps=
                    args.num_gaps,

                num_mismatches=
                    args.num_mismatches,

                n_cores=
                    args.n_cores,
            ),
    )(

        task_names=[
            "enhancer_like"
        ],

        contrib_scores={
            "enhancer_like":
                contrib_scores
        },

        hypothetical_contribs={
            "enhancer_like":
                hypothetical_contribs
        },

        one_hot=
            onehot,
    )


    # ========================================================
    # Save H5
    # ========================================================

    h5_out = os.path.join(
        run_outdir,
        f"{cluster_tag}_TFMoDISco_results.h5",
    )


    with h5py.File(
        h5_out,
        "w",
    ) as h5:

        tfmodisco_results.save_hdf5(
            h5
        )


    # ========================================================
    # Summary
    # ========================================================

    summary = pd.DataFrame(
        [
            {
                "analysis":
                    "formal_canonical_full",

                "interpretation_unit":
                    "CNN_independent_canonical_500bp_window",

                "cluster":
                    cluster_tag,

                "n_sequences":
                    n_sequences,

                "sequence_length":
                    onehot.shape[
                        1
                    ],

                "channels":
                    onehot.shape[
                        2
                    ],

                "representative_model_seed":
                    REPRESENTATIVE_SEED,

                "median_consensus_percentile":
                    float(
                        np.median(
                            run_data[
                                "consensus_percentiles"
                            ]
                        )
                    ),

                "median_ensemble_prob":
                    float(
                        np.median(
                            run_data[
                                "ensemble_probs"
                            ]
                        )
                    ),

                "median_representative_seed123_prob":
                    float(
                        np.median(
                            run_data[
                                "representative_seed_probs"
                            ]
                        )
                    ),

                "actual_contribution_definition":
                    "shap_times_observed_onehot",

                "hypothetical_contribution_definition":
                    "full_4channel_shap",

                "sliding_window_size":
                    args.sliding_window_size,

                "flank_size":
                    args.flank_size,

                "target_seqlet_fdr":
                    args.target_seqlet_fdr,

                "trim_to_window_size":
                    args.trim_to_window_size,

                "initial_flank_to_add":
                    args.initial_flank_to_add,

                "final_flank_to_add":
                    args.final_flank_to_add,

                "final_min_cluster_size":
                    args.final_min_cluster_size,

                "kmer_len":
                    args.kmer_len,

                "num_gaps":
                    args.num_gaps,

                "num_mismatches":
                    args.num_mismatches,

                "n_cores":
                    args.n_cores,

                "median_DeepSHAP_additivity_abs_error":
                    float(
                        np.median(
                            run_data[
                                "additivity_abs_errors"
                            ]
                        )
                    ),

                "max_DeepSHAP_additivity_abs_error":
                    float(
                        np.max(
                            run_data[
                                "additivity_abs_errors"
                            ]
                        )
                    ),

                "median_seed123_prediction_abs_difference":
                    float(
                        np.median(
                            run_data[
                                "prediction_abs_differences"
                            ]
                        )
                    ),

                "max_seed123_prediction_abs_difference":
                    float(
                        np.max(
                            run_data[
                                "prediction_abs_differences"
                            ]
                        )
                    ),
            }
        ]
    )


    summary_out = os.path.join(
        run_outdir,
        f"{cluster_tag}_TFMoDISco_run_summary.tsv",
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
    print("=" * 88)
    print("FIG2 CANONICAL-FULL TF-MoDISco COMPLETE")
    print("=" * 88)

    print(
        "Sequences:",
        n_sequences,
    )

    print(
        "Median consensus percentile:",
        float(
            np.median(
                run_data[
                    "consensus_percentiles"
                ]
            )
        ),
    )

    print(
        "Median ensemble probability:",
        float(
            np.median(
                run_data[
                    "ensemble_probs"
                ]
            )
        ),
    )

    print(
        "Median representative seed123 probability:",
        float(
            np.median(
                run_data[
                    "representative_seed_probs"
                ]
            )
        ),
    )

    print()

    print(
        "TF-MoDISco H5:"
    )

    print(
        h5_out
    )

    print()

    print(
        "Input metadata:"
    )

    print(
        meta_out
    )

    print()

    print(
        "Run summary:"
    )

    print(
        summary_out
    )

    print("=" * 88)


if __name__ == "__main__":

    main()
