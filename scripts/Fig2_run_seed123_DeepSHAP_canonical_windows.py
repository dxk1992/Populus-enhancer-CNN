#!/usr/bin/env python3

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


import os
import re
import random
import argparse

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

import shap


# ============================================================
# Constants
# ============================================================

BASE_TO_IDX = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
}

REPRESENTATIVE_MODEL_SEED = 123
SEQUENCE_LENGTH = 500

# Formal model:
#
# 500 bp
# -> MaxPool1d(4): 125
# -> MaxPool1d(4): 31
# -> AdaptiveMaxPool1d(1)
#
# For fixed 500-bp explanation input:
#
# AdaptiveMaxPool1d(1)
# ==
# MaxPool1d(kernel_size=31)
#
# This is the already validated SHAP-compatible
# explanation-model substitution.
FINAL_POOL_KERNEL = 31

BASE_WRITE_CHUNK_WINDOWS = 50


# ============================================================
# CNN architecture
#
# IMPORTANT:
# This matches the formal CNN training architecture.
# Only AdaptiveMaxPool1d(1) is replaced by MaxPool1d(31)
# for fixed 500-bp SHAP explanation.
# ============================================================

class BinaryCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv1d(
                4,
                128,
                kernel_size=15,
                padding=7,
            ),

            nn.BatchNorm1d(
                128
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                4
            ),

            nn.Conv1d(
                128,
                128,
                kernel_size=9,
                padding=4,
            ),

            nn.BatchNorm1d(
                128
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                4
            ),

            nn.Conv1d(
                128,
                256,
                kernel_size=7,
                padding=3,
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                kernel_size=FINAL_POOL_KERNEL
            ),
        )

        self.fc = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                128,
                1
            ),
        )


    def forward(
        self,
        x,
    ):

        x = self.conv(
            x
        )

        x = self.fc(
            x
        )

        return x.squeeze(
            -1
        )


class ShapOutputWrapper(nn.Module):

    def __init__(
        self,
        model,
    ):

        super().__init__()

        self.model = model


    def forward(
        self,
        x,
    ):

        y = self.model(
            x
        )

        if y.dim() == 1:

            y = y.unsqueeze(
                1
            )

        return y


# ============================================================
# FASTA utilities
# ============================================================

def read_fasta_by_chr(
    fasta,
):

    seqs = {}

    name = None
    chunks = []

    with open(
        fasta
    ) as f:

        for line in f:

            line = line.rstrip()

            if not line:

                continue

            if line.startswith(
                ">"
            ):

                if name is not None:

                    seqs[
                        name
                    ] = "".join(
                        chunks
                    ).upper()

                name = (
                    line[
                        1:
                    ]
                    .split()[0]
                )

                chunks = []

            else:

                chunks.append(
                    line.strip()
                )

        if name is not None:

            seqs[
                name
            ] = "".join(
                chunks
            ).upper()

    return seqs


# ============================================================
# Sequence encoding
#
# Formal training convention:
#
# A = channel 0
# C = channel 1
# G = channel 2
# T = channel 3
# ============================================================

def clean_seq(
    seq,
):

    seq = seq.upper()

    seq = re.sub(
        "[^ACGT]",
        "N",
        seq,
    )

    return seq


def one_hot_encode(
    seq,
):

    seq = clean_seq(
        seq
    )

    arr = np.zeros(
        (
            4,
            len(seq),
        ),
        dtype=np.float32,
    )

    for i, base in enumerate(
        seq
    ):

        if base in BASE_TO_IDX:

            arr[
                BASE_TO_IDX[
                    base
                ],
                i,
            ] = 1.0

    return arr


# ============================================================
# Sequence-specific dinucleotide-shuffled background
#
# Kept identical to the already validated formal SHAP route.
# ============================================================

def dinuc_shuffle(
    seq,
):

    seq = clean_seq(
        seq
    )

    if len(
        seq
    ) <= 2:

        return seq

    edges = {}

    for a, b in zip(
        seq[:-1],
        seq[1:],
    ):

        if a not in edges:

            edges[
                a
            ] = []

        edges[
            a
        ].append(
            b
        )

    for k in edges:

        random.shuffle(
            edges[
                k
            ]
        )

    start = seq[
        0
    ]

    out = [
        start
    ]

    current = start

    for _ in range(
        len(seq) - 1
    ):

        if (
            current in edges
            and
            len(
                edges[
                    current
                ]
            ) > 0
        ):

            nxt = (
                edges[
                    current
                ]
                .pop()
            )

        else:

            nxt = random.choice(
                [
                    "A",
                    "C",
                    "G",
                    "T",
                ]
            )

        out.append(
            nxt
        )

        current = nxt

    return "".join(
        out
    )


def make_background(
    seq,
    n_background,
):

    backgrounds = []

    for _ in range(
        n_background
    ):

        shuffled_seq = dinuc_shuffle(
            seq
        )

        backgrounds.append(
            one_hot_encode(
                shuffled_seq
            )
        )

    return np.stack(
        backgrounds,
        axis=0,
    )


# ============================================================
# Model loading
# ============================================================

def get_model_file(
    model_root,
    fold,
    model_seed,
):

    model_file = os.path.join(
        model_root,
        str(fold),
        f"seed_{model_seed}",
        "best_model.pt",
    )

    if not os.path.exists(
        model_file
    ):

        raise FileNotFoundError(
            model_file
        )

    return model_file


def load_model(
    model_file,
    device,
):

    model = BinaryCNN()

    state = torch.load(
        model_file,
        map_location=device,
    )

    if (
        isinstance(
            state,
            dict,
        )
        and
        "model_state_dict"
        in state
    ):

        state = state[
            "model_state_dict"
        ]

    elif (
        isinstance(
            state,
            dict,
        )
        and
        "state_dict"
        in state
    ):

        state = state[
            "state_dict"
        ]

    new_state = {}

    for k, v in state.items():

        kk = k

        if kk.startswith(
            "module."
        ):

            kk = kk.replace(
                "module.",
                "",
                1,
            )

        if kk.startswith(
            "model."
        ):

            kk = kk.replace(
                "model.",
                "",
                1,
            )

        new_state[
            kk
        ] = v

    model.load_state_dict(
        new_state,
        strict=True,
    )

    model.to(
        device
    )

    model.eval()

    return model


# ============================================================
# Sequence extraction
# ============================================================

def extract_seq(
    genome,
    chrom,
    start0,
    end0,
    target_len=SEQUENCE_LENGTH,
):

    if chrom not in genome:

        raise KeyError(
            f"Chromosome {chrom} not found in FASTA."
        )

    seq = genome[
        chrom
    ][
        int(start0):
        int(end0)
    ].upper()

    if len(
        seq
    ) != target_len:

        raise ValueError(
            f"{chrom}:{start0}-{end0}: "
            f"expected {target_len} bp, "
            f"got {len(seq)} bp."
        )

    return clean_seq(
        seq
    )


# ============================================================
# SHAP utilities
# ============================================================

def normalize_shap_array(
    shap_values,
):

    if isinstance(
        shap_values,
        list,
    ):

        shap_arr = shap_values[
            0
        ]

    else:

        shap_arr = shap_values

    shap_arr = np.asarray(
        shap_arr
    )

    if shap_arr.ndim == 4:

        shap_arr = shap_arr[
            0,
            :,
            :,
            0,
        ]

    elif shap_arr.ndim == 3:

        shap_arr = shap_arr[
            0
        ]

    else:

        raise ValueError(
            "Unexpected SHAP shape: "
            f"{shap_arr.shape}"
        )

    if shap_arr.shape != (
        4,
        SEQUENCE_LENGTH,
    ):

        raise ValueError(
            "Unexpected normalized SHAP shape: "
            f"{shap_arr.shape}; "
            f"expected (4, {SEQUENCE_LENGTH})"
        )

    return shap_arr.astype(
        np.float32
    )


def normalize_expected_value(
    expected_value,
):

    arr = np.asarray(
        expected_value,
        dtype=float,
    ).reshape(
        -1
    )

    if len(
        arr
    ) < 1:

        raise ValueError(
            "DeepExplainer returned empty expected_value."
        )

    return float(
        arr[
            0
        ]
    )


def actual_base_contrib(
    shap_arr,
    onehot_arr,
):

    return (
        shap_arr
        *
        onehot_arr
    ).sum(
        axis=0
    )


# ============================================================
# Legacy positive seqlets
#
# QC / continuity only.
#
# Formal pattern discovery uses TF-MoDISco directly from
# channel-level SHAP arrays.
# ============================================================

def select_seqlets(
    contrib,
    seqlet_len=31,
    n_seqlets=2,
    min_positive_sum=0.0,
):

    contrib = np.asarray(
        contrib,
        dtype=float,
    )

    candidates = []

    for start in range(
        0,
        len(contrib)
        -
        seqlet_len
        +
        1,
    ):

        end = (
            start
            +
            seqlet_len
        )

        score = float(
            contrib[
                start:end
            ].sum()
        )

        center = (
            start
            +
            seqlet_len
            //
            2
        )

        candidates.append(
            (
                score,
                start,
                end,
                center,
            )
        )

    candidates = sorted(
        candidates,
        key=lambda x: x[0],
        reverse=True,
    )

    selected = []

    for (
        score,
        start,
        end,
        center,
    ) in candidates:

        if score <= min_positive_sum:

            continue

        overlap = False

        for (
            _,
            selected_start,
            selected_end,
            _,
        ) in selected:

            if not (
                end <= selected_start
                or
                start >= selected_end
            ):

                overlap = True
                break

        if overlap:

            continue

        selected.append(
            (
                score,
                start,
                end,
                center,
            )
        )

        if len(
            selected
        ) >= n_seqlets:

            break

    return selected


def write_fasta(
    records,
    outfile,
):

    with open(
        outfile,
        "w",
    ) as out:

        for name, seq in records:

            out.write(
                f">{name}\n"
            )

            out.write(
                f"{seq}\n"
            )


# ============================================================
# Base-level chunked writer
# ============================================================

def flush_base_buffer(
    buffer,
    outfile,
    header_written,
):

    if len(
        buffer
    ) == 0:

        return [], header_written

    current = pd.DataFrame(
        buffer
    )

    current.to_csv(
        outfile,
        sep="\t",
        index=False,
        mode=(
            "a"
            if header_written
            else
            "w"
        ),
        header=(
            not header_written
        ),
    )

    return [], True


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--canonical_windows",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "07_canonical_windows/"
            "Fig2_canonical_windows_10seed_scored.tsv"
        ),
    )


    parser.add_argument(
        "--genome_fasta",
        default=(
            "input/ref/Potra02.fa"
        ),
    )


    parser.add_argument(
        "--model_root",
        default=(
            "results/"
            "dl_binary_enhancer_like_vs_inactive_leave_one_chr_out"
        ),
    )


    parser.add_argument(
        "--model_seed",
        type=int,
        default=REPRESENTATIVE_MODEL_SEED,
    )


    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help=(
            "Random seed controlling dinucleotide-shuffled "
            "DeepSHAP backgrounds. "
            "Independent of CNN training seed."
        ),
    )


    parser.add_argument(
        "--n_background",
        type=int,
        default=100,
    )


    parser.add_argument(
        "--n_seqlets_per_window",
        type=int,
        default=2,
    )


    parser.add_argument(
        "--seqlet_len",
        type=int,
        default=31,
    )


    parser.add_argument(
        "--max_windows",
        type=int,
        default=0,
        help=(
            "Testing only. "
            "0 means use all canonical windows."
        ),
    )


    parser.add_argument(
        "--device",
        default="cpu",
        choices=[
            "cpu",
            "cuda",
        ],
    )


    parser.add_argument(
        "--outdir",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "08_canonical_seed123_DeepSHAP/"
            "formal_SHAP"
        ),
    )


    args = parser.parse_args()


    # ========================================================
    # Reproducibility
    # ========================================================

    random.seed(
        args.random_seed
    )

    np.random.seed(
        args.random_seed
    )

    torch.manual_seed(
        args.random_seed
    )


    # ========================================================
    # Formal representative model
    # ========================================================

    if args.model_seed != REPRESENTATIVE_MODEL_SEED:

        raise ValueError(
            "Formal Fig2 representative CNN is seed 123. "
            f"Received --model_seed {args.model_seed}."
        )


    os.makedirs(
        args.outdir,
        exist_ok=True,
    )


    if (
        args.device == "cuda"
        and
        not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA requested but not available."
        )


    device = torch.device(
        args.device
    )


    # ========================================================
    # Output paths
    # ========================================================

    selected_out = os.path.join(
        args.outdir,
        "selected_canonical_windows_for_SHAP.tsv",
    )

    base_out = os.path.join(
        args.outdir,
        "base_level_SHAP_seed123_canonical_windows.tsv",
    )

    seqlet_out = os.path.join(
        args.outdir,
        "SHAP_positive_seqlets_seed123_canonical_windows.tsv",
    )

    seqlet_fa = os.path.join(
        args.outdir,
        "SHAP_positive_seqlets_seed123_canonical_windows.fa",
    )

    npz_out = os.path.join(
        args.outdir,
        "channel_level_SHAP_seed123_canonical_windows.npz",
    )

    prediction_audit_out = os.path.join(
        args.outdir,
        "seed123_prediction_audit_canonical_windows.tsv",
    )

    additivity_out = os.path.join(
        args.outdir,
        "DeepSHAP_additivity_audit.tsv",
    )

    summary_out = os.path.join(
        args.outdir,
        "SHAP_run_summary.tsv",
    )


    if os.path.exists(
        base_out
    ):

        os.remove(
            base_out
        )


    # ========================================================
    # Console header
    # ========================================================

    print()
    print("=" * 88)
    print("FIG2 FORMAL CANONICAL-WINDOW SEED123 DEEPSHAP")
    print("=" * 88)

    print(
        "Interpretation unit:",
        "CNN-independent canonical 500-bp window",
    )

    print(
        "Representative CNN seed:",
        args.model_seed,
    )

    print(
        "DeepSHAP background random seed:",
        args.random_seed,
    )

    print(
        "N backgrounds / sequence:",
        args.n_background,
    )

    print(
        "Device:",
        device,
    )

    print(
        "Final global pooling:",
        f"MaxPool1d({FINAL_POOL_KERNEL})",
        "(fixed-500-bp equivalent of AdaptiveMaxPool1d(1))",
    )

    print()
    print(
        "Canonical-window input:"
    )

    print(
        args.canonical_windows
    )


    # ========================================================
    # Read canonical input
    # ========================================================

    selected = pd.read_csv(
        args.canonical_windows,
        sep="\t",
    )


    required = [
        "region_id",
        "seq_id",
        "chr",
        "canonical_start",
        "canonical_end",
        "window_start",
        "window_end",
        "window_size",
        "label_group",
        "fold",
        "cnn_consensus_percentile",
        "cnn_ensemble_prob",
        "cnn_seed_percentile_sd",
        "prob_seed_123",
    ]


    missing = [
        c
        for c in required
        if c not in selected.columns
    ]


    if missing:

        raise ValueError(
            "Missing columns in canonical input:\n"
            +
            "\n".join(
                missing
            )
        )


    # ========================================================
    # Canonical-input integrity
    # ========================================================

    if selected[
        "seq_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicated seq_id in canonical SHAP input."
        )


    if selected[
        "region_id"
    ].duplicated().any():

        raise ValueError(
            "More than one canonical window per region."
        )


    numeric_cols = [
        "canonical_start",
        "canonical_end",
        "window_start",
        "window_end",
        "window_size",
        "cnn_consensus_percentile",
        "cnn_ensemble_prob",
        "cnn_seed_percentile_sd",
        "prob_seed_123",
    ]


    for col in numeric_cols:

        selected[
            col
        ] = pd.to_numeric(
            selected[
                col
            ],
            errors="coerce",
        )


    if selected[
        numeric_cols
    ].isna().any().any():

        raise ValueError(
            "NA values detected in required canonical numeric fields."
        )


    # The interpretation window must be exactly the previously
    # defined canonical interval.
    if not (
        selected[
            "window_start"
        ]
        ==
        selected[
            "canonical_start"
        ]
    ).all():

        raise ValueError(
            "window_start != canonical_start for some rows."
        )


    if not (
        selected[
            "window_end"
        ]
        ==
        selected[
            "canonical_end"
        ]
    ).all():

        raise ValueError(
            "window_end != canonical_end for some rows."
        )


    selected[
        "window_length"
    ] = (
        selected[
            "window_end"
        ]
        -
        selected[
            "window_start"
        ]
    )


    if not (
        selected[
            "window_length"
        ]
        ==
        SEQUENCE_LENGTH
    ).all():

        raise ValueError(
            "Canonical SHAP input contains non-500-bp windows."
        )


    if not (
        selected[
            "window_size"
        ]
        ==
        SEQUENCE_LENGTH
    ).all():

        raise ValueError(
            "window_size is not 500 for every canonical window."
        )


    if (
        args.max_windows == 0
        and
        len(
            selected
        ) != EXPECTED_POSITIVE_REGIONS
    ):

        raise ValueError(
            f"Expected the full set of canonical windows; "
            f"found {len(selected)}."
        )


    if (
        args.max_windows == 0
        and
        selected[
            "region_id"
        ].nunique() != EXPECTED_POSITIVE_REGIONS
    ):

        raise ValueError(
            "Expected the full set of unique canonical regions."
        )


    # Internal alias retained so downstream output structure
    # remains compatible with the previous formal SHAP route.
    selected[
        "window_id"
    ] = selected[
        "seq_id"
    ].astype(
        str
    )


    selected[
        "representative_seed"
    ] = REPRESENTATIVE_MODEL_SEED


    # Deterministic processing only.
    selected = selected.sort_values(
        [
            "fold",
            "region_id",
            "window_id",
        ]
    ).reset_index(
        drop=True
    )


    if (
        args.max_windows
        and
        args.max_windows > 0
    ):

        selected = selected.head(
            args.max_windows
        ).copy()


    selected.to_csv(
        selected_out,
        sep="\t",
        index=False,
    )


    print()
    print(
        "Number of canonical windows for SHAP:",
        selected.shape[
            0
        ],
    )

    print(
        "Number of regions:",
        selected[
            "region_id"
        ].nunique(),
    )

    print(
        "Median 10-seed consensus percentile:",
        f"{selected['cnn_consensus_percentile'].median():.6f}",
    )

    print(
        "Median 10-seed ensemble probability:",
        f"{selected['cnn_ensemble_prob'].median():.6f}",
    )

    print(
        "Median stored seed123 probability:",
        f"{selected['prob_seed_123'].median():.6f}",
    )


    # ========================================================
    # Read genome
    # ========================================================

    print()
    print(
        "Reading genome FASTA:"
    )

    print(
        args.genome_fasta
    )


    genome = read_fasta_by_chr(
        args.genome_fasta
    )


    # ========================================================
    # Output containers
    # ========================================================

    base_buffer = []
    base_header_written = False
    base_buffer_window_count = 0

    seqlet_rows = []
    seqlet_fasta_records = []

    prediction_rows = []
    additivity_rows = []

    all_window_ids = []
    all_region_ids = []
    all_label_groups = []

    all_consensus_scores = []
    all_ensemble_probs = []
    all_stored_seed123_probs = []
    all_seed123_probs = []

    all_sequences = []
    all_onehot = []
    all_shap = []

    all_explainer_expected_values = []
    all_background_mean_logits = []
    all_expected_value_differences = []

    all_model_delta_logits = []
    all_shap_totals = []

    all_additivity_errors = []
    all_additivity_abs_errors = []
    all_additivity_relative_errors = []

    all_prediction_abs_differences = []


    # ========================================================
    # Process LOCO folds
    # ========================================================

    fold_list = sorted(
        selected[
            "fold"
        ]
        .unique()
        .tolist()
    )


    global_window_index = 0


    for fold_i, fold in enumerate(
        fold_list,
        start=1,
    ):

        fold_df = selected.loc[
            selected[
                "fold"
            ]
            ==
            fold
        ].copy()


        model_file = get_model_file(
            args.model_root,
            fold,
            args.model_seed,
        )


        print()
        print(
            f"[Fold {fold_i}/{len(fold_list)}] "
            f"{fold}: "
            f"{fold_df.shape[0]} canonical windows"
        )

        print(
            "Model:",
            model_file,
        )


        model = load_model(
            model_file,
            device,
        )


        shap_model = ShapOutputWrapper(
            model
        )

        shap_model.eval()


        for local_i, (_, row) in enumerate(
            fold_df.iterrows(),
            start=1,
        ):

            global_window_index += 1


            window_id = str(
                row[
                    "window_id"
                ]
            )

            region_id = str(
                row[
                    "region_id"
                ]
            )

            chrom = str(
                row[
                    "chr"
                ]
            )

            start = int(
                row[
                    "window_start"
                ]
            )

            end = int(
                row[
                    "window_end"
                ]
            )

            label_group = str(
                row[
                    "label_group"
                ]
            )

            consensus_score = float(
                row[
                    "cnn_consensus_percentile"
                ]
            )

            ensemble_prob = float(
                row[
                    "cnn_ensemble_prob"
                ]
            )

            seed_percentile_sd = float(
                row[
                    "cnn_seed_percentile_sd"
                ]
            )

            stored_seed123_prob = float(
                row[
                    "prob_seed_123"
                ]
            )


            # =================================================
            # Sequence
            # =================================================

            seq = extract_seq(
                genome,
                chrom,
                start,
                end,
                target_len=SEQUENCE_LENGTH,
            )


            x_np = one_hot_encode(
                seq
            )


            # =================================================
            # Sequence-specific dinucleotide background
            # =================================================

            bg_np = make_background(
                seq,
                args.n_background,
            )


            x = torch.tensor(
                x_np[
                    None,
                    :,
                    :,
                ],
                dtype=torch.float32,
                device=device,
            )


            bg = torch.tensor(
                bg_np,
                dtype=torch.float32,
                device=device,
            )


            # =================================================
            # Representative seed123 direct prediction
            # =================================================

            with torch.no_grad():

                seed123_logit = float(
                    model(
                        x
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(
                        -1
                    )[
                        0
                    ]
                )


                seed123_prob = float(
                    torch.sigmoid(
                        torch.tensor(
                            seed123_logit,
                            dtype=torch.float32,
                        )
                    ).item()
                )


            prediction_difference = float(
                seed123_prob
                -
                stored_seed123_prob
            )

            prediction_abs_difference = float(
                abs(
                    prediction_difference
                )
            )


            all_prediction_abs_differences.append(
                prediction_abs_difference
            )


            # =================================================
            # DeepSHAP
            # =================================================

            explainer = shap.DeepExplainer(
                shap_model,
                bg,
            )


            shap_values = explainer.shap_values(
                x
            )


            shap_arr = normalize_shap_array(
                shap_values
            )


            contrib = actual_base_contrib(
                shap_arr,
                x_np,
            )


            # =================================================
            # DeepSHAP additivity audit
            #
            # sum(all 4 x 500 SHAP values)
            #
            # ≈
            #
            # f(x) - E[f(background)]
            # =================================================

            explainer_expected_value = (
                normalize_expected_value(
                    explainer.expected_value
                )
            )


            with torch.no_grad():

                background_logits = (
                    shap_model(
                        bg
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(
                        -1
                    )
                )


            background_mean_logit = float(
                np.mean(
                    background_logits
                )
            )


            expected_value_difference = float(
                explainer_expected_value
                -
                background_mean_logit
            )


            model_delta_logit = float(
                seed123_logit
                -
                explainer_expected_value
            )


            shap_total = float(
                np.sum(
                    shap_arr
                )
            )


            additivity_error = float(
                shap_total
                -
                model_delta_logit
            )


            additivity_abs_error = float(
                abs(
                    additivity_error
                )
            )


            additivity_relative_error = float(
                additivity_abs_error
                /
                (
                    abs(
                        model_delta_logit
                    )
                    +
                    1e-8
                )
            )


            # =================================================
            # Window-level array metadata
            # =================================================

            all_window_ids.append(
                window_id
            )

            all_region_ids.append(
                region_id
            )

            all_label_groups.append(
                label_group
            )

            all_consensus_scores.append(
                consensus_score
            )

            all_ensemble_probs.append(
                ensemble_prob
            )

            all_stored_seed123_probs.append(
                stored_seed123_prob
            )

            all_seed123_probs.append(
                seed123_prob
            )

            all_sequences.append(
                seq
            )

            all_onehot.append(
                x_np
            )

            all_shap.append(
                shap_arr.astype(
                    np.float32
                )
            )


            all_explainer_expected_values.append(
                explainer_expected_value
            )

            all_background_mean_logits.append(
                background_mean_logit
            )

            all_expected_value_differences.append(
                expected_value_difference
            )

            all_model_delta_logits.append(
                model_delta_logit
            )

            all_shap_totals.append(
                shap_total
            )

            all_additivity_errors.append(
                additivity_error
            )

            all_additivity_abs_errors.append(
                additivity_abs_error
            )

            all_additivity_relative_errors.append(
                additivity_relative_error
            )


            # =================================================
            # Prediction audit
            # =================================================

            prediction_rows.append(
                {
                    "region_id":
                        region_id,

                    "window_id":
                        window_id,

                    "chr":
                        chrom,

                    "window_start":
                        start,

                    "window_end":
                        end,

                    "fold":
                        fold,

                    "cnn_consensus_percentile":
                        consensus_score,

                    "cnn_ensemble_prob":
                        ensemble_prob,

                    "cnn_seed_percentile_sd":
                        seed_percentile_sd,

                    "representative_seed":
                        args.model_seed,

                    "stored_seed123_prob":
                        stored_seed123_prob,

                    "direct_seed123_pred_logit":
                        seed123_logit,

                    "direct_seed123_pred_prob":
                        seed123_prob,

                    "direct_minus_stored_prob":
                        prediction_difference,

                    "direct_vs_stored_abs_difference":
                        prediction_abs_difference,
                }
            )


            # =================================================
            # Additivity audit
            # =================================================

            additivity_rows.append(
                {
                    "region_id":
                        region_id,

                    "window_id":
                        window_id,

                    "chr":
                        chrom,

                    "fold":
                        fold,

                    "representative_seed":
                        args.model_seed,

                    "seed123_pred_logit":
                        seed123_logit,

                    "seed123_pred_prob":
                        seed123_prob,

                    "explainer_expected_logit":
                        explainer_expected_value,

                    "background_mean_logit":
                        background_mean_logit,

                    "expected_value_minus_background_mean":
                        expected_value_difference,

                    "model_delta_logit":
                        model_delta_logit,

                    "shap_total_all_channels":
                        shap_total,

                    "additivity_error":
                        additivity_error,

                    "additivity_abs_error":
                        additivity_abs_error,

                    "additivity_relative_error":
                        additivity_relative_error,
                }
            )


            # =================================================
            # Base-level observed-base contribution
            # =================================================

            for pos0, base in enumerate(
                seq
            ):

                genomic_pos0 = (
                    start
                    +
                    pos0
                )


                base_buffer.append(
                    {
                        "region_id":
                            region_id,

                        "window_id":
                            window_id,

                        "chr":
                            chrom,

                        "window_start":
                            start,

                        "window_end":
                            end,

                        "pos0_in_window":
                            pos0,

                        "genomic_pos0":
                            genomic_pos0,

                        "genomic_pos1":
                            genomic_pos0
                            +
                            1,

                        "base":
                            base,

                        "label_group":
                            label_group,

                        "cnn_consensus_percentile":
                            consensus_score,

                        "cnn_ensemble_prob":
                            ensemble_prob,

                        "cnn_seed_percentile_sd":
                            seed_percentile_sd,

                        "representative_seed":
                            args.model_seed,

                        "stored_seed123_prob":
                            stored_seed123_prob,

                        "seed123_pred_logit":
                            seed123_logit,

                        "seed123_pred_prob":
                            seed123_prob,

                        "shap_contribution":
                            float(
                                contrib[
                                    pos0
                                ]
                            ),
                    }
                )


            base_buffer_window_count += 1


            if (
                base_buffer_window_count
                >=
                BASE_WRITE_CHUNK_WINDOWS
            ):

                (
                    base_buffer,
                    base_header_written,
                ) = flush_base_buffer(
                    base_buffer,
                    base_out,
                    base_header_written,
                )

                base_buffer_window_count = 0


            # =================================================
            # Legacy local positive seqlets
            # =================================================

            seqlets = select_seqlets(
                contrib,
                seqlet_len=args.seqlet_len,
                n_seqlets=args.n_seqlets_per_window,
                min_positive_sum=0.0,
            )


            for j, (
                seqlet_score,
                seqlet_start,
                seqlet_end,
                seqlet_center,
            ) in enumerate(
                seqlets,
                start=1,
            ):

                seqlet_seq = seq[
                    seqlet_start:
                    seqlet_end
                ]


                seqlet_id = (
                    f"{window_id}"
                    f"|seqlet{j}"
                    f"|{chrom}:"
                    f"{start + seqlet_start + 1}-"
                    f"{start + seqlet_end}"
                    f"|{label_group}"
                )


                seqlet_rows.append(
                    {
                        "seqlet_id":
                            seqlet_id,

                        "region_id":
                            region_id,

                        "window_id":
                            window_id,

                        "chr":
                            chrom,

                        "seqlet_start0_in_window":
                            seqlet_start,

                        "seqlet_end0_in_window":
                            seqlet_end,

                        "seqlet_center0_in_window":
                            seqlet_center,

                        "seqlet_start0_genome":
                            start
                            +
                            seqlet_start,

                        "seqlet_end0_genome":
                            start
                            +
                            seqlet_end,

                        "seqlet_start1_genome":
                            start
                            +
                            seqlet_start
                            +
                            1,

                        "seqlet_end1_genome":
                            start
                            +
                            seqlet_end,

                        "seqlet_len":
                            seqlet_end
                            -
                            seqlet_start,

                        "seqlet_sequence":
                            seqlet_seq,

                        "seqlet_shap_sum":
                            float(
                                seqlet_score
                            ),

                        "label_group":
                            label_group,

                        "cnn_consensus_percentile":
                            consensus_score,

                        "cnn_ensemble_prob":
                            ensemble_prob,

                        "representative_seed":
                            args.model_seed,

                        "seed123_pred_prob":
                            seed123_prob,

                        "selection_rank_in_window":
                            j,
                    }
                )


                seqlet_fasta_records.append(
                    (
                        seqlet_id,
                        seqlet_seq,
                    )
                )


            # =================================================
            # Progress
            # =================================================

            if (
                local_i % 25 == 0
                or
                local_i == len(
                    fold_df
                )
            ):

                print(
                    f"  {fold}: "
                    f"{local_i}/{len(fold_df)} canonical windows finished "
                    f"| global {global_window_index}/{len(selected)} "
                    f"| prediction abs diff="
                    f"{prediction_abs_difference:.3g} "
                    f"| additivity abs err="
                    f"{additivity_abs_error:.4g}"
                )


            del explainer


        del shap_model
        del model


        if device.type == "cuda":

            torch.cuda.empty_cache()


    # ========================================================
    # Flush remaining base rows
    # ========================================================

    (
        base_buffer,
        base_header_written,
    ) = flush_base_buffer(
        base_buffer,
        base_out,
        base_header_written,
    )


    # ========================================================
    # Compact outputs
    # ========================================================

    print()
    print(
        "Writing final outputs..."
    )


    seqlet_df = pd.DataFrame(
        seqlet_rows
    )

    prediction_df = pd.DataFrame(
        prediction_rows
    )

    additivity_df = pd.DataFrame(
        additivity_rows
    )


    seqlet_df.to_csv(
        seqlet_out,
        sep="\t",
        index=False,
    )


    write_fasta(
        seqlet_fasta_records,
        seqlet_fa,
    )


    prediction_df.to_csv(
        prediction_audit_out,
        sep="\t",
        index=False,
    )


    additivity_df.to_csv(
        additivity_out,
        sep="\t",
        index=False,
    )


    # ========================================================
    # TF-MoDISco-ready arrays
    # ========================================================

    np.savez_compressed(
        npz_out,

        window_ids=np.asarray(
            all_window_ids
        ),

        region_ids=np.asarray(
            all_region_ids
        ),

        label_groups=np.asarray(
            all_label_groups
        ),

        consensus_percentiles=np.asarray(
            all_consensus_scores,
            dtype=np.float32,
        ),

        ensemble_probs=np.asarray(
            all_ensemble_probs,
            dtype=np.float32,
        ),

        stored_seed123_probs=np.asarray(
            all_stored_seed123_probs,
            dtype=np.float32,
        ),

        representative_seed_probs=np.asarray(
            all_seed123_probs,
            dtype=np.float32,
        ),

        representative_seed=np.asarray(
            [
                args.model_seed
            ],
            dtype=np.int64,
        ),

        sequences=np.asarray(
            all_sequences
        ),

        onehot=np.stack(
            all_onehot,
            axis=0,
        ).astype(
            np.float32
        ),

        shap=np.stack(
            all_shap,
            axis=0,
        ).astype(
            np.float32
        ),

        explainer_expected_logits=np.asarray(
            all_explainer_expected_values,
            dtype=np.float32,
        ),

        background_mean_logits=np.asarray(
            all_background_mean_logits,
            dtype=np.float32,
        ),

        model_delta_logits=np.asarray(
            all_model_delta_logits,
            dtype=np.float32,
        ),

        shap_totals=np.asarray(
            all_shap_totals,
            dtype=np.float32,
        ),

        additivity_abs_errors=np.asarray(
            all_additivity_abs_errors,
            dtype=np.float32,
        ),

        additivity_relative_errors=np.asarray(
            all_additivity_relative_errors,
            dtype=np.float32,
        ),

        prediction_abs_differences=np.asarray(
            all_prediction_abs_differences,
            dtype=np.float32,
        ),
    )


    # ========================================================
    # Final structural QC
    # ========================================================

    if len(
        all_window_ids
    ) != len(
        selected
    ):

        raise RuntimeError(
            "Not all canonical windows received SHAP values."
        )


    if len(
        set(
            all_window_ids
        )
    ) != len(
        all_window_ids
    ):

        raise RuntimeError(
            "Duplicated canonical window IDs in SHAP output."
        )


    if len(
        set(
            all_region_ids
        )
    ) != len(
        all_region_ids
    ):

        raise RuntimeError(
            "Duplicated region IDs in canonical SHAP output."
        )


    # ========================================================
    # Summary statistics
    # ========================================================

    median_abs_error = float(
        np.median(
            all_additivity_abs_errors
        )
    )

    max_abs_error = float(
        np.max(
            all_additivity_abs_errors
        )
    )

    median_relative_error = float(
        np.median(
            all_additivity_relative_errors
        )
    )

    max_relative_error = float(
        np.max(
            all_additivity_relative_errors
        )
    )

    median_expected_value_difference = float(
        np.median(
            np.abs(
                all_expected_value_differences
            )
        )
    )

    max_expected_value_difference = float(
        np.max(
            np.abs(
                all_expected_value_differences
            )
        )
    )

    median_prediction_abs_difference = float(
        np.median(
            all_prediction_abs_differences
        )
    )

    mean_prediction_abs_difference = float(
        np.mean(
            all_prediction_abs_differences
        )
    )

    max_prediction_abs_difference = float(
        np.max(
            all_prediction_abs_differences
        )
    )


    summary = pd.DataFrame(
        [
            {
                "analysis":
                    "formal_canonical",

                "interpretation_unit":
                    "CNN_independent_canonical_500bp_window",

                "n_windows":
                    len(
                        all_window_ids
                    ),

                "n_regions":
                    len(
                        set(
                            all_region_ids
                        )
                    ),

                "representative_model_seed":
                    args.model_seed,

                "background_random_seed":
                    args.random_seed,

                "n_background":
                    args.n_background,

                "sequence_length":
                    SEQUENCE_LENGTH,

                "first_pool_kernel":
                    4,

                "second_pool_kernel":
                    4,

                "final_explanation_pool_kernel":
                    FINAL_POOL_KERNEL,

                "formal_training_final_pool":
                    "AdaptiveMaxPool1d(1)",

                "n_seqlets":
                    len(
                        seqlet_rows
                    ),

                "seqlet_len":
                    args.seqlet_len,

                "n_seqlets_per_window":
                    args.n_seqlets_per_window,

                "median_consensus_percentile":
                    float(
                        np.median(
                            all_consensus_scores
                        )
                    ),

                "median_10seed_ensemble_prob":
                    float(
                        np.median(
                            all_ensemble_probs
                        )
                    ),

                "median_stored_seed123_prob":
                    float(
                        np.median(
                            all_stored_seed123_probs
                        )
                    ),

                "median_direct_seed123_pred_prob":
                    float(
                        np.median(
                            all_seed123_probs
                        )
                    ),

                "median_direct_vs_stored_seed123_abs_difference":
                    median_prediction_abs_difference,

                "mean_direct_vs_stored_seed123_abs_difference":
                    mean_prediction_abs_difference,

                "max_direct_vs_stored_seed123_abs_difference":
                    max_prediction_abs_difference,

                "attribution_target":
                    "CNN_logit",

                "background_method":
                    (
                        "sequence_specific_"
                        "dinucleotide_shuffle"
                    ),

                "median_expected_value_vs_background_mean_abs_difference":
                    median_expected_value_difference,

                "max_expected_value_vs_background_mean_abs_difference":
                    max_expected_value_difference,

                "median_additivity_abs_error":
                    median_abs_error,

                "max_additivity_abs_error":
                    max_abs_error,

                "median_additivity_relative_error":
                    median_relative_error,

                "max_additivity_relative_error":
                    max_relative_error,
            }
        ]
    )


    summary.to_csv(
        summary_out,
        sep="\t",
        index=False,
    )


    # ========================================================
    # Console summary
    # ========================================================

    print()
    print("=" * 88)
    print("FIG2 FORMAL CANONICAL SEED123 DEEPSHAP COMPLETE")
    print("=" * 88)

    print(
        "Canonical windows:",
        len(
            all_window_ids
        ),
    )

    print(
        "Regions:",
        len(
            set(
                all_region_ids
            )
        ),
    )

    print(
        "Representative model seed:",
        args.model_seed,
    )

    print(
        "Median 10-seed consensus percentile:",
        f"{np.median(all_consensus_scores):.6f}",
    )

    print(
        "Median stored seed123 probability:",
        f"{np.median(all_stored_seed123_probs):.6f}",
    )

    print(
        "Median direct seed123 probability:",
        f"{np.median(all_seed123_probs):.6f}",
    )


    print()
    print(
        "Seed123 prediction reproduction audit:"
    )

    print(
        "  Median |direct - stored|:",
        f"{median_prediction_abs_difference:.6g}",
    )

    print(
        "  Mean |direct - stored|:",
        f"{mean_prediction_abs_difference:.6g}",
    )

    print(
        "  Maximum |direct - stored|:",
        f"{max_prediction_abs_difference:.6g}",
    )


    print()
    print(
        "DeepSHAP additivity audit:"
    )

    print(
        "  Median |explainer expected - background mean|:",
        f"{median_expected_value_difference:.6g}",
    )

    print(
        "  Maximum |explainer expected - background mean|:",
        f"{max_expected_value_difference:.6g}",
    )

    print(
        "  Median additivity absolute error:",
        f"{median_abs_error:.6g}",
    )

    print(
        "  Maximum additivity absolute error:",
        f"{max_abs_error:.6g}",
    )

    print(
        "  Median additivity relative error:",
        f"{median_relative_error:.6g}",
    )

    print(
        "  Maximum additivity relative error:",
        f"{max_relative_error:.6g}",
    )


    print()
    print(
        "Canonical windows:"
    )
    print(
        selected_out
    )

    print()
    print(
        "Base-level observed-base SHAP:"
    )
    print(
        base_out
    )

    print()
    print(
        "Channel-level SHAP:"
    )
    print(
        npz_out
    )

    print()
    print(
        "Legacy positive seqlets:"
    )
    print(
        seqlet_out
    )

    print()
    print(
        "Seed123 prediction audit:"
    )
    print(
        prediction_audit_out
    )

    print()
    print(
        "DeepSHAP additivity audit:"
    )
    print(
        additivity_out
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
