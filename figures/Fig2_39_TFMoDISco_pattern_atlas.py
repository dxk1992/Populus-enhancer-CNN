
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig.2d: CNN-derived TF-MoDISco sequence-pattern atlas.

Inputs:
  11 canonical_full__pattern_*.tsv PWM files
  Existing JASPAR2026 annotation summary

Outputs:
  Fig2d_TFMoDISco_11pattern_atlas.pdf
  Fig2d_TFMoDISco_11pattern_atlas.svg
  Fig2d_TFMoDISco_11pattern_atlas.png
  Fig2d_11pattern_annotation_QC.tsv

All logos are generated from real PWM probabilities.
No new motif discovery or TF annotation is performed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from matplotlib.patches import PathPatch, Rectangle


BASE_DEFAULT = Path(
    "results/deep_learning_sequence_grammar/"
    "Fig2_10seed_consensus_interpretation"
)

BASES = ("A", "C", "G", "T")

BASE_COLOR = {
    "A": "#CE762F",
    "C": "#489E73",
    "G": "#3476B1",
    "T": "#BC6EAA"
}

FONT = FontProperties(
    family="DejaVu Sans",
    weight="bold"
)

GLYPHS = {
    base: TextPath(
        (0, 0),
        base,
        size=1,
        prop=FONT
    )
    for base in BASES
}


def load_data(base):

    annotation_file = (
        base
        / "12_canonical_JASPAR2026_Tomtom_annotation"
        / "summary"
        / "canonical_P0_P10_JASPAR2026_annotation_summary.tsv"
    )

    pwm_dir = (
        base
        / "11_canonical_pattern_export"
        / "pattern_pwm"
    )

    if not annotation_file.exists():
        raise FileNotFoundError(annotation_file)

    ann = pd.read_csv(
        annotation_file,
        sep="\t",
        low_memory=False
    )

    required = {
        "motif_id",
        "seqlet_support",
        "annotation_status",
        "best_JASPAR_name",
        "best_qvalue"
    }

    missing = required - set(ann.columns)

    if missing:
        raise ValueError(
            f"Annotation columns missing: {sorted(missing)}"
        )

    if ann["motif_id"].duplicated().any():
        raise ValueError("Duplicate canonical motif IDs")

    results = []

    for i in range(11):

        motif_id = f"canonical_full__pattern_{i}"

        annotation = ann.loc[
            ann["motif_id"] == motif_id
        ]

        if len(annotation) != 1:
            raise ValueError(
                f"Expected one annotation for {motif_id}; "
                f"found {len(annotation)}"
            )

        pwm_file = pwm_dir / f"{motif_id}.tsv"

        if not pwm_file.exists():
            raise FileNotFoundError(pwm_file)

        pwm = pd.read_csv(
            pwm_file,
            sep="\t"
        )

        pwm_required = {
            "position", "A", "C", "G", "T"
        }

        missing = pwm_required - set(pwm.columns)

        if missing:
            raise ValueError(
                f"{pwm_file}: missing {sorted(missing)}"
            )

        pwm = (
            pwm.sort_values("position")
            .reset_index(drop=True)
        )

        positions = pwm["position"].to_numpy(
            dtype=int
        )

        matrix = (
            pwm[list(BASES)]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(dtype=float)
        )

        if len(matrix) != 35:
            raise ValueError(
                f"{motif_id}: expected 35 bp, "
                f"found {len(matrix)}"
            )

        if not np.array_equal(
            positions,
            np.arange(1, 36)
        ):
            raise ValueError(
                f"{motif_id}: invalid position indexing"
            )

        if (
            not np.isfinite(matrix).all()
            or (matrix < 0).any()
        ):
            raise ValueError(
                f"{motif_id}: invalid PWM values"
            )

        if not np.allclose(
            matrix.sum(axis=1),
            1.0,
            atol=0.002
        ):
            raise ValueError(
                f"{motif_id}: PWM rows do not sum to 1"
            )

        matrix = (
            matrix
            / matrix.sum(axis=1)[:, None]
        )

        r = annotation.iloc[0]

        n = int(r["seqlet_support"])
        q = float(r["best_qvalue"])

        matched = (
            str(r["annotation_status"]).lower()
            == "matched"
            and q < 0.05
        )

        best_match = (
            str(r["best_JASPAR_name"])
            if matched
            else "Unresolved"
        )

        entropy = -(
            matrix
            * np.log2(
                np.clip(matrix, 1e-12, 1)
            )
        ).sum(axis=1)

        information = np.maximum(
            0,
            2 - entropy
        )

        results.append({
            "pattern": f"P{i}",
            "motif_id": motif_id,
            "n": n,
            "q": q,
            "matched": matched,
            "best_match": best_match,
            "pwm": matrix,
            "information": information,
            "mean_gc": float(
                np.mean(
                    matrix[:, 1] + matrix[:, 2]
                )
            ),
            "total_information_bits": float(
                information.sum()
            )
        })

    if sum(d["n"] for d in results) != 2659:
        raise ValueError(
            "Pattern support does not sum to 2659"
        )

    return results


def draw_logo(ax, matrix, information):

    ax.set_xlim(0.45, 35.55)
    ax.set_ylim(0, 2.08)
    ax.axis("off")

    for pos in range(35):

        heights = (
            matrix[pos] * information[pos]
        )

        bottom = 0.0

        # Standard information-logo stacking:
        # smaller letters below larger letters.
        for j in np.argsort(heights):

            height = float(heights[j])

            if height < 0.008:
                continue

            base = BASES[j]

            glyph = GLYPHS[base]
            bounds = glyph.get_extents()

            transform = (
                Affine2D()
                .translate(
                    -bounds.x0,
                    -bounds.y0
                )
                .scale(
                    0.88 / bounds.width,
                    height / bounds.height
                )
                .translate(
                    pos + 1 - 0.44,
                    bottom
                )
            )

            ax.add_patch(
                PathPatch(
                    glyph,
                    transform=(
                        transform + ax.transData
                    ),
                    facecolor=BASE_COLOR[base],
                    edgecolor="none"
                )
            )

            bottom += height

    ax.axhline(
        0,
        color="#BCC6CD",
        linewidth=0.35
    )

    ax.plot(
        [0.48, 0.48],
        [0, 2],
        color="#AEBCC6",
        linewidth=0.35
    )

    for tick in (0, 1, 2):

        ax.plot(
            [0.48, 0.78],
            [tick, tick],
            color="#9FAEB8",
            linewidth=0.35
        )

    ax.text(
        0.1,
        1,
        "bits",
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.5,
        color="#657380"
    )


def plot_atlas(results, outdir):

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none"
    })

    fig = plt.figure(
        figsize=(13.5, 8.5),
        facecolor="white"
    )

    fig.text(
        0.028, 0.971,
        "d",
        fontsize=18,
        fontweight="bold",
        va="top",
        color="#182A35"
    )

    fig.text(
        0.086, 0.970,
        "CNN-derived sequence patterns",
        fontsize=13.5,
        fontweight="bold",
        va="top",
        color="#263640"
    )

    fig.text(
        0.086, 0.942,
        "Canonical TF-MoDISco · JASPAR 2026 similarity",
        fontsize=9.2,
        color="#627380",
        va="top"
    )

    header_y = 0.900

    headers = [
        (0.035, "Pattern", "left"),
        (0.159, "Canonical PWM (35 bp)", "left"),
        (0.764, "Seqlets", "center"),
        (0.826, "Best JASPAR hit", "left"),
        (0.970, "Tomtom q", "right")
    ]

    for x, label, align in headers:

        fig.text(
            x,
            header_y,
            label,
            fontsize=9,
            fontweight="bold",
            ha=align,
            color="#3E5260"
        )

    row_height = 0.0705
    top = 0.886

    for i, item in enumerate(results):

        y_top = top - i * row_height
        y_bottom = y_top - row_height

        if i % 2 == 0:

            fig.add_artist(
                Rectangle(
                    (
                        0.027,
                        y_bottom + 0.001
                    ),
                    0.947,
                    row_height - 0.003,
                    transform=fig.transFigure,
                    facecolor="#F6F8FA",
                    edgecolor="none",
                    zorder=-10
                )
            )

        center_y = (
            y_bottom + row_height * 0.5
        )

        fig.text(
            0.048,
            center_y,
            item["pattern"],
            fontsize=10.1,
            fontweight="bold",
            va="center",
            color="#253B4A"
        )

        logo_ax = fig.add_axes([
            0.160,
            y_bottom + 0.010,
            0.563,
            row_height - 0.013
        ])

        draw_logo(
            logo_ax,
            item["pwm"],
            item["information"]
        )

        fig.text(
            0.766,
            center_y,
            str(item["n"]),
            fontsize=9.3,
            ha="center",
            va="center",
            color="#263B46"
        )

        fig.text(
            0.827,
            center_y,
            item["best_match"],
            fontsize=9.1,
            va="center",
            color=(
                "#274C5C"
                if item["matched"]
                else "#81909A"
            )
        )

        q_label = (
            f'{item["q"]:.2g}'
            if item["matched"]
            else f'{item["q"]:.3f} (ns)'
        )

        fig.text(
            0.970,
            center_y,
            q_label,
            fontsize=8.5,
            ha="right",
            va="center",
            color=(
                "#3A5866"
                if item["matched"]
                else "#81909A"
            )
        )

    fig.text(
        0.028,
        0.052,
        "Sequence logos: position-specific information "
        "content (bits); full 35-bp patterns.",
        fontsize=8,
        color="#627380"
    )

    fig.text(
        0.028,
        0.030,
        "JASPAR annotations indicate sequence similarity, "
        "not experimentally established TF binding.",
        fontsize=8,
        color="#627380"
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True
    )

    for ext in ["pdf", "svg", "png"]:

        target = (
            outdir
            / f"Fig2d_TFMoDISco_11pattern_atlas.{ext}"
        )

        fig.savefig(
            target,
            dpi=400,
            bbox_inches="tight",
            pad_inches=0.07,
            facecolor="white"
        )

        print("Wrote:", target)

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base",
        type=Path,
        default=BASE_DEFAULT
    )

    parser.add_argument(
        "--outdir",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if args.outdir is None:

        args.outdir = (
            args.base
            / "39_Fig2d_pattern_atlas"
        )

    results = load_data(args.base)

    args.outdir.mkdir(
        parents=True,
        exist_ok=True
    )

    qc = pd.DataFrame([
        {
            "pattern": d["pattern"],
            "motif_id": d["motif_id"],
            "seqlet_support": d["n"],
            "best_JASPAR_match": d["best_match"],
            "Tomtom_q": d["q"],
            "significant_q005": d["matched"],
            "mean_pwm_gc": d["mean_gc"],
            "total_information_bits": (
                d["total_information_bits"]
            )
        }
        for d in results
    ])

    qc.to_csv(
        args.outdir
        / "Fig2d_11pattern_annotation_QC.tsv",
        sep="\t",
        index=False
    )

    print(
        "Patterns:", len(results),
        "| Seqlets:", sum(d["n"] for d in results),
        "| JASPAR q<0.05:",
        sum(d["matched"] for d in results)
    )

    plot_atlas(
        results,
        args.outdir
    )


if __name__ == "__main__":
    main()

