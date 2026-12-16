# AUTO-GENERATED: original source remains unchanged.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Final Fig.2g
============

Representative real enhancer-like loci for:

    P6 = DOF/CDF-like
    P1 = ERF-like

Upper track:
    observed A/C/G/T DeepSHAP contribution

Lower track:
    saturation ISM
    delta_logit = mutant logit - WT logit

Display:
    200 bp centered on the formal 35-bp TF-MoDISco seqlet.

Important orientation rule
--------------------------
P6-A:
    rc = False
    plotted in original 500-bp orientation

P1:
    rc = True
    the ENTIRE 500-bp sequence, DeepSHAP track, mutation positions,
    reference bases, and alternative bases are reverse-complemented
    for plotting.

    delta_logit itself is unchanged.

This ensures that the representative real locus is displayed in the
same sequence orientation as the TF-MoDISco aggregate pattern.

No model is rerun in this script.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D


# ============================================================
# Paths
# ============================================================

BASE = Path(
    "results/deep_learning_sequence_grammar/"
    "Fig2_10seed_consensus_interpretation"
)

ISM_DIR = (
    BASE
    / "42_Fig2G_P1_002067_formal_ISM"
)

EXEMPLAR_FILE = (
    ISM_DIR
    / "Fig2G_refined_exemplars.tsv"
)

COMBINED_FILE = (
    ISM_DIR
    / "Fig2G_refined_DeepSHAP_ISM_combined_position_table.tsv"
)

MUTATION_FILE = (
    ISM_DIR
    / "Fig2G_refined_seed123_saturation_ISM_all_mutations.tsv"
)

OUTDIR = (
    BASE
    / "43_Fig2G_P1_002067_plot"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Final frozen main-figure exemplars
# ============================================================

PANELS = [

    {
        "candidate": "P6-A",
        "pattern": "P6",
        "title": "DOF/CDF-like (P6)",
        "window_id":
            "co_dACR_K27ac_union_002598__w003",
        "expected_seqlet":
            (95, 129),
        "expected_rc":
            0,
    },

{'candidate': 'P1',
 'pattern': 'P1',
 'title': 'ERF-like (P1)',
 'window_id': 'co_dACR_K27ac_union_002067__w003',
 'expected_seqlet': (228, 262),
 'expected_rc': 1}
]


# ============================================================
# Display
# ============================================================

DISPLAY_WIDTH = 200


# ============================================================
# A/C/G/T colors
#
# Kept identical to the original Fig2 200-bp plot.
# ============================================================

BASE_COLORS = {
    "A": "#4C956C",
    "C": "#457B9D",
    "G": "#E9A23B",
    "T": "#C95D63",
}


ALT_OFFSETS = {
    "A": -0.27,
    "C": -0.09,
    "G":  0.09,
    "T":  0.27,
}


COMPLEMENT = {
    "A": "T",
    "C": "G",
    "G": "C",
    "T": "A",
}


# ============================================================
# Typography
# ============================================================

FONT = FontProperties(
    family="DejaVu Sans",
    weight="bold"
)


LETTER_PATHS = {
    base: TextPath(
        (0, 0),
        base,
        size=1,
        prop=FONT
    )
    for base in "ACGT"
}


# ============================================================
# Read formal outputs
# ============================================================

for path in [
    EXEMPLAR_FILE,
    COMBINED_FILE,
    MUTATION_FILE,
]:
    if not path.exists():
        raise FileNotFoundError(path)


exemplars = pd.read_csv(
    EXEMPLAR_FILE,
    sep="\t"
)


combined = pd.read_csv(
    COMBINED_FILE,
    sep="\t"
)


mutations = pd.read_csv(
    MUTATION_FILE,
    sep="\t"
)


print()
print("=" * 96)
print("FINAL FIG2G P6/P1 200-bp DeepSHAP + saturation ISM")
print("=" * 96)

print()
print("Exemplars:")
print(EXEMPLAR_FILE)

print()
print("Combined position table:")
print(COMBINED_FILE)

print()
print("Mutation table:")
print(MUTATION_FILE)


# ============================================================
# Utility functions
# ============================================================

def complement_base(base):

    base = str(base).upper()

    if base not in COMPLEMENT:
        raise RuntimeError(
            f"Unexpected nucleotide: {base}"
        )

    return COMPLEMENT[base]


def centered_display_range(
    seqlet_start_1based,
    seqlet_end_1based,
    width=200,
):

    """
    Return 0-based half-open display interval [xmin, xmax).

    The 200-bp display is centered on the 35-bp seqlet.
    """

    start0 = (
        int(seqlet_start_1based)
        -
        1
    )

    end0 = int(
        seqlet_end_1based
    )

    center = (
        start0
        +
        end0
    ) / 2.0

    # Explicit half-up rounding.
    center_integer = int(
        np.floor(
            center
            +
            0.5
        )
    )

    xmin = (
        center_integer
        -
        width // 2
    )

    xmax = (
        xmin
        +
        width
    )

    if xmin < 0:

        xmax -= xmin
        xmin = 0


    if xmax > 500:

        shift = (
            xmax
            -
            500
        )

        xmin -= shift
        xmax = 500


    if (
        xmin < 0
        or
        xmax > 500
        or
        xmax - xmin != width
    ):
        raise RuntimeError(
            "Could not derive exact "
            f"{width}-bp display range."
        )

    return (
        int(xmin),
        int(xmax)
    )


def draw_letter(
    ax,
    base,
    x,
    value,
    width=0.92,
):

    """
    Draw one observed nucleotide.

    Letter height = signed DeepSHAP contribution.

    Positive:
        extends upward from zero.

    Negative:
        extends downward from zero.
    """

    base = str(base).upper()

    if base not in LETTER_PATHS:
        return

    value = float(value)

    if (
        not np.isfinite(value)
        or
        abs(value) < 1e-12
    ):
        return


    path = LETTER_PATHS[
        base
    ]

    bbox = path.get_extents()


    sx = (
        width
        /
        bbox.width
    )

    sy = (
        abs(value)
        /
        bbox.height
    )


    transform = Affine2D()

    # Normalize glyph bounding box to origin.
    transform.translate(
        -bbox.x0,
        -bbox.y0
    )

    # Scale to requested width and contribution height.
    transform.scale(
        sx,
        sy
    )

    # Negative contributions extend downward.
    if value < 0:

        transform.scale(
            1,
            -1
        )

    # Position glyph center.
    transform.translate(
        x - width / 2,
        0
    )


    patch = PathPatch(
        path,
        transform=
            transform
            +
            ax.transData,
        facecolor=
            BASE_COLORS[base],
        edgecolor="none",
        linewidth=0,
        zorder=4,
    )

    ax.add_patch(
        patch
    )


def padded_limits(
    values,
    top_extra=0.12,
):

    values = np.asarray(
        values,
        dtype=float
    )

    ymin = min(
        0.0,
        float(
            np.nanmin(values)
        )
    )

    ymax = max(
        0.0,
        float(
            np.nanmax(values)
        )
    )

    span = (
        ymax
        -
        ymin
    )

    if span <= 0:

        span = 1.0


    return (
        ymin - 0.08 * span,
        ymax + top_extra * span,
    )


# ============================================================
# Prepare one candidate in plotting orientation
# ============================================================

def prepare_panel(panel):

    candidate = panel[
        "candidate"
    ]

    window_id = panel[
        "window_id"
    ]

    expected_start1, expected_end1 = (
        panel[
            "expected_seqlet"
        ]
    )

    expected_rc = int(
        panel[
            "expected_rc"
        ]
    )


    # --------------------------------------------------------
    # Exemplar metadata
    # --------------------------------------------------------

    meta = exemplars.loc[
        exemplars[
            "candidate"
        ].astype(str)
        ==
        candidate
    ].copy()


    if len(meta) != 1:

        raise RuntimeError(
            f"{candidate}: expected exactly one "
            f"exemplar metadata row; found {len(meta)}"
        )


    meta = meta.iloc[0]


    if str(
        meta[
            "window_id"
        ]
    ) != window_id:

        raise RuntimeError(
            f"{candidate}: unexpected window ID."
        )


    original_start1 = int(
        meta[
            "seqlet_start_1based"
        ]
    )

    original_end1 = int(
        meta[
            "seqlet_end_1based_inclusive"
        ]
    )

    rc = int(
        meta[
            "is_revcomp"
        ]
    )


    if (
        original_start1
        !=
        expected_start1
        or
        original_end1
        !=
        expected_end1
    ):
        raise RuntimeError(
            f"{candidate}: seqlet mismatch. "
            f"Expected "
            f"{expected_start1}-{expected_end1}; "
            f"observed "
            f"{original_start1}-{original_end1}"
        )


    if rc != expected_rc:

        raise RuntimeError(
            f"{candidate}: orientation mismatch."
        )


    # --------------------------------------------------------
    # Full 500-position DeepSHAP table
    # --------------------------------------------------------

    pos = combined.loc[
        combined[
            "candidate"
        ].astype(str)
        ==
        candidate
    ].copy()


    if len(pos) != 500:

        raise RuntimeError(
            f"{candidate}: expected 500 position rows; "
            f"found {len(pos)}"
        )


    # --------------------------------------------------------
    # Full 1500-mutation ISM table
    # --------------------------------------------------------

    mut = mutations.loc[
        mutations[
            "candidate"
        ].astype(str)
        ==
        candidate
    ].copy()


    if len(mut) != 1500:

        raise RuntimeError(
            f"{candidate}: expected 1500 mutation rows; "
            f"found {len(mut)}"
        )


    # ========================================================
    # Convert whole 500-bp input into TF-MoDISco orientation
    # ========================================================

    if rc == 0:

        pos[
            "plot_pos0"
        ] = pd.to_numeric(
            pos[
                "position_0based"
            ]
        ).astype(int)


        pos[
            "plot_base"
        ] = (
            pos[
                "base"
            ]
            .astype(str)
            .str.upper()
        )


        mut[
            "plot_pos0"
        ] = pd.to_numeric(
            mut[
                "position_0based"
            ]
        ).astype(int)


        mut[
            "plot_reference_base"
        ] = (
            mut[
                "reference_base"
            ]
            .astype(str)
            .str.upper()
        )


        mut[
            "plot_alternative_base"
        ] = (
            mut[
                "alternative_base"
            ]
            .astype(str)
            .str.upper()
        )


        plot_seqlet_start1 = (
            original_start1
        )

        plot_seqlet_end1 = (
            original_end1
        )


    else:

        # ----------------------------------------------------
        # Reverse-complement the entire 500-bp input.
        #
        # Original 0-based p:
        #
        #     p' = 499 - p
        #
        # Original 1-based interval:
        #
        #     start..end
        #
        # becomes:
        #
        #     501-end .. 501-start
        # ----------------------------------------------------

        pos[
            "plot_pos0"
        ] = (
            499
            -
            pd.to_numeric(
                pos[
                    "position_0based"
                ]
            ).astype(int)
        )


        pos[
            "plot_base"
        ] = [
            complement_base(
                base
            )
            for base in pos[
                "base"
            ]
        ]


        mut[
            "plot_pos0"
        ] = (
            499
            -
            pd.to_numeric(
                mut[
                    "position_0based"
                ]
            ).astype(int)
        )


        mut[
            "plot_reference_base"
        ] = [
            complement_base(
                base
            )
            for base in mut[
                "reference_base"
            ]
        ]


        mut[
            "plot_alternative_base"
        ] = [
            complement_base(
                base
            )
            for base in mut[
                "alternative_base"
            ]
        ]


        plot_seqlet_start1 = (
            501
            -
            original_end1
        )


        plot_seqlet_end1 = (
            501
            -
            original_start1
        )


    # --------------------------------------------------------
    # Formal 200-bp display range
    # --------------------------------------------------------

    xmin, xmax = (
        centered_display_range(
            plot_seqlet_start1,
            plot_seqlet_end1,
            DISPLAY_WIDTH,
        )
    )


    plot_seqlet_start0 = (
        plot_seqlet_start1
        -
        1
    )

    plot_seqlet_end0 = (
        plot_seqlet_end1
    )


    # --------------------------------------------------------
    # Restrict display
    # --------------------------------------------------------

    pos_display = pos.loc[
        (
            pos[
                "plot_pos0"
            ]
            >=
            xmin
        )
        &
        (
            pos[
                "plot_pos0"
            ]
            <
            xmax
        )
    ].copy()


    mut_display = mut.loc[
        (
            mut[
                "plot_pos0"
            ]
            >=
            xmin
        )
        &
        (
            mut[
                "plot_pos0"
            ]
            <
            xmax
        )
    ].copy()


    if len(
        pos_display
    ) != 200:

        raise RuntimeError(
            f"{candidate}: expected 200 displayed "
            f"positions; found {len(pos_display)}"
        )


    if len(
        mut_display
    ) != 600:

        raise RuntimeError(
            f"{candidate}: expected 600 displayed "
            f"mutations; found {len(mut_display)}"
        )


    pos_display = pos_display.sort_values(
        "plot_pos0"
    )


    mut_display = mut_display.sort_values(
        [
            "plot_pos0",
            "plot_alternative_base",
        ]
    )


    # --------------------------------------------------------
    # Displayed genomic interval
    # --------------------------------------------------------

    chrom = str(
        meta[
            "chrom"
        ]
    )


    window_start = int(
        meta[
            "window_start"
        ]
    )


    window_end = int(
        meta[
            "window_end"
        ]
    )


    if (
        window_end
        -
        window_start
        !=
        500
    ):

        raise RuntimeError(
            f"{candidate}: canonical window "
            "is not 500 bp."
        )


    if rc == 0:

        genomic_start = (
            window_start
            +
            xmin
        )

        genomic_end = (
            window_start
            +
            xmax
        )

    else:

        # Display range is defined after reversing the 500 bp.
        # Convert it back to the original genomic coordinates.
        genomic_start = (
            window_start
            +
            (
                500
                -
                xmax
            )
        )

        genomic_end = (
            window_start
            +
            (
                500
                -
                xmin
            )
        )


    locus_label = (
        f"{chrom}:"
        f"{genomic_start:,}"
        "–"
        f"{genomic_end:,}"
    )


    if rc:

        locus_label += " (RC)"


    # --------------------------------------------------------
    # Console audit
    # --------------------------------------------------------

    print()
    print("-" * 96)

    print(
        f"{candidate} | "
        f"{panel['title']}"
    )

    print(
        "Window:",
        window_id
    )

    print(
        "Original seqlet:",
        f"{original_start1}-{original_end1}"
    )

    print(
        "rc:",
        bool(rc)
    )

    print(
        "Plot-orientation seqlet:",
        f"{plot_seqlet_start1}-{plot_seqlet_end1}"
    )

    print(
        "200-bp plot range [0-based):",
        f"{xmin}-{xmax}"
    )

    print(
        "Genomic display interval:",
        locus_label
    )


    return {

        "panel":
            panel,

        "meta":
            meta,

        "positions":
            pos_display,

        "mutations":
            mut_display,

        "xmin":
            xmin,

        "xmax":
            xmax,

        "seqlet_start0":
            plot_seqlet_start0,

        "seqlet_end0":
            plot_seqlet_end0,

        "seqlet_start1":
            plot_seqlet_start1,

        "seqlet_end1":
            plot_seqlet_end1,

        "rc":
            rc,

        "locus_label":
            locus_label,

        "genomic_start":
            genomic_start,

        "genomic_end":
            genomic_end,
    }


# ============================================================
# Prepare final two panels
# ============================================================

prepared = [
    prepare_panel(
        panel
    )
    for panel in PANELS
]


# ============================================================
# Save orientation audit
# ============================================================

orientation_rows = []

for item in prepared:

    panel = item[
        "panel"
    ]

    meta = item[
        "meta"
    ]

    orientation_rows.append(
        {
            "candidate":
                panel[
                    "candidate"
                ],

            "title":
                panel[
                    "title"
                ],

            "window_id":
                panel[
                    "window_id"
                ],

            "chrom":
                meta[
                    "chrom"
                ],

            "window_start":
                int(
                    meta[
                        "window_start"
                    ]
                ),

            "window_end":
                int(
                    meta[
                        "window_end"
                    ]
                ),

            "is_revcomp":
                item[
                    "rc"
                ],

            "plot_seqlet_start_1based":
                item[
                    "seqlet_start1"
                ],

            "plot_seqlet_end_1based_inclusive":
                item[
                    "seqlet_end1"
                ],

            "plot_xmin_0based":
                item[
                    "xmin"
                ],

            "plot_xmax_0based_exclusive":
                item[
                    "xmax"
                ],

            "genomic_display_start":
                item[
                    "genomic_start"
                ],

            "genomic_display_end":
                item[
                    "genomic_end"
                ],

            "locus_label":
                item[
                    "locus_label"
                ],
        }
    )


orientation_audit = pd.DataFrame(
    orientation_rows
)


ORIENTATION_FILE = (
    OUTDIR
    / "Fig2G_final_plot_orientation_audit.tsv"
)


orientation_audit.to_csv(
    ORIENTATION_FILE,
    sep="\t",
    index=False,
)


# ============================================================
# Plot one exemplar
# ============================================================

def plot_exemplar(
    ax_shap,
    ax_ism,
    item,
):

    panel = item[
        "panel"
    ]

    pos = item[
        "positions"
    ]

    mut = item[
        "mutations"
    ]

    xmin = item[
        "xmin"
    ]

    xmax = item[
        "xmax"
    ]

    seqlet_start0 = item[
        "seqlet_start0"
    ]

    seqlet_end0 = item[
        "seqlet_end0"
    ]


    # ========================================================
    # Upper track: observed-base DeepSHAP
    # ========================================================

    shap_values = pd.to_numeric(
        pos[
            "observed_DeepSHAP_contribution"
        ]
    ).to_numpy(
        dtype=float
    )


    shap_ymin, shap_ymax = (
        padded_limits(
            shap_values,
            top_extra=0.12,
        )
    )


    ax_shap.set_xlim(
        xmin,
        xmax
    )

    ax_shap.set_ylim(
        shap_ymin,
        shap_ymax
    )


    # TF-MoDISco seqlet.
    ax_shap.axvspan(
        seqlet_start0,
        seqlet_end0,
        color="0.75",
        alpha=0.22,
        linewidth=0,
        zorder=0,
    )


    ax_shap.axhline(
        0,
        color="0.45",
        linewidth=0.65,
        linestyle="--",
        zorder=1,
    )


    for _, row in pos.iterrows():

        draw_letter(
            ax=ax_shap,
            base=row[
                "plot_base"
            ],
            x=float(
                row[
                    "plot_pos0"
                ]
            )
            +
            0.5,
            value=float(
                row[
                    "observed_DeepSHAP_contribution"
                ]
            ),
            width=0.92,
        )


    # Panel title.
    ax_shap.set_title(
        panel[
            "title"
        ],
        fontsize=10.5,
        fontweight="bold",
        pad=7,
    )


    # Genomic locus.
    ax_shap.text(
        0.995,
        0.97,
        item[
            "locus_label"
        ],
        transform=
            ax_shap.transAxes,
        ha="right",
        va="top",
        fontsize=7.7,
    )


    ax_shap.set_ylabel(
        "DeepSHAP\ncontribution",
        fontsize=8.3,
    )


    ax_shap.set_xticks(
        []
    )


    ax_shap.tick_params(
        axis="y",
        labelsize=7.3,
        length=2.5,
        width=0.7,
    )


    ax_shap.spines[
        "top"
    ].set_visible(
        False
    )

    ax_shap.spines[
        "right"
    ].set_visible(
        False
    )

    ax_shap.spines[
        "bottom"
    ].set_visible(
        False
    )


    # ========================================================
    # Lower track: saturation ISM
    # ========================================================

    delta_values = pd.to_numeric(
        mut[
            "delta_logit"
        ]
    ).to_numpy(
        dtype=float
    )


    ism_ymin, ism_ymax = (
        padded_limits(
            delta_values,
            top_extra=0.08,
        )
    )


    ax_ism.set_xlim(
        xmin,
        xmax
    )

    ax_ism.set_ylim(
        ism_ymin,
        ism_ymax
    )


    ax_ism.axvspan(
        seqlet_start0,
        seqlet_end0,
        color="0.75",
        alpha=0.18,
        linewidth=0,
        zorder=0,
    )


    ax_ism.axhline(
        0,
        color="0.35",
        linewidth=0.70,
        linestyle="-",
        zorder=1,
    )


    for alt in "ACGT":

        sub = mut.loc[
            mut[
                "plot_alternative_base"
            ]
            ==
            alt
        ]


        if sub.empty:
            continue


        x = (
            pd.to_numeric(
                sub[
                    "plot_pos0"
                ]
            ).to_numpy(
                dtype=float
            )

            +
            0.5

            +
            ALT_OFFSETS[
                alt
            ]
        )


        y = pd.to_numeric(
            sub[
                "delta_logit"
            ]
        ).to_numpy(
            dtype=float
        )


        ax_ism.scatter(
            x,
            y,
            s=7,
            color=
                BASE_COLORS[
                    alt
                ],
            alpha=0.72,
            linewidths=0,
            rasterized=False,
            zorder=3,
        )


    ax_ism.set_ylabel(
        r"$\Delta$logit"
        "\n(mutant − WT)",
        fontsize=8.3,
    )


    ax_ism.set_xlabel(
        "Position within 500-bp input",
        fontsize=8.3,
    )


    # --------------------------------------------------------
    # Same 50-bp tick logic as the original plot.
    # --------------------------------------------------------

    first_tick = (
        int(
            np.ceil(
                xmin
                /
                50.0
            )
        )
        *
        50
    )


    ticks = np.arange(
        first_tick,
        xmax + 1,
        50,
    )


    ax_ism.set_xticks(
        ticks
    )


    ax_ism.tick_params(
        axis="both",
        labelsize=7.3,
        length=2.5,
        width=0.7,
    )


    ax_ism.spines[
        "top"
    ].set_visible(
        False
    )

    ax_ism.spines[
        "right"
    ].set_visible(
        False
    )


# ============================================================
# Combined final Fig2g
# ============================================================

fig = plt.figure(
    figsize=(
        11.8,
        2.75
    )
)


outer = fig.add_gridspec(
    nrows=1,
    ncols=2,
    wspace=0.17,
)


for column_index, item in enumerate(
    prepared
):

    inner = outer[
        0,
        column_index
    ].subgridspec(
        nrows=2,
        ncols=1,
        height_ratios=[
            1.0,
            0.78,
        ],
        hspace=0.04,
    )


    ax_shap = fig.add_subplot(
        inner[
            0,
            0
        ]
    )


    ax_ism = fig.add_subplot(
        inner[
            1,
            0
        ],
        sharex=
            ax_shap,
    )


    plot_exemplar(
        ax_shap,
        ax_ism,
        item,
    )


# ============================================================
# Shared mutant-nucleotide legend
# ============================================================

legend_handles = [
    Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        markersize=5,
        markerfacecolor=
            BASE_COLORS[
                base
            ],
        markeredgecolor="none",
        label=base,
    )
    for base in "ACGT"
]


fig.legend(
    handles=
        legend_handles,
    labels=
        list(
            "ACGT"
        ),
    title=
        "Mutant nucleotide",
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(
        0.5,
        0.004
    ),
    frameon=False,
    fontsize=8,
    title_fontsize=8,
    handletextpad=0.25,
    columnspacing=0.9,
)


fig.subplots_adjust(
    left=0.070,
    right=0.990,
    top=0.90,
    bottom=0.235,
)


# ============================================================
# Save final combined figure
# ============================================================

FINAL_PDF = (
    OUTDIR
    /
    "Fig2G_final_P6_DOF_CDF_P1_ERF_200bp_ACGT_SHAP_ISM.pdf"
)


FINAL_PNG = (
    OUTDIR
    /
    "Fig2G_final_P6_DOF_CDF_P1_ERF_200bp_ACGT_SHAP_ISM.png"
)


fig.savefig(
    FINAL_PDF,
    bbox_inches="tight",
)


fig.savefig(
    FINAL_PNG,
    dpi=500,
    bbox_inches="tight",
)


plt.close(
    fig
)


# ============================================================
# Individual panels
# ============================================================

for item in prepared:

    panel = item[
        "panel"
    ]

    fig = plt.figure(
        figsize=(
            5.9,
            2.45
        )
    )


    gs = fig.add_gridspec(
        nrows=2,
        ncols=1,
        height_ratios=[
            1.0,
            0.78,
        ],
        hspace=0.04,
    )


    ax_shap = fig.add_subplot(
        gs[
            0,
            0
        ]
    )


    ax_ism = fig.add_subplot(
        gs[
            1,
            0
        ],
        sharex=
            ax_shap,
    )


    plot_exemplar(
        ax_shap,
        ax_ism,
        item,
    )


    fig.subplots_adjust(
        left=0.13,
        right=0.985,
        top=0.88,
        bottom=0.17,
    )


    safe_candidate = (
        panel[
            "candidate"
        ]
        .replace(
            "/",
            "-"
        )
        .replace(
            " ",
            "_"
        )
    )


    individual_pdf = (
        OUTDIR
        /
        (
            f"Fig2G_{safe_candidate}_"
            "200bp_ACGT_SHAP_ISM.pdf"
        )
    )


    fig.savefig(
        individual_pdf,
        bbox_inches="tight",
    )


    plt.close(
        fig
    )


# ============================================================
# Final report
# ============================================================

print()
print("=" * 96)
print("FINAL FIG2G COMPLETE")
print("=" * 96)

print()
print("Final PDF:")
print(FINAL_PDF)

print()
print("Final PNG:")
print(FINAL_PNG)

print()
print("Orientation audit:")
print(ORIENTATION_FILE)

print()
print(
    orientation_audit.to_string(
        index=False
    )
)

print("=" * 96)
