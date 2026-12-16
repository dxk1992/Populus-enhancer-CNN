#!/usr/bin/env Rscript

# ============================================================
# Fig.2h FINAL
#
# Global quantitative validation of all 2,659 positive
# TF-MoDISco seqlets.
#
# Left:
#   DeepSHAP contribution
#
# Right:
#   Saturation-ISM sensitivity
#   = mean(abs(mutant_logit - WT_logit))
#
# Dashed vertical lines:
#   pooled median of 2,659 one-to-one matched local
#   background segments.
#
# Matched local background:
#   - same canonical 500-bp window
#   - same 35-bp length
#   - no overlap with any positive TF-MoDISco seqlet
#   - GC matched
#   - unique local segment
#
# IMPORTANT
# ---------
# 1. Boxplots contain positive TF-MoDISco seqlets only.
# 2. Background is represented only by the dashed reference line.
# 3. No outlier points are drawn.
# 4. coord_cartesian() only changes visualization range;
#    no observations are removed from boxplot calculations.
# ============================================================


suppressPackageStartupMessages({
    library(ggplot2)
    library(patchwork)
})


# ============================================================
# Paths
# ============================================================

positive_file <- file.path(
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "26_Fig2H_all_seqlets_DeepSHAP_ISM",
    "Fig2H_all2659_seqlets_DeepSHAP_ISM.tsv"
)


background_file <- file.path(
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "31_Fig2H_matched_local_background",
    "Fig2H_matched_background_2659.tsv"
)


output_dir <- file.path(
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "32_Fig2H_final_matched_background_boxplot"
)


dir.create(
    output_dir,
    recursive = TRUE,
    showWarnings = FALSE
)


pdf_file <- file.path(
    output_dir,
    "Fig2H_final_matched_background_boxplot.pdf"
)


png_file <- file.path(
    output_dir,
    "Fig2H_final_matched_background_boxplot.png"
)


summary_file <- file.path(
    output_dir,
    "Fig2H_final_matched_background_reference.tsv"
)


# ============================================================
# Input checks
# ============================================================

if (!file.exists(positive_file)) {
    stop(
        paste0(
            "Positive seqlet table not found:\n",
            positive_file
        )
    )
}


if (!file.exists(background_file)) {
    stop(
        paste0(
            "Matched background table not found:\n",
            background_file
        )
    )
}


# ============================================================
# Read data
# ============================================================

positive <- read.delim(
    positive_file,
    header = TRUE,
    sep = "\t",
    stringsAsFactors = FALSE,
    check.names = FALSE
)


background <- read.delim(
    background_file,
    header = TRUE,
    sep = "\t",
    stringsAsFactors = FALSE,
    check.names = FALSE
)


# ============================================================
# Required columns
# ============================================================

required_positive <- c(
    "pattern_label",
    "DeepSHAP_sum",
    "ISM_mean_abs_delta_logit"
)


required_background <- c(
    "DeepSHAP_sum",
    "ISM_mean_abs_delta_logit"
)


missing_positive <- setdiff(
    required_positive,
    colnames(positive)
)


missing_background <- setdiff(
    required_background,
    colnames(background)
)


if (length(missing_positive) > 0) {
    stop(
        paste0(
            "Positive table missing columns:\n",
            paste(
                missing_positive,
                collapse = "\n"
            )
        )
    )
}


if (length(missing_background) > 0) {
    stop(
        paste0(
            "Background table missing columns:\n",
            paste(
                missing_background,
                collapse = "\n"
            )
        )
    )
}


# ============================================================
# Basic audits
# ============================================================

if (nrow(positive) != 2659) {
    stop(
        paste0(
            "Expected 2659 positive seqlets, found ",
            nrow(positive)
        )
    )
}


if (nrow(background) != 2659) {
    stop(
        paste0(
            "Expected 2659 matched background segments, found ",
            nrow(background)
        )
    )
}


if (
    any(
        !is.finite(
            positive$DeepSHAP_sum
        )
    )
) {
    stop(
        "Non-finite positive DeepSHAP_sum values detected."
    )
}


if (
    any(
        !is.finite(
            positive$ISM_mean_abs_delta_logit
        )
    )
) {
    stop(
        "Non-finite positive ISM values detected."
    )
}


if (
    any(
        !is.finite(
            background$DeepSHAP_sum
        )
    )
) {
    stop(
        "Non-finite background DeepSHAP_sum values detected."
    )
}


if (
    any(
        !is.finite(
            background$ISM_mean_abs_delta_logit
        )
    )
) {
    stop(
        "Non-finite background ISM values detected."
    )
}


# ============================================================
# Formal ISM name
# ============================================================

positive$ISM_sensitivity <- positive$ISM_mean_abs_delta_logit

background$ISM_sensitivity <- background$ISM_mean_abs_delta_logit


# ============================================================
# Pattern order and annotations
# ============================================================

pattern_levels <- c(
    "P0",
    "P1",
    "P2",
    "P3",
    "P4",
    "P5",
    "P6",
    "P7",
    "P8",
    "P9",
    "P10"
)


annotation_map <- c(
    P0  = "CAMTA/bHLH-like",
    P1  = "ERF-like",
    P2  = "ERF-like",
    P3  = "DOF/BPC-like",
    P4  = "Unresolved",
    P5  = "ERF-like",
    P6  = "DOF/CDF-like",
    P7  = "ERF-like/GC-rich",
    P8  = "ERF-like/GC-rich",
    P9  = "bZIP-like",
    P10 = "Unresolved"
)


expected_support <- c(
    P0  = 494,
    P1  = 441,
    P2  = 413,
    P3  = 234,
    P4  = 231,
    P5  = 206,
    P6  = 112,
    P7  = 131,
    P8  = 100,
    P9  = 164,
    P10 = 133
)


# ============================================================
# Verify pattern support
# ============================================================

observed_support <- table(
    positive$pattern_label
)


for (p in pattern_levels) {

    observed_n <- if (
        p %in% names(observed_support)
    ) {
        as.integer(
            observed_support[[p]]
        )
    } else {
        0L
    }


    if (
        observed_n != expected_support[[p]]
    ) {
        stop(
            paste0(
                p,
                ": expected ",
                expected_support[[p]],
                " seqlets, found ",
                observed_n
            )
        )
    }
}


# ============================================================
# Display labels
#
# Do NOT show n on the y-axis.
# ============================================================

display_labels <- paste0(
    pattern_levels,
    "  ",
    annotation_map[
        pattern_levels
    ]
)


names(display_labels) <- pattern_levels


positive$pattern_display <- display_labels[
    positive$pattern_label
]


# Reverse levels so P0 is displayed at the top.
positive$pattern_display <- factor(
    positive$pattern_display,
    levels = rev(
        display_labels[
            pattern_levels
        ]
    )
)


# ============================================================
# Matched local background reference medians
# ============================================================

background_deepshap_median <- median(
    background$DeepSHAP_sum,
    na.rm = TRUE
)


background_ism_median <- median(
    background$ISM_sensitivity,
    na.rm = TRUE
)


# Positive pooled medians are reported only for audit.
# They are NOT plotted as reference lines.

positive_deepshap_median <- median(
    positive$DeepSHAP_sum,
    na.rm = TRUE
)


positive_ism_median <- median(
    positive$ISM_sensitivity,
    na.rm = TRUE
)


# ============================================================
# Display ranges
#
# Central 95% of POSITIVE seqlets remains the main display
# range, but ensure matched-background median is visible.
# ============================================================

deep_positive_range <- quantile(
    positive$DeepSHAP_sum,
    probs = c(
        0.025,
        0.975
    ),
    na.rm = TRUE,
    names = FALSE
)


ism_positive_range <- quantile(
    positive$ISM_sensitivity,
    probs = c(
        0.025,
        0.975
    ),
    na.rm = TRUE,
    names = FALSE
)


deep_span <- diff(
    deep_positive_range
)


ism_span <- diff(
    ism_positive_range
)


deep_display_min <- min(
    deep_positive_range[1],
    background_deepshap_median -
        0.04 * deep_span
)


deep_display_max <- deep_positive_range[2]


ism_display_min <- min(
    ism_positive_range[1],
    background_ism_median -
        0.04 * ism_span
)


ism_display_max <- ism_positive_range[2]


deep_display_range <- c(
    deep_display_min,
    deep_display_max
)


ism_display_range <- c(
    ism_display_min,
    ism_display_max
)


# ============================================================
# Colours
#
# Low-saturation Nature-like palette.
# ============================================================

deep_fill <- "#AFC3D8"

deep_line <- "#557A9E"


ism_fill <- "#D5BEA7"

ism_line <- "#906D4F"


background_line_colour <- "#6F6F6F"


# ============================================================
# Common theme
# ============================================================

theme_fig2h <- theme_classic(
    base_size = 10
) +
    theme(

        text = element_text(
            family = "sans",
            colour = "#202020"
        ),

        axis.text = element_text(
            size = 9,
            colour = "#202020"
        ),

        axis.title = element_text(
            size = 10,
            colour = "#202020"
        ),

        axis.title.y = element_blank(),

        axis.line = element_line(
            linewidth = 0.35,
            colour = "#333333"
        ),

        axis.ticks = element_line(
            linewidth = 0.30,
            colour = "#333333"
        ),

        axis.ticks.length = unit(
            2.2,
            "pt"
        ),

        plot.title = element_text(
            size = 11,
            face = "bold",
            hjust = 0
        ),

        plot.margin = margin(
            t = 5,
            r = 7,
            b = 5,
            l = 5
        )
    )


# ============================================================
# DeepSHAP panel
# ============================================================

p_deep <- ggplot(
    positive,
    aes(
        x = DeepSHAP_sum,
        y = pattern_display
    )
) +

    geom_boxplot(
        width = 0.48,

        fill = deep_fill,
        colour = deep_line,

        linewidth = 0.45,

        # Do not draw outlier points.
        # The observations are still used in the boxplot.
        outlier.shape = NA
    ) +

    geom_vline(
        xintercept = background_deepshap_median,

        colour = background_line_colour,

        linewidth = 0.50,

        linetype = "dashed"
    ) +

    coord_cartesian(
        xlim = deep_display_range
    ) +

    labs(
        title = "DeepSHAP contribution",
        x = "DeepSHAP contribution"
    ) +

    theme_fig2h


# ============================================================
# Saturation-ISM panel
# ============================================================

p_ism <- ggplot(
    positive,
    aes(
        x = ISM_sensitivity,
        y = pattern_display
    )
) +

    geom_boxplot(
        width = 0.48,

        fill = ism_fill,
        colour = ism_line,

        linewidth = 0.45,

        # No outlier points.
        outlier.shape = NA
    ) +

    geom_vline(
        xintercept = background_ism_median,

        colour = background_line_colour,

        linewidth = 0.50,

        linetype = "dashed"
    ) +

    coord_cartesian(
        xlim = ism_display_range
    ) +

    labs(
        title = "Saturation-ISM sensitivity",

        x = "Mean absolute ISM logit change"
    ) +

    theme_fig2h +

    theme(
        # Pattern labels appear only once, on the left panel.
        axis.text.y = element_blank(),

        axis.ticks.y = element_blank(),

        axis.line.y = element_blank()
    )


# ============================================================
# Assemble
# ============================================================

final_plot <- (
    p_deep |
    p_ism
) +

    plot_layout(
        widths = c(
            1.12,
            1
        )
    )


# ============================================================
# Save reference summary
# ============================================================

reference_summary <- data.frame(

    metric = c(
        "DeepSHAP contribution",
        "Saturation-ISM sensitivity"
    ),

    positive_seqlet_n = c(
        nrow(positive),
        nrow(positive)
    ),

    matched_background_n = c(
        nrow(background),
        nrow(background)
    ),

    positive_median = c(
        positive_deepshap_median,
        positive_ism_median
    ),

    matched_background_median = c(
        background_deepshap_median,
        background_ism_median
    ),

    stringsAsFactors = FALSE
)


write.table(
    reference_summary,
    file = summary_file,
    sep = "\t",
    quote = FALSE,
    row.names = FALSE
)


# ============================================================
# Save plots
# ============================================================

ggsave(
    filename = pdf_file,

    plot = final_plot,

    width = 8.0,
    height = 4.2,

    units = "in",

    bg = "white"
)


ggsave(
    filename = png_file,

    plot = final_plot,

    width = 8.0,
    height = 4.2,

    units = "in",

    dpi = 600,

    bg = "white"
)


# ============================================================
# Console report
# ============================================================

cat("\n")
cat("============================================================\n")
cat("FIG2H FINAL MATCHED-BACKGROUND BOXPLOT\n")
cat("============================================================\n\n")


cat(
    "Positive TF-MoDISco seqlets: ",
    nrow(positive),
    "\n",
    sep = ""
)


cat(
    "Matched local background segments: ",
    nrow(background),
    "\n\n",
    sep = ""
)


cat(
    "DeepSHAP:\n"
)


cat(
    "  Positive median            = ",
    format(
        positive_deepshap_median,
        digits = 8
    ),
    "\n",
    sep = ""
)


cat(
    "  Matched-background median  = ",
    format(
        background_deepshap_median,
        digits = 8
    ),
    "\n\n",
    sep = ""
)


cat(
    "Saturation-ISM sensitivity:\n"
)


cat(
    "  Positive median            = ",
    format(
        positive_ism_median,
        digits = 8
    ),
    "\n",
    sep = ""
)


cat(
    "  Matched-background median  = ",
    format(
        background_ism_median,
        digits = 8
    ),
    "\n\n",
    sep = ""
)


cat(
    "DeepSHAP display range:\n  ",
    paste(
        format(
            deep_display_range,
            digits = 7
        ),
        collapse = " to "
    ),
    "\n\n",
    sep = ""
)


cat(
    "ISM display range:\n  ",
    paste(
        format(
            ism_display_range,
            digits = 7
        ),
        collapse = " to "
    ),
    "\n\n",
    sep = ""
)


cat(
    "Dashed lines = pooled median of matched local background.\n"
)


cat(
    "No positive pooled-median lines are plotted.\n"
)


cat(
    "No outlier points are plotted.\n\n"
)


cat(
    "PDF:\n",
    pdf_file,
    "\n\n",
    sep = ""
)


cat(
    "PNG:\n",
    png_file,
    "\n\n",
    sep = ""
)


cat(
    "Reference summary:\n",
    summary_file,
    "\n\n",
    sep = ""
)


cat("DONE.\n")
