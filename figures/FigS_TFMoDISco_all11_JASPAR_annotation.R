#!/usr/bin/env Rscript


# ============================================================
# Supplementary Figure
# Complete canonical-full TF-MoDISco predictive patterns
# and JASPAR2026 CORE Plants annotation
#
# Input:
#   11 canonical-full de novo PWMs
#   formal Tomtom annotation summary
#   JASPAR2026 CORE Plants MEME database
#
# Output:
#   Complete P0-P10 supplementary motif panel
# ============================================================


suppressPackageStartupMessages({
  library(ggplot2)
  library(ggseqlogo)
  library(patchwork)
  library(grid)
})


# ============================================================
# Paths
# ============================================================

pwm_dir <- paste0(
  "results/",
  "deep_learning_sequence_grammar/",
  "Fig2_10seed_consensus_interpretation/",
  "11_canonical_pattern_export/",
  "pattern_pwm"
)


annotation_file <- paste0(
  "results/",
  "deep_learning_sequence_grammar/",
  "Fig2_10seed_consensus_interpretation/",
  "12_canonical_JASPAR2026_Tomtom_annotation/",
  "summary/",
  "canonical_P0_P10_JASPAR2026_annotation_summary.tsv"
)


jaspar_meme <- paste0(
  "input/motif/",
  "JASPAR2026_CORE_plants_non-redundant_pfms_meme.txt"
)


outdir <- paste0(
  "results/",
  "deep_learning_sequence_grammar/",
  "Fig2_10seed_consensus_interpretation/",
  "Supplementary_motif_results"
)


dir.create(
  outdir,
  recursive = TRUE,
  showWarnings = FALSE
)


pdf_out <- file.path(
  outdir,
  "FigS_complete_canonical_TFMoDISco_JASPAR_annotation.pdf"
)


png_out <- file.path(
  outdir,
  "FigS_complete_canonical_TFMoDISco_JASPAR_annotation.png"
)


table_out <- file.path(
  outdir,
  "TableS_canonical_TFMoDISco_JASPAR_annotation.tsv"
)


# ============================================================
# Input QC
# ============================================================

if (!file.exists(annotation_file)) {
  stop(
    paste0(
      "Missing annotation file: ",
      annotation_file
    )
  )
}


if (!file.exists(jaspar_meme)) {
  stop(
    paste0(
      "Missing JASPAR MEME file: ",
      jaspar_meme
    )
  )
}


# ============================================================
# Read annotation
# ============================================================

anno <- read.delim(
  annotation_file,
  sep = "\t",
  header = TRUE,
  check.names = FALSE,
  stringsAsFactors = FALSE
)


required_cols <- c(
  "motif_id",
  "pattern",
  "seqlet_support",
  "de_novo_consensus",
  "annotation_status",
  "n_significant_hits_q_lt_0p05",
  "best_JASPAR_ID",
  "best_JASPAR_name",
  "best_qvalue",
  "best_pvalue",
  "best_Evalue",
  "best_overlap",
  "best_orientation",
  "best_target_consensus"
)


missing_cols <- setdiff(
  required_cols,
  colnames(anno)
)


if (length(missing_cols) > 0) {
  stop(
    paste(
      "Missing columns:",
      paste(
        missing_cols,
        collapse = ", "
      )
    )
  )
}


# ============================================================
# Sort P0-P10 numerically
# ============================================================

anno$pattern_number <- as.integer(
  sub(
    "^pattern_",
    "",
    anno$pattern
  )
)


anno <- anno[
  order(
    anno$pattern_number
  ),
  ,
  drop = FALSE
]


if (nrow(anno) != 11) {
  stop(
    paste0(
      "Expected 11 canonical patterns; found ",
      nrow(anno)
    )
  )
}


if (!identical(
  anno$pattern_number,
  0:10
)) {
  stop(
    "Canonical patterns are not exactly P0-P10."
  )
}


# ============================================================
# Read de novo PWM
#
# Stored:
#   position x A/C/G/T
#
# Returned:
#   A/C/G/T x position
# ============================================================

read_denovo_pwm <- function(pattern_number) {

  file <- file.path(
    pwm_dir,
    paste0(
      "canonical_full__pattern_",
      pattern_number,
      ".tsv"
    )
  )


  if (!file.exists(file)) {
    stop(
      paste0(
        "Missing de novo PWM: ",
        file
      )
    )
  }


  x <- read.delim(
    file,
    sep = "\t",
    header = TRUE,
    check.names = FALSE,
    stringsAsFactors = FALSE
  )


  required <- c(
    "A",
    "C",
    "G",
    "T"
  )


  if (!all(required %in% colnames(x))) {
    stop(
      paste0(
        "A/C/G/T columns absent in: ",
        file
      )
    )
  }


  pwm <- as.matrix(
    x[
      ,
      required,
      drop = FALSE
    ]
  )


  storage.mode(pwm) <- "numeric"


  rs <- rowSums(pwm)


  good <- (
    is.finite(rs)
    &
    rs > 0
  )


  pwm[
    good,
  ] <- (
    pwm[
      good,
      ,
      drop = FALSE
    ]
    /
    rs[
      good
    ]
  )


  pwm[
    !good,
  ] <- 0.25


  pwm <- t(pwm)


  rownames(pwm) <- required


  return(pwm)
}


# ============================================================
# Read JASPAR PWM from MEME
# ============================================================

read_meme_motif <- function(
  meme_file,
  target_id
) {

  lines <- readLines(
    meme_file,
    warn = FALSE
  )


  motif_line <- grep(
    paste0(
      "^MOTIF[[:space:]]+",
      target_id,
      "([[:space:]]|$)"
    ),
    lines
  )


  if (length(motif_line) != 1) {
    stop(
      paste0(
        "Expected exactly one entry for ",
        target_id,
        "; found ",
        length(motif_line)
      )
    )
  }


  matrix_headers <- grep(
    "^letter-probability matrix:",
    lines
  )


  matrix_headers <- matrix_headers[
    matrix_headers > motif_line
  ]


  if (length(matrix_headers) == 0) {
    stop(
      paste0(
        "No matrix found for ",
        target_id
      )
    )
  }


  header_line <- matrix_headers[1]

  header <- lines[header_line]


  width_text <- regmatches(
    header,
    regexpr(
      "w=[[:space:]]*[0-9]+",
      header
    )
  )


  if (length(width_text) == 0) {
    stop(
      paste0(
        "Could not parse width for ",
        target_id
      )
    )
  }


  width <- as.integer(
    gsub(
      "[^0-9]",
      "",
      width_text
    )
  )


  matrix_lines <- lines[
    seq(
      header_line + 1,
      header_line + width
    )
  ]


  values <- lapply(
    matrix_lines,
    function(line) {

      z <- scan(
        text = line,
        quiet = TRUE
      )


      if (length(z) != 4) {
        stop(
          paste0(
            "Malformed MEME row for ",
            target_id,
            ": ",
            line
          )
        )
      }


      z
    }
  )


  pwm <- do.call(
    rbind,
    values
  )


  colnames(pwm) <- c(
    "A",
    "C",
    "G",
    "T"
  )


  pwm <- t(pwm)


  rownames(pwm) <- c(
    "A",
    "C",
    "G",
    "T"
  )


  return(pwm)
}


# ============================================================
# Reverse-complement PWM
# ============================================================

reverse_complement_pwm <- function(pwm) {

  rc <- pwm[
    c(
      "T",
      "G",
      "C",
      "A"
    ),
    ncol(pwm):1,
    drop = FALSE
  ]


  rownames(rc) <- c(
    "A",
    "C",
    "G",
    "T"
  )


  return(rc)
}


# ============================================================
# Load all de novo PWMs
# ============================================================

denovo_pwms <- list()


for (i in seq_len(nrow(anno))) {

  pattern <- anno$pattern[i]

  denovo_pwms[[pattern]] <- read_denovo_pwm(
    anno$pattern_number[i]
  )
}


# ============================================================
# Load matched JASPAR PWMs
# ============================================================

jaspar_pwms <- list()


for (i in seq_len(nrow(anno))) {

  pattern <- anno$pattern[i]


  if (anno$annotation_status[i] != "matched") {

    jaspar_pwms[[pattern]] <- NULL

    next
  }


  pwm <- read_meme_motif(
    jaspar_meme,
    anno$best_JASPAR_ID[i]
  )


  if (anno$best_orientation[i] == "-") {

    pwm <- reverse_complement_pwm(
      pwm
    )
  }


  jaspar_pwms[[pattern]] <- pwm
}


# ============================================================
# Logo
# ============================================================

make_logo <- function(pwm) {

  ggseqlogo(
    pwm,
    method = "bits"
  ) +

    theme_void() +

    theme(
      plot.margin = margin(
        0,
        1,
        0,
        1
      )
    )
}


# ============================================================
# Blank unresolved motif
# ============================================================

make_blank_motif <- function() {

  ggplot() +

    annotate(
      "text",
      x = 0.5,
      y = 0.5,
      label = "\u2014",
      size = 5.5,
      colour = "#444444"
    ) +

    xlim(
      0,
      1
    ) +

    ylim(
      0,
      1
    ) +

    theme_void()
}


# ============================================================
# Horizontal arrow
# ============================================================

make_arrow <- function() {

  ggplot() +

    annotate(
      "segment",
      x = 0.1,
      xend = 0.82,
      y = 0.5,
      yend = 0.5,
      linewidth = 0.45,
      colour = "#555555",
      arrow = arrow(
        type = "closed",
        length = unit(
          0.055,
          "inches"
        )
      )
    ) +

    xlim(
      0,
      1
    ) +

    ylim(
      0,
      1
    ) +

    theme_void()
}


# ============================================================
# Pattern ID
# ============================================================

make_pattern_label <- function(
  pattern_number,
  support
) {

  ggplot() +

    annotate(
      "text",
      x = 0,
      y = 0.65,
      hjust = 0,
      label = paste0(
        "P",
        pattern_number
      ),
      fontface = "bold",
      size = 3.6
    ) +

    annotate(
      "text",
      x = 0,
      y = 0.28,
      hjust = 0,
      label = paste0(
        "n=",
        support
      ),
      size = 2.6,
      colour = "#555555"
    ) +

    xlim(
      0,
      1
    ) +

    ylim(
      0,
      1
    ) +

    theme_void()
}


# ============================================================
# Right-side annotation
# ============================================================

make_annotation_text <- function(
  matched,
  jaspar_id,
  jaspar_name,
  qvalue,
  n_hits
) {

  if (matched) {

    label <- paste0(
      jaspar_id,
      "\n",
      jaspar_name,
      "\n",
      "q=",
      format(
        qvalue,
        scientific = TRUE,
        digits = 2
      ),
      "\n",
      n_hits,
      " significant hit",
      ifelse(
        n_hits == 1,
        "",
        "s"
      )
    )

  } else {

    label <- paste0(
      "Unresolved",
      "\n",
      "q > 0.05"
    )
  }


  ggplot() +

    annotate(
      "text",
      x = 0,
      y = 0.5,
      hjust = 0,
      label = label,
      size = 2.7,
      lineheight = 1.08,
      colour = "#222222"
    ) +

    xlim(
      0,
      1
    ) +

    ylim(
      0,
      1
    ) +

    theme_void()
}


# ============================================================
# Build one pattern row
# ============================================================

make_pattern_row <- function(i) {

  pattern <- anno$pattern[i]

  matched <- (
    anno$annotation_status[i]
    ==
    "matched"
  )


  p_label <- make_pattern_label(
    pattern_number = anno$pattern_number[i],
    support = anno$seqlet_support[i]
  )


  p_denovo <- make_logo(
    denovo_pwms[[pattern]]
  )


  p_arrow <- make_arrow()


  if (matched) {

    p_known <- make_logo(
      jaspar_pwms[[pattern]]
    )

  } else {

    p_known <- make_blank_motif()
  }


  p_text <- make_annotation_text(

    matched = matched,

    jaspar_id = anno$best_JASPAR_ID[i],

    jaspar_name = anno$best_JASPAR_name[i],

    qvalue = anno$best_qvalue[i],

    n_hits =
      anno$n_significant_hits_q_lt_0p05[i]
  )


  row <- (
    p_label |
    p_denovo |
    p_arrow |
    p_known |
    p_text
  ) +

    plot_layout(
      widths = c(
        0.45,
        2.4,
        0.28,
        1.35,
        1.35
      )
    )


  return(row)
}


# ============================================================
# Build all 11 rows
# ============================================================

all_rows <- lapply(
  seq_len(
    nrow(anno)
  ),
  make_pattern_row
)


# ============================================================
# Headers
# ============================================================

make_header <- function(text) {

  ggplot() +

    annotate(
      "text",
      x = 0.5,
      y = 0.5,
      label = text,
      fontface = "bold",
      size = 3.2
    ) +

    xlim(
      0,
      1
    ) +

    ylim(
      0,
      1
    ) +

    theme_void()
}


header <- (
  make_header("") |
  make_header("De novo TF-MoDISco pattern") |
  make_header("") |
  make_header("Best JASPAR2026 match") |
  make_header("Tomtom annotation")
) +

  plot_layout(
    widths = c(
      0.45,
      2.4,
      0.28,
      1.35,
      1.35
    )
  )


# ============================================================
# Split into two columns:
#
# left  = P0-P5
# right = P6-P10
# ============================================================

left_panel <- (
  header /
  all_rows[[1]] /
  all_rows[[2]] /
  all_rows[[3]] /
  all_rows[[4]] /
  all_rows[[5]] /
  all_rows[[6]]
) +

  plot_layout(
    heights = c(
      0.30,
      rep(
        1,
        6
      )
    )
  )


right_panel <- (
  header /
  all_rows[[7]] /
  all_rows[[8]] /
  all_rows[[9]] /
  all_rows[[10]] /
  all_rows[[11]] /
  plot_spacer()
) +

  plot_layout(
    heights = c(
      0.30,
      rep(
        1,
        6
      )
    )
  )


# ============================================================
# Final supplementary figure
# ============================================================

final_plot <- (
  left_panel |
  right_panel
) +

  plot_layout(
    widths = c(
      1,
      1
    )
  ) +

  plot_annotation(

    title =
      "Complete canonical TF-MoDISco predictive pattern repertoire",

    subtitle =
      paste0(
        "Tomtom annotation against JASPAR 2026 CORE Plants; ",
        "q < 0.05 considered significant"
      ),

    theme = theme(

      plot.title = element_text(
        size = 13,
        face = "bold",
        hjust = 0
      ),

      plot.subtitle = element_text(
        size = 9,
        colour = "#555555",
        hjust = 0
      ),

      plot.margin = margin(
        5,
        5,
        5,
        5
      )
    )
  )


# ============================================================
# Save figure
# ============================================================

ggsave(
  filename = pdf_out,
  plot = final_plot,
  width = 14.5,
  height = 9.2,
  units = "in",
  device = cairo_pdf
)


ggsave(
  filename = png_out,
  plot = final_plot,
  width = 14.5,
  height = 9.2,
  units = "in",
  dpi = 400,
  bg = "white"
)


# ============================================================
# Publication-ready compact supplementary table
# ============================================================

supp_table <- anno[
  ,
  c(
    "pattern_number",
    "seqlet_support",
    "de_novo_consensus",
    "annotation_status",
    "n_significant_hits_q_lt_0p05",
    "best_JASPAR_ID",
    "best_JASPAR_name",
    "best_qvalue",
    "best_overlap",
    "best_orientation"
  )
]


colnames(supp_table) <- c(
  "pattern",
  "seqlet_support",
  "de_novo_consensus",
  "annotation_status",
  "n_significant_JASPAR_hits_q_lt_0.05",
  "best_JASPAR_ID",
  "best_JASPAR_name",
  "best_Tomtom_qvalue",
  "best_overlap_bp",
  "best_orientation"
)


supp_table$pattern <- paste0(
  "P",
  supp_table$pattern
)


write.table(
  supp_table,
  table_out,
  sep = "\t",
  quote = FALSE,
  row.names = FALSE
)


# ============================================================
# Console
# ============================================================

cat(
  "\n",
  paste(rep("=", 88), collapse = ""),
  "\n",
  sep = ""
)


cat(
  "COMPLETE CANONICAL MOTIF SUPPLEMENT COMPLETE\n"
)


cat(
  paste(rep("=", 88), collapse = ""),
  "\n\n",
  sep = ""
)


cat(
  "Patterns: ",
  nrow(anno),
  "\n",
  sep = ""
)


cat(
  "Matched: ",
  sum(
    anno$annotation_status ==
      "matched"
  ),
  "\n",
  sep = ""
)


cat(
  "Unresolved: ",
  sum(
    anno$annotation_status ==
      "unresolved"
  ),
  "\n\n",
  sep = ""
)


cat(
  "PDF:\n",
  pdf_out,
  "\n\n",
  sep = ""
)


cat(
  "PNG:\n",
  png_out,
  "\n\n",
  sep = ""
)


cat(
  "Supplementary table:\n",
  table_out,
  "\n",
  sep = ""
)
