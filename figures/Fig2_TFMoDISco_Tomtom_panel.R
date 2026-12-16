#!/usr/bin/env Rscript


# ============================================================
# Fig2
# Representative TF-MoDISco patterns + JASPAR2026 annotation
#
# REAL DATA:
#   canonical-full TF-MoDISco PWMs
#   JASPAR2026 CORE Plants PWMs
#   formal Tomtom annotation results
#
# Representative patterns:
#   P0 -> CAMTA5
#   P6 -> DOF3.6
#   P9 -> bZIP59
#   P4 -> unresolved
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


jaspar_meme <- paste0(
  "input/motif/",
  "JASPAR2026_CORE_plants_non-redundant_pfms_meme.txt"
)


annotation_file <- paste0(
  "results/",
  "deep_learning_sequence_grammar/",
  "Fig2_10seed_consensus_interpretation/",
  "12_canonical_JASPAR2026_Tomtom_annotation/",
  "summary/",
  "canonical_P0_P10_JASPAR2026_annotation_summary.tsv"
)


outdir <- paste0(
  "results/",
  "deep_learning_sequence_grammar/",
  "Fig2_10seed_consensus_interpretation/",
  "Fig2_figure_design"
)


dir.create(
  outdir,
  recursive = TRUE,
  showWarnings = FALSE
)


pdf_out <- file.path(
  outdir,
  "Fig2_TFMoDISco_Tomtom_representative_patterns.pdf"
)


png_out <- file.path(
  outdir,
  "Fig2_TFMoDISco_Tomtom_representative_patterns.png"
)


# ============================================================
# Representative patterns
# ============================================================

selected_patterns <- c(
  "pattern_0",
  "pattern_6",
  "pattern_9",
  "pattern_4"
)


pattern_labels <- c(
  "pattern_0" = "P0",
  "pattern_6" = "P6",
  "pattern_9" = "P9",
  "pattern_4" = "P4"
)


annotation_labels <- c(
  "pattern_0" = "CAMTA/bHLH-like",
  "pattern_6" = "DOF/CDF-like",
  "pattern_9" = "bZIP-like",
  "pattern_4" = "Unresolved"
)


# ============================================================
# Input checks
# ============================================================

if (!file.exists(annotation_file)) {
  stop(
    paste0(
      "Annotation file not found: ",
      annotation_file
    )
  )
}


if (!file.exists(jaspar_meme)) {
  stop(
    paste0(
      "JASPAR MEME file not found: ",
      jaspar_meme
    )
  )
}


# ============================================================
# Read formal Tomtom annotation
# ============================================================

anno <- read.delim(
  annotation_file,
  sep = "\t",
  header = TRUE,
  check.names = FALSE,
  stringsAsFactors = FALSE
)


required_anno <- c(
  "pattern",
  "seqlet_support",
  "annotation_status",
  "best_JASPAR_ID",
  "best_JASPAR_name",
  "best_qvalue",
  "best_orientation"
)


missing_anno <- setdiff(
  required_anno,
  colnames(anno)
)


if (length(missing_anno) > 0) {
  stop(
    paste(
      "Missing annotation columns:",
      paste(
        missing_anno,
        collapse = ", "
      )
    )
  )
}


anno <- anno[
  match(
    selected_patterns,
    anno$pattern
  ),
  ,
  drop = FALSE
]


if (any(is.na(anno$pattern))) {
  stop(
    "Could not find all selected patterns in annotation table."
  )
}


# ============================================================
# Read canonical TF-MoDISco PWM
#
# Input TSV:
#   position x A/C/G/T
#
# ggseqlogo:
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
        "Missing A/C/G/T columns in ",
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


  # Normalize positions if needed.
  rs <- rowSums(pwm)

  valid <- is.finite(rs) & rs > 0

  pwm[
    valid,
  ] <- (
    pwm[
      valid,
      ,
      drop = FALSE
    ]
    /
    rs[
      valid
    ]
  )


  pwm[
    !valid,
  ] <- 0.25


  pwm <- t(pwm)

  rownames(pwm) <- required


  return(pwm)
}


# ============================================================
# Read one motif from a MEME-format database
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
        "Expected one MEME motif for ",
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
        "No probability matrix after motif ",
        target_id
      )
    )
  }


  header_line <- matrix_headers[1]

  header <- lines[header_line]


  width_match <- regmatches(
    header,
    regexpr(
      "w=[[:space:]]*[0-9]+",
      header
    )
  )


  if (length(width_match) == 0) {
    stop(
      paste0(
        "Could not parse motif width for ",
        target_id
      )
    )
  }


  width <- as.integer(
    gsub(
      "[^0-9]",
      "",
      width_match
    )
  )


  matrix_lines <- lines[
    seq(
      header_line + 1,
      header_line + width
    )
  ]


  matrix_values <- lapply(
    matrix_lines,
    function(line) {

      values <- scan(
        text = line,
        quiet = TRUE
      )


      if (length(values) != 4) {
        stop(
          paste0(
            "Unexpected matrix row for ",
            target_id,
            ": ",
            line
          )
        )
      }


      values
    }
  )


  pwm <- do.call(
    rbind,
    matrix_values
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
# Reverse-complement a PWM
#
# Input/output:
#   A/C/G/T x position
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
# Load REAL de novo PWMs
# ============================================================

denovo_pwms <- list()


for (pattern in selected_patterns) {

  pattern_number <- sub(
    "^pattern_",
    "",
    pattern
  )


  denovo_pwms[[pattern]] <- read_denovo_pwm(
    pattern_number
  )
}


# ============================================================
# Load REAL JASPAR PWMs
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


  # Display target motif in the orientation selected by Tomtom.
  if (anno$best_orientation[i] == "-") {

    pwm <- reverse_complement_pwm(
      pwm
    )
  }


  jaspar_pwms[[pattern]] <- pwm
}


# ============================================================
# Logo theme
# ============================================================

logo_theme <- theme_void() +

  theme(
    plot.margin = margin(
      1,
      2,
      1,
      2
    )
  )


# ============================================================
# Logo
#
# method = bits:
# suppresses visually uninformative flanks
# while retaining the original PWM.
# ============================================================

make_logo <- function(pwm) {

  ggseqlogo(
    pwm,
    method = "bits"
  ) +

    logo_theme
}


# ============================================================
# Unresolved target
# ============================================================

make_unresolved <- function() {

  ggplot() +

    annotate(
      "text",
      x = 0.5,
      y = 0.5,
      label = "\u2014",
      size = 7,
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
# Arrow between de novo and JASPAR motif
# ============================================================

make_arrow <- function() {

  ggplot() +

    annotate(
      "segment",
      x = 0.12,
      xend = 0.82,
      y = 0.5,
      yend = 0.5,
      linewidth = 0.55,
      colour = "#555555",
      arrow = arrow(
        length = unit(
          0.07,
          "inches"
        ),
        type = "closed"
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
# Pattern label
# ============================================================

make_pattern_label <- function(
  pattern,
  support
) {

  label <- unname(
    pattern_labels[
      pattern
    ]
  )


  ggplot() +

    annotate(
      "text",
      x = 0,
      y = 0.65,
      hjust = 0,
      label = label,
      size = 4.2,
      fontface = "bold",
      colour = "#222222"
    ) +

    annotate(
      "text",
      x = 0,
      y = 0.30,
      hjust = 0,
      label = paste0(
        "n = ",
        support
      ),
      size = 3.0,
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
# JASPAR ID / TF name
# ============================================================

make_jaspar_label <- function(
  jaspar_id,
  jaspar_name,
  matched
) {

  label <- if (matched) {

    paste0(
      jaspar_id,
      " (",
      jaspar_name,
      ")"
    )

  } else {

    ""
  }


  ggplot() +

    annotate(
      "text",
      x = 0.5,
      y = 0.5,
      label = label,
      size = 2.9,
      hjust = 0.5,
      colour = "#333333"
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
# Annotation text
# ============================================================

make_annotation_label <- function(
  pattern,
  qvalue,
  matched
) {

  main_label <- unname(
    annotation_labels[
      pattern
    ]
  )


  if (matched) {

    q_text <- format(
      qvalue,
      scientific = TRUE,
      digits = 2
    )


    label <- paste0(
      main_label,
      "\n",
      "q = ",
      q_text
    )

  } else {

    label <- paste0(
      main_label,
      "\n",
      "q > 0.05"
    )
  }


  ggplot() +

    annotate(
      "text",
      x = 0.5,
      y = 0.5,
      label = label,
      size = 3.15,
      lineheight = 1.15,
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
# Build the four rows
# ============================================================

rows <- list()


for (i in seq_len(nrow(anno))) {

  pattern <- anno$pattern[i]

  matched <- (
    anno$annotation_status[i]
    ==
    "matched"
  )


  p_pattern_label <- make_pattern_label(
    pattern = pattern,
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

    p_known <- make_unresolved()
  }


  p_known_label <- make_jaspar_label(
    jaspar_id = anno$best_JASPAR_ID[i],
    jaspar_name = anno$best_JASPAR_name[i],
    matched = matched
  )


  p_annotation <- make_annotation_label(
    pattern = pattern,
    qvalue = anno$best_qvalue[i],
    matched = matched
  )


  known_block <- (
    p_known_label /
    p_known
  ) +

    plot_layout(
      heights = c(
        0.25,
        0.75
      )
    )


  row_plot <- (
    p_pattern_label |
    p_denovo |
    p_arrow |
    known_block |
    p_annotation
  ) +

    plot_layout(
      widths = c(
        0.55,
        2.45,
        0.35,
        1.65,
        1.35
      )
    )


  rows[[pattern]] <- row_plot
}


# ============================================================
# Header function
# ============================================================

make_header <- function(text) {

  ggplot() +

    annotate(
      "text",
      x = 0.5,
      y = 0.5,
      label = text,
      size = 3.6,
      fontface = "bold",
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
# Column headers
# ============================================================

header <- (
  make_header("") |
  make_header("De novo predictive pattern") |
  make_header("") |
  make_header("Best matching JASPAR motif") |
  make_header("Annotation")
) +

  plot_layout(
    widths = c(
      0.55,
      2.45,
      0.35,
      1.65,
      1.35
    )
  )


# ============================================================
# Assemble figure
# ============================================================

final_plot <- (
  header /
  rows[["pattern_0"]] /
  rows[["pattern_6"]] /
  rows[["pattern_9"]] /
  rows[["pattern_4"]]
) +

  plot_layout(
    heights = c(
      0.28,
      1,
      1,
      1,
      1
    )
  )


# ============================================================
# Title
# ============================================================

final_plot <- final_plot +

  plot_annotation(

    title =
      "TF-MoDISco predictive patterns and known-motif annotation",

    subtitle =
      "Tomtom against JASPAR 2026 CORE Plants",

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
# Save
# ============================================================

ggsave(
  filename = pdf_out,
  plot = final_plot,
  width = 9.2,
  height = 5.5,
  units = "in",
  device = cairo_pdf
)


ggsave(
  filename = png_out,
  plot = final_plot,
  width = 9.2,
  height = 5.5,
  units = "in",
  dpi = 500,
  bg = "white"
)


# ============================================================
# Console output
# ============================================================

cat(
  "\n",
  paste(rep("=", 80), collapse = ""),
  "\n",
  sep = ""
)


cat(
  "FIG2 TF-MoDISco / Tomtom PANEL COMPLETE\n"
)


cat(
  paste(rep("=", 80), collapse = ""),
  "\n\n",
  sep = ""
)


cat(
  "Representative patterns:\n"
)


for (i in seq_len(nrow(anno))) {

  cat(
    pattern_labels[
      anno$pattern[i]
    ],
    "\t",
    "support=",
    anno$seqlet_support[i],
    "\t",
    "status=",
    anno$annotation_status[i],
    "\t",
    "best=",
    anno$best_JASPAR_name[i],
    "\t",
    "q=",
    anno$best_qvalue[i],
    "\n",
    sep = ""
  )
}


cat(
  "\nPDF:\n",
  pdf_out,
  "\n",
  sep = ""
)


cat(
  "\nPNG:\n",
  png_out,
  "\n",
  sep = ""
)
