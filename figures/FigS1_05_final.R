#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(patchwork)
})

setwd(
  getwd()
)

# ============================================================
# 1. Configuration
# ============================================================

OUT <- "results/Supplementary_Figures/FigS1_CNN"

PERM <- file.path(
  OUT,
  "04_shuffled_10seed_LOCO"
)

COL_AUROC <- "#4E8BA0"
COL_AUPRC <- "#D39D75"

COL_TRUE <- "#4E8BA0"
COL_SHUFFLED <- "#D48B91"

# ============================================================
# 2. Input
# ============================================================

loco <- fread(
  file.path(
    OUT,
    "FigS1AB_LOCO_190_model_performance.tsv"
  )
)

control <- fread(
  file.path(
    PERM,
    "06_replicate_level_performance.tsv"
  )
)

stopifnot(
  nrow(loco) == 190,
  nrow(control) == 20,
  all(control$N_chromosomes == 19),
  all(
    control[, .N, by = Label_type]$N == 10
  ),
  all(
    loco[, .N, by = Chromosome]$N == 10
  ),
  uniqueN(loco$Seed) == 10
)

loco[
  ,
  Chromosome := factor(
    Chromosome,
    levels = paste0("chr", 1:19)
  )
]

control[
  ,
  Label_type := factor(
    Label_type,
    levels = c(
      "True labels",
      "Shuffled labels"
    )
  )
]

# ============================================================
# 3. Summary
# ============================================================

s <- loco[
  ,
  .(
    AUROC_mean = mean(AUROC),
    AUROC_sd = sd(AUROC),
    AUPRC_mean = mean(AUPRC),
    AUPRC_sd = sd(AUPRC),
    N_seeds = .N
  ),
  by = Chromosome
]

setorder(s, Chromosome)

fwrite(
  s,
  file.path(
    OUT,
    "FigS1_final_AB_source.tsv"
  ),
  sep = "\t"
)

fwrite(
  control,
  file.path(
    OUT,
    "FigS1_final_C_source.tsv"
  ),
  sep = "\t"
)

# ============================================================
# 4. Theme
# ============================================================

theme_pub <- function() {

  theme_classic(
    base_size = 10
  ) +
    theme(
      text = element_text(
        family = "sans",
        colour = "black"
      ),
      axis.title = element_text(
        size = 11
      ),
      axis.text = element_text(
        size = 10,
        colour = "black"
      ),
      axis.line = element_line(
        linewidth = 0.45
      ),
      axis.ticks = element_line(
        linewidth = 0.4
      ),
      axis.ticks.length = grid::unit(
        1.5, "mm"
      ),
      legend.title = element_blank(),
      legend.text = element_text(
        size = 9
      ),
      plot.tag = element_text(
        face = "bold",
        size = 14
      ),
      plot.margin = margin(
        5, 5, 5, 5
      )
    )
}

# ============================================================
# 5. A/B — Mean ± SD
# ============================================================

make_bar <- function(metric, colour, tag) {

  d <- copy(s)

  d[, Mean := get(paste0(metric, "_mean"))]
  d[, SD := get(paste0(metric, "_sd"))]

  ggplot(
    d,
    aes(
      Chromosome,
      Mean
    )
  ) +

    geom_col(
      width = 0.70,
      fill = colour,
      colour = "#333333",
      linewidth = 0.3
    ) +

    geom_errorbar(
      aes(
        ymin = Mean - SD,
        ymax = Mean + SD
      ),
      width = 0.23,
      linewidth = 0.45
    ) +

    scale_x_discrete(
      labels = function(x) {
        sub("^chr", "", x)
      }
    ) +

    scale_y_continuous(
      breaks = seq(0, 1, 0.2),
      expand = expansion(
        mult = c(0, 0)
      )
    ) +

    coord_cartesian(
      ylim = c(0, 1.03)
    ) +

    labs(
      x = "Held-out chromosome",
      y = metric,
      tag = tag
    ) +

    theme_pub()
}

pA <- make_bar(
  "AUROC",
  COL_AUROC,
  "A"
)

pB <- make_bar(
  "AUPRC",
  COL_AUPRC,
  "B"
)

# ============================================================
# 6. C — Complete LOCO replicates
# ============================================================

baseline <- mean(
  control[
    Label_type == "True labels",
    Prevalence
  ]
)

pC <- ggplot(
  control,
  aes(
    AUROC,
    AUPRC,
    colour = Label_type
  )
) +

  geom_vline(
    xintercept = 0.5,
    linetype = "dashed",
    colour = "grey65",
    linewidth = 0.4
  ) +

  geom_hline(
    yintercept = baseline,
    linetype = "dotted",
    colour = "grey65",
    linewidth = 0.4
  ) +

  geom_point(
    size = 2.8,
    alpha = 0.75
  ) +

  scale_colour_manual(
    values = c(
      "True labels" = COL_TRUE,
      "Shuffled labels" = COL_SHUFFLED
    )
  ) +

  scale_x_continuous(
    breaks = seq(0, 1, 0.25),
    labels = function(x) {
      sprintf("%.2f", x)
    },
    expand = expansion(mult = 0)
  ) +

  scale_y_continuous(
    breaks = seq(0, 1, 0.25),
    labels = function(x) {
      sprintf("%.2f", x)
    },
    expand = expansion(mult = 0)
  ) +

  coord_fixed(
    ratio = 1,
    xlim = c(0, 1.03),
    ylim = c(0, 1.03)
  ) +

  labs(
    x = "AUROC",
    y = "AUPRC",
    tag = "C"
  ) +

  theme_pub() +

  theme(
    legend.position = c(0.035, 0.97),
    legend.justification = c(0, 1),
    legend.background = element_blank(),
    legend.key = element_blank(),
    legend.key.height = grid::unit(
      3.5, "mm"
    )
  )

# ============================================================
# 7. Assemble
# ============================================================

p_final <- (
  (pA / pB) | pC
) +
  plot_layout(
    widths = c(2.15, 1)
  )

# ============================================================
# 8. Export
# ============================================================

save_figure <- function(
    plot, name, width, height
) {

  ggsave(
    file.path(
      OUT,
      paste0(name, ".pdf")
    ),
    plot = plot,
    width = width,
    height = height,
    units = "mm",
    device = cairo_pdf
  )

  ggsave(
    file.path(
      OUT,
      paste0(name, ".png")
    ),
    plot = plot,
    width = width,
    height = height,
    units = "mm",
    dpi = 600,
    bg = "white"
  )
}

save_figure(
  pA,
  "FigS1A_final",
  160, 62
)

save_figure(
  pB,
  "FigS1B_final",
  160, 62
)

save_figure(
  pC,
  "FigS1C_final",
  90, 90
)

save_figure(
  p_final,
  "FigS1_final",
  240, 130
)

cat("\n===== FINAL FIG. S1C SUMMARY =====\n")

print(
  control[
    ,
    .(
      N = .N,
      AUROC_mean = mean(AUROC),
      AUROC_sd = sd(AUROC),
      AUPRC_mean = mean(AUPRC),
      AUPRC_sd = sd(AUPRC)
    ),
    by = Label_type
  ]
)

cat("\n[PASS] Final Fig. S1 exported\n")
