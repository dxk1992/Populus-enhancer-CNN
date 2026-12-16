#!/usr/bin/env Rscript

suppressPackageStartupMessages({
    library(ggplot2)
})

ROOT <- getwd()

setwd(ROOT)

INPUT <- file.path(
    "results/Manuscript_Fig2_audit",
    "123_final_freeze"
)

OUT <- file.path(INPUT, "final_panels")

dir.create(
    OUT,
    recursive = TRUE,
    showWarnings = FALSE
)

read_tsv <- function(f) {

    stopifnot(file.exists(f))

    read.delim(
        f,
        check.names = FALSE,
        stringsAsFactors = FALSE
    )
}

# ============================================================
# Publication theme
# ============================================================

theme_pub <- theme_classic(
    base_size = 10,
    base_family = "sans"
) +
    theme(
        axis.title = element_text(
            size = 10,
            colour = "black"
        ),
        axis.text = element_text(
            size = 9,
            colour = "black"
        ),
        axis.line = element_line(
            linewidth = 0.45
        ),
        axis.ticks = element_line(
            linewidth = 0.45
        ),
        axis.ticks.length = grid::unit(2.5, "pt"),
        legend.position = "none",
        plot.margin = margin(5, 6, 5, 5)
    )

# ============================================================
# Fig. 2B: verified LOCO consensus performance
# ============================================================

perf <- read_tsv(
    file.path(
        INPUT,
        "Fig2B_final_19chr_metrics.tsv"
    )
)

stopifnot(
    nrow(perf) == 19,
    !anyDuplicated(perf$heldout_chr),
    setequal(
        perf$heldout_chr,
        paste0("chr", 1:19)
    ),
    sum(perf$n) == 32647,
    sum(perf$n_positive) == 21818,
    all(is.finite(perf$AUROC)),
    all(is.finite(perf$AUPRC)),
    all(perf$AUROC >= 0 & perf$AUROC <= 1),
    all(perf$AUPRC >= 0 & perf$AUPRC <= 1)
)

long <- rbind(
    data.frame(
        chromosome = perf$heldout_chr,
        Metric = "AUROC",
        Value = perf$AUROC
    ),
    data.frame(
        chromosome = perf$heldout_chr,
        Metric = "AUPRC",
        Value = perf$AUPRC
    )
)

long$Metric <- factor(
    long$Metric,
    levels = c("AUROC", "AUPRC")
)

summ <- do.call(
    rbind,
    lapply(
        levels(long$Metric),
        function(m) {

            v <- long$Value[long$Metric == m]

            data.frame(
                Metric = m,
                Mean = mean(v),
                SD = sd(v),
                N = length(v)
            )
        }
    )
)

summ$Metric <- factor(
    summ$Metric,
    levels = c("AUROC", "AUPRC")
)

print(summ)

stopifnot(
    abs(summ$Mean[1] - 0.883645) < 1e-6,
    abs(summ$Mean[2] - 0.922733) < 1e-6
)

pB <- ggplot() +

    geom_col(
        data = summ,
        aes(
            x = Metric,
            y = Mean,
            fill = Metric
        ),
        width = 0.34,
        colour = "#595959",
        linewidth = 0.35
    ) +

    geom_point(
        data = long,
        aes(
            x = Metric,
            y = Value
        ),
        position = position_jitter(
            width = 0.08,
            height = 0,
            seed = 123
        ),
        size = 1.5,
        colour = "#595959",
        alpha = 0.50
    ) +

    geom_errorbar(
        data = summ,
        aes(
            x = Metric,
            ymin = Mean - SD,
            ymax = Mean + SD
        ),
        width = 0.09,
        linewidth = 0.45
    ) +

    scale_fill_manual(
        values = c(
            AUROC = "#4C879B",
            AUPRC = "#D2A17D"
        )
    ) +

    scale_y_continuous(
        breaks = seq(0, 1, 0.2),
        labels = sprintf(
            "%.1f",
            seq(0, 1, 0.2)
        ),
        expand = expansion(
            mult = c(0, 0.02)
        )
    ) +

    coord_cartesian(
        ylim = c(0, 1.02)
    ) +

    labs(
        x = NULL,
        y = "Model performance"
    ) +

    theme_pub

ggsave(
    file.path(OUT, "Fig2B_final.pdf"),
    pB,
    width = 2.7,
    height = 2.5,
    device = cairo_pdf
)

# ============================================================
# Fig. 2C: region-level consensus percentile
# ============================================================

dat <- read_tsv(
    file.path(
        INPUT,
        "Fig2C_final_region_scores.tsv"
    )
)

manifest <- read_tsv("input/binary_regions.tsv")
manifest <- manifest[manifest$chr %in% paste0("chr", 1:19), ]
stopifnot(
    !anyDuplicated(dat$region_id),
    !anyDuplicated(manifest$region_id),
    setequal(dat$region_id, manifest$region_id),
    all(dat$true_label == manifest$binary_label[match(dat$region_id, manifest$region_id)])
)

dat$Score <- dat$cnn_consensus_percentile_mean

stopifnot(
    all(is.finite(dat$Score)),
    all(dat$Score >= 0 & dat$Score <= 1)
)

dat$Class <- factor(
    ifelse(
        dat$true_label == 1,
        "Enhancer-like",
        "Inactive distal"
    ),
    levels = c(
        "Inactive distal",
        "Enhancer-like"
    )
)

pos <- dat$Score[dat$true_label == 1]
neg <- dat$Score[dat$true_label == 0]

stopifnot(
    abs(median(pos) - 0.642476) < 1e-6,
    abs(median(neg) - 0.199398) < 1e-6
)

test <- wilcox.test(
    pos,
    neg,
    alternative = "greater",
    exact = FALSE
)

print(test)

stopifnot(
    test$p.value < 2.2e-16
)

pC <- ggplot(
    dat,
    aes(
        x = Class,
        y = Score,
        fill = Class
    )
) +

    geom_violin(
        trim = TRUE,
        scale = "width",
        colour = NA,
        width = 0.92
    ) +

    geom_boxplot(
        width = 0.17,
        fill = NA,
        colour = "#333333",
        linewidth = 0.4,
        outlier.shape = NA
    ) +

    annotate(
        "text",
        x = 1.5,
        y = 1.065,
        label = "italic(P) < 2.2 %*% 10^{-16}",
        parse = TRUE,
        size = 3
    ) +

    scale_fill_manual(
        values = c(
            "Inactive distal" = "#ADB2B3",
            "Enhancer-like" = "#D2A17D"
        )
    ) +

    scale_x_discrete(
        labels = c(
            "Inactive distal" = "Inactive\ndistal",
            "Enhancer-like" = "Enhancer-\nlike"
        )
    ) +

    scale_y_continuous(
        breaks = seq(0, 1, 0.25),
        labels = sprintf(
            "%.2f",
            seq(0, 1, 0.25)
        ),
        expand = expansion(
            mult = c(0, 0)
        )
    ) +

    coord_cartesian(
        ylim = c(0, 1.09)
    ) +

    labs(
        x = NULL,
        y = "CNN enhancer-like score"
    ) +

    theme_pub

ggsave(
    file.path(OUT, "Fig2C_final.pdf"),
    pC,
    width = 2.7,
    height = 2.5,
    device = cairo_pdf
)

cat("\n===== FINAL FIG2B-C =====\n")
cat("AUROC:", summ$Mean[1], "\n")
cat("AUPRC:", summ$Mean[2], "\n")
cat("Positive regions:", length(pos), "\n")
cat("Negative regions:", length(neg), "\n")
cat("Positive median:", median(pos), "\n")
cat("Negative median:", median(neg), "\n")
cat("Output:", OUT, "\n")
