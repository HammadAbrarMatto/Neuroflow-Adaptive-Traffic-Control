# r_analysis/neuroflow_analysis.R
# ============================================================
# NeuroFlow -- statistical analysis and charts in R
#
# Reads the files the Python side writes:
#   results/test_results_v2.json               (python evaluate.py)
#   results/neuroflow_v2_best_training_log.csv (python train.py)
# and produces, in results/r_analysis/:
#   r_summary_table.csv      mean wait, travel time, queue, % vs fixed timer
#   r_significance.csv       paired t-test + Wilcoxon test, NeuroFlow vs each controller
#   r_report.txt             the same in plain words
#   r_1_avg_wait.png         bar chart: average wait per controller
#   r_2_per_scenario.png     box plot: wait in each of the 15 test scenarios
#   r_3_training_curve.png   training: wait per episode + validation checks
#   r_4_rush_hour.png        rush hour: 1x / 2x / 3x traffic
#   r_5_learning_trend.png   linear regression of training wait on episode
#
# Run from the project folder:
#   Rscript r_analysis/neuroflow_analysis.R
#   Rscript r_analysis/neuroflow_analysis.R <test json> <training log csv>
# Needs R (r-project.org) and the packages jsonlite + ggplot2; they are
# installed automatically on first run if missing.
# ============================================================

for (pkg in c("jsonlite", "ggplot2")) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
}
suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
})

args <- commandArgs(trailingOnly = TRUE)
json_path <- if (length(args) >= 1) args[1] else "results/test_results_v2.json"
log_path  <- if (length(args) >= 2) args[2] else "results/neuroflow_v2_best_training_log.csv"
out_dir   <- "results/r_analysis"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

if (!file.exists(json_path)) stop("Not found: ", json_path, "  -> run  python evaluate.py  first")

# ---------- colours: NeuroFlow highlighted, everything else grey ----------
ACCENT <- "#2a78d6"
GREY   <- "#a9a6a0"
INK    <- "#2b2b2b"
theme_nf <- theme_minimal(base_size = 12) +
  theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", colour = INK),
        plot.subtitle = element_text(colour = "#5f5f5f"),
        axis.text = element_text(colour = INK),
        plot.background = element_rect(fill = "white", colour = NA),
        panel.background = element_rect(fill = "white", colour = NA))

# ---------- 1. load the held-out test results ----------
res <- fromJSON(json_path, simplifyVector = TRUE)
rush <- res[["_rush_hour"]]
res[["_rush_hour"]] <- NULL
controllers <- names(res)
FINAL <- "NeuroFlow + ambulance priority"
FIXED <- "Fixed timer (42 s)"

summary_df <- do.call(rbind, lapply(controllers, function(n) {
  a <- res[[n]]$all
  data.frame(controller = n,
             avg_wait_s = a$avg_wait_s,
             avg_travel_s = a$avg_travel_s,
             avg_queue = a$avg_halting,
             ambulance_wait_s = a$ambulance_wait_s,
             stringsAsFactors = FALSE)
}))
fixed_wait <- summary_df$avg_wait_s[summary_df$controller == FIXED]
summary_df$less_wait_vs_fixed_pct <- round((fixed_wait - summary_df$avg_wait_s) / fixed_wait * 100, 1)
summary_df <- summary_df[order(summary_df$avg_wait_s), ]
write.csv(summary_df, file.path(out_dir, "r_summary_table.csv"), row.names = FALSE)

# per-scenario waits in long format (15 held-out scenarios x controllers)
per <- do.call(rbind, lapply(controllers, function(n) {
  w <- res[[n]]$per_scenario_wait
  data.frame(controller = n, scenario = seq_along(w), wait = w, stringsAsFactors = FALSE)
}))

# ---------- 2. significance: NeuroFlow vs every other controller ----------
# The same 15 scenarios are run by every controller, so the tests are paired.
nf <- res[[FINAL]]$per_scenario_wait
sig <- do.call(rbind, lapply(setdiff(controllers, c(FINAL, "NeuroFlow (DQN)")), function(n) {
  other <- res[[n]]$per_scenario_wait
  t  <- t.test(nf, other, paired = TRUE)
  wx <- suppressWarnings(wilcox.test(nf, other, paired = TRUE, exact = FALSE))
  imp <- (other - nf) / other * 100
  ci <- t.test(imp)$conf.int
  data.frame(compared_with = n,
             mean_wait_difference_s = round(mean(nf - other), 2),
             mean_improvement_pct = round(mean(imp), 1),
             improvement_95ci_low = round(ci[1], 1),
             improvement_95ci_high = round(ci[2], 1),
             neuroflow_better_in = sum(nf < other),
             scenarios = length(nf),
             paired_t_p = signif(t$p.value, 3),
             wilcoxon_p = signif(wx$p.value, 3),
             stringsAsFactors = FALSE)
}))
write.csv(sig, file.path(out_dir, "r_significance.csv"), row.names = FALSE)

# ---------- 3. charts ----------
order_levels <- rev(summary_df$controller)      # best at the top of the bar chart
summary_df$controller <- factor(summary_df$controller, levels = order_levels)
summary_df$is_nf <- grepl("^NeuroFlow", summary_df$controller)

p1 <- ggplot(summary_df, aes(x = avg_wait_s, y = controller, fill = is_nf)) +
  geom_col(width = 0.62) +
  geom_text(aes(label = ifelse(as.character(controller) == FIXED,
                               sprintf("%.1f s", avg_wait_s),
                               sprintf("%.1f s  (%.0f%% less)", avg_wait_s, less_wait_vs_fixed_pct))),
            hjust = -0.08, size = 3.6, colour = INK) +
  scale_fill_manual(values = c(`TRUE` = ACCENT, `FALSE` = GREY), guide = "none") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.45))) +
  labs(title = sprintf("NeuroFlow cuts waiting by %.0f%% vs the fixed timer",
                       summary_df$less_wait_vs_fixed_pct[summary_df$controller == FINAL]),
       subtitle = "Average waiting time per vehicle, 15 held-out test scenarios",
       x = "Average waiting time per vehicle (s)", y = NULL) +
  theme_nf
ggsave(file.path(out_dir, "r_1_avg_wait.png"), p1, width = 9, height = 4.5, dpi = 150, bg = "white")

per$controller <- factor(per$controller, levels = order_levels)
per$is_nf <- grepl("^NeuroFlow", per$controller)
p2 <- ggplot(per, aes(x = wait, y = controller, fill = is_nf)) +
  geom_boxplot(width = 0.55, outlier.shape = NA, colour = "#5f5f5f", alpha = 0.55) +
  geom_point(aes(colour = is_nf), position = position_jitter(height = 0.12, seed = 1), size = 1.8) +
  scale_fill_manual(values = c(`TRUE` = ACCENT, `FALSE` = GREY), guide = "none") +
  scale_colour_manual(values = c(`TRUE` = ACCENT, `FALSE` = "#6d6a64"), guide = "none") +
  labs(title = "Every test scenario, every controller",
       subtitle = "Each dot is one of the 15 held-out scenarios; box = middle 50%",
       x = "Average waiting time per vehicle (s)", y = NULL) +
  theme_nf + theme(panel.grid.major.x = element_line(colour = "#e6e3de"))
ggsave(file.path(out_dir, "r_2_per_scenario.png"), p2, width = 9, height = 4.5, dpi = 150, bg = "white")

if (!is.null(rush)) {
  levels_x <- c("1x", "2x", "3x")
  rush_df <- do.call(rbind, lapply(c(FIXED, "Actuated (hand-tuned rule)", FINAL), function(n) {
    data.frame(controller = n, traffic = levels_x,
               wait = c(res[[n]]$all$avg_wait_s, rush[["x2.0"]][[n]]$avg_wait_s, rush[["x3.0"]][[n]]$avg_wait_s))
  }))
  rush_df$controller <- factor(rush_df$controller, levels = c(FIXED, "Actuated (hand-tuned rule)", FINAL))
  p4 <- ggplot(rush_df, aes(x = traffic, y = wait, fill = controller)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.72) +
    geom_text(aes(label = sprintf("%.1f", wait)), position = position_dodge(width = 0.8),
              vjust = -0.4, size = 3.3, colour = INK) +
    scale_fill_manual(values = c("#cfccc6", "#8d8a84", ACCENT), name = NULL) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
    labs(title = "Rush hour: NeuroFlow stays ahead at 2x and 3x traffic",
         subtitle = "Average waiting time per vehicle; 3x is beyond anything seen in training",
         x = "Traffic volume", y = "Average wait (s)") +
    theme_nf + theme(panel.grid.major.y = element_line(colour = "#e6e3de"),
                     panel.grid.major.x = element_blank(), legend.position = "top")
  ggsave(file.path(out_dir, "r_4_rush_hour.png"), p4, width = 8, height = 4.8, dpi = 150, bg = "white")
}

has_log <- file.exists(log_path)
if (has_log) {
  lg <- read.csv(log_path)
  lg$smooth <- stats::filter(lg$train_avg_wait_s, rep(1 / 10, 10), sides = 1)
  val <- lg[!is.na(lg$val_avg_wait_s), ]
  p3 <- ggplot(lg, aes(x = episode)) +
    geom_line(aes(y = train_avg_wait_s), colour = GREY, linewidth = 0.5) +
    geom_line(aes(y = smooth), colour = INK, linewidth = 1, na.rm = TRUE) +
    geom_point(data = val, aes(y = val_avg_wait_s), colour = ACCENT, size = 2.2) +
    labs(title = "Training: waiting time falls as the agent learns",
         subtitle = "Grey: each training episode (random traffic, 0.7-2x)  |  black: 10-episode average  |  blue: validation checks",
         x = "Training episode", y = "Average wait (s)") +
    theme_nf + theme(panel.grid.major.y = element_line(colour = "#e6e3de"))
  ggsave(file.path(out_dir, "r_3_training_curve.png"), p3, width = 9, height = 4.5, dpi = 150, bg = "white")

  # simple linear model: does training wait fall with episode after exploration ends?
  explore_end <- ceiling(0.3 * max(lg$episode))
  late <- lg[lg$episode > explore_end, ]
  fit_all <- lm(train_avg_wait_s ~ episode, data = lg)
  fit_late <- lm(train_avg_wait_s ~ episode, data = late)
  late$fit <- predict(fit_late, newdata = late)
  p5 <- ggplot(lg, aes(x = episode, y = train_avg_wait_s)) +
    geom_point(aes(colour = episode > explore_end), size = 1.6) +
    geom_line(data = late, aes(y = fit), colour = ACCENT, linewidth = 1.2) +
    scale_colour_manual(values = c(`TRUE` = "#6d6a64", `FALSE` = "#cfccc6"), guide = "none") +
    geom_vline(xintercept = explore_end, linetype = "dashed", colour = "#8d8a84") +
    annotate("text", x = explore_end, y = max(lg$train_avg_wait_s), label = " exploration ends",
             hjust = 0, vjust = 1, size = 3.3, colour = "#5f5f5f") +
    labs(title = "Linear regression of training waiting time (after exploration)",
         subtitle = sprintf("lm(wait ~ episode), episodes %d-%d: slope %.4f s per episode, p = %.2g, R-squared = %.2f",
                            explore_end + 1, max(lg$episode), coef(fit_late)[2],
                            summary(fit_late)$coefficients[2, 4], summary(fit_late)$r.squared),
         x = "Training episode", y = "Average wait (s)") +
    theme_nf + theme(panel.grid.major.y = element_line(colour = "#e6e3de"))
  ggsave(file.path(out_dir, "r_5_learning_trend.png"), p5, width = 9, height = 4.5, dpi = 150, bg = "white")
}

# ---------- 4. plain-language report ----------
nf_row <- summary_df[summary_df$controller == FINAL, ]
lines <- c(
  "NeuroFlow - R analysis of the held-out test",
  "============================================",
  sprintf("Test file: %s", json_path),
  "",
  "Average waiting time per vehicle (15 unseen scenarios):",
  sprintf("  %-34s %6.2f s   %5.1f%% less than fixed timer",
          as.character(summary_df$controller), summary_df$avg_wait_s, summary_df$less_wait_vs_fixed_pct),
  "",
  "NeuroFlow vs each controller (paired tests over the 15 scenarios):",
  sprintf("  vs %-30s %5.1f%% less wait (95%% CI %5.1f to %5.1f), better in %d/%d, t-test p = %.2g, Wilcoxon p = %.2g",
          sig$compared_with, sig$mean_improvement_pct, sig$improvement_95ci_low, sig$improvement_95ci_high,
          sig$neuroflow_better_in, sig$scenarios, sig$paired_t_p, sig$wilcoxon_p),
  "",
  "Reading the p-values: below 0.05 means the difference is very unlikely to be chance."
)
if (has_log) {
  lines <- c(lines, "",
             sprintf("Training: %d episodes; mean wait first 10 episodes %.2f s, last 10 episodes %.2f s.",
                     nrow(lg), mean(head(lg$train_avg_wait_s, 10)), mean(tail(lg$train_avg_wait_s, 10))),
             sprintf("Linear trend after exploration (episode > %d): %.4f s per episode (p = %.2g).",
                     explore_end, coef(fit_late)[2], summary(fit_late)$coefficients[2, 4]))
}
writeLines(lines, file.path(out_dir, "r_report.txt"))
cat(paste(lines, collapse = "\n"), "\n\nCharts and tables written to", out_dir, "\n")
