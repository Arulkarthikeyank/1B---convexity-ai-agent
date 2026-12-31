library(ggplot2)

results <- read.csv("data/sensitivity_results.csv")
mc_df   <- read.csv("data/mc_simulated_output.csv")

# 1. Duration & Convexity Sensitivity Chart
p1 <- ggplot(results, aes(x = RateChange)) +
  geom_line(aes(y = AdjDuration, color = "Duration"), linewidth = 1.2) +
  geom_line(aes(y = AdjConvexity / 10, color = "Convexity/10"), linewidth = 1.2) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  scale_x_continuous(labels = scales::percent) +
  labs(
    title = "Duration & Convexity Sensitivity to Interest Rate Changes",
    x = "Yield Change",
    y = "Adjusted Metric",
    color = "Risk Measure"
  ) +
  theme_minimal(base_size = 13)

ggsave("outputs/12_r_sensitivity_chart.png", p1, width = 9, height = 5, dpi = 150)

# 2. VaR Histogram
var95 <- quantile(mc_df$PnL_Total_INR, 0.05)
p2 <- ggplot(mc_df, aes(x = PnL_Total_INR / 1e5)) +
  geom_histogram(bins = 40, fill = "#2b6cb0", color = "white", alpha = 0.8) +
  geom_vline(xintercept = var95 / 1e5, color = "red", linetype = "dashed", linewidth = 1) +
  labs(
    title = "Monte Carlo P&L Distribution (R / ggplot2)",
    x = "P&L (INR Lakhs)",
    y = "Frequency"
  ) +
  theme_minimal(base_size = 13)

ggsave("outputs/13_r_var_histogram.png", p2, width = 9, height = 5, dpi = 150)
cat("Saved: outputs/12_r_sensitivity_chart.png, outputs/13_r_var_histogram.png\n")