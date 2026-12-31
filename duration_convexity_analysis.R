library(tidyverse)
library(caret)
library(xgboost)
library(Metrics)

# Optional: uncomment if Java 8+ & h2o are installed
# library(h2o)

df <- read.csv("data/bond_portfolio_data.csv")

features <- c("CouponRate", "YearsToMaturity", "YieldToMaturity")
target_col <- "ModifiedDuration"

set.seed(42)
train_idx <- createDataPartition(df[[target_col]], p = 0.8, list = FALSE)
train_df <- df[train_idx, ]
test_df  <- df[-train_idx, ]

# 1. GBM Model (caret)
gbm_ctrl <- trainControl(method = "cv", number = 5)
gbm_model <- train(
  ModifiedDuration ~ CouponRate + YearsToMaturity + YieldToMaturity,
  data = train_df,
  method = "gbm",
  trControl = gbm_ctrl,
  verbose = FALSE
)
gbm_pred <- predict(gbm_model, newdata = test_df)
cat(sprintf("GBM RMSE (ModDur): %.4f\n", rmse(test_df$ModifiedDuration, gbm_pred)))

# 2. XGBoost Model (Convexity)
train_x <- as.matrix(train_df[, features])
test_x  <- as.matrix(test_df[, features])

xgb_conv <- xgboost(
  data = train_x,
  label = train_df$Convexity,
  max_depth = 4,
  eta = 0.1,
  nrounds = 100,
  verbose = 0
)
xgb_pred_conv <- predict(xgb_conv, test_x)
cat(sprintf("XGBoost RMSE (Convexity): %.4f\n", rmse(test_df$Convexity, xgb_pred_conv)))

# 3. Export sensitivity results table for Power BI
rate_changes <- seq(-0.02, 0.02, by = 0.0025)
base_dur <- mean(df$ModifiedDuration)
base_conv <- mean(df$Convexity)

results <- data.frame(
  RateChange = rate_changes,
  AdjDuration = pmax(0, base_dur - base_conv * rate_changes),
  AdjConvexity = base_conv * exp(-5 * rate_changes)
)
write.csv(results, "data/sensitivity_results.csv", row.names = FALSE)
cat("Saved: data/sensitivity_results.csv\n")