###########################################################################################################
# XGBoost - eXtreme Gradient Boosting
# SHAP (Explainability)
###########################################################################################################

################################################################################
# PACKAGES (install if missing + load)
################################################################################
options(warn = -1)   # Disable warning messages printing
options(scipen = 999) # Avoid scientific notation (show full numbers)

required_pkgs <- c(
  # Core data handling / piping
    "data.table", "dplyr", "tidyr", "purrr", "tibble", "readr",
    "ggplot2", "forcats", "janitor",
    "Matrix",
    "caret",
  
  # I/O
  "readxl", "here",
  
  # Modeling / ML
  "caret", "xgboost", "Matrix",
  "MLmetrics", "ModelMetrics",
  
  # Explainability (SHAP)
  "shapviz", "SHAPforxgboost",
  
  # EDA / plots
  "ggplot2", "gridExtra", "corrplot", "ggforce", "ggcorrplot",
  "RColorBrewer", "viridis", "forcats",
  "skimr", "MVN", "BBmisc",
  
  # Optional / extra (present in the original script)
  "vcd", "ggplotgui", "RhpcBLASctl", "autoTS", "Tmisc",
  
  # Database (loaded in original script)
  "odbc", "RPostgres",
  
  # Decision trees plotting (loaded in original script)
  "rpart.plot"
)

# --- xgboost FIX (caret compatibility) ---
if ("xgboost" %in% rownames(installed.packages())) {
  remove.packages("xgboost", lib = .libPaths()[1])
}

install.packages("xgboost", repos = "https://p3m.dev/cran/2024-12-01")

# Install missing packages (CRAN)
missing_pkgs <- required_pkgs[!required_pkgs %in% rownames(installed.packages())]
if (length(missing_pkgs) > 0) {
  install.packages(missing_pkgs, dependencies = TRUE)
}

# Load packages quietly
suppressPackageStartupMessages({
  lapply(required_pkgs, library, character.only = TRUE)
  library(xgboost)
})

packageVersion("xgboost") #should be 1.7

# SEED
set.seed(999)

################################################################################
# DATASET - Digital Twins
################################################################################
# setwd() tip -> Ctrl+Shift+H in RStudio
digital_twins <- read.csv2("digital_twins.csv", stringsAsFactors = FALSE, sep = ";")

# Descriptive analysis of the dataset features
descriptive_analysis_of_the_features <- skimr::skim_without_charts(digital_twins)
write.csv2(descriptive_analysis_of_the_features, file = "descriptive_analysis_of_the_features.csv")

head(digital_twins) %>%
  kableExtra::kable() %>%
  kableExtra::kable_styling()

glimpse(digital_twins)

# Basic checks
class(digital_twins)
typeof(digital_twins)
dim(digital_twins)
str(digital_twins)
summary(digital_twins)

################################################################################
# DATA EXPLORATION
################################################################################

# Normality test for each variable (Anderson-Darling)
N <- MVN::mvn(data = digital_twins)

N$multivariate_normality

N$univariate_normality

# Correlation matrix among numeric variables
dev.off()

df_numeric <- dplyr::select_if(digital_twins, is.numeric)
data_corr  <- cor(df_numeric)
data_corr
corrplot::corrplot(data_corr, method = "color")

# Additional correlation plot options (as in the original script)
digital_twins %>%
  cor() %>%
  corrplot::corrplot(
    method = "color",
    type = "lower",
    tl.col = "black", tl.srt = 1,
    addCoef.col = "black",
    col.lim = NULL,
    number.cex = 0.6,
    outline = TRUE,
    number.font = 1,
    number.digits = 1,
    col = RColorBrewer::brewer.pal(n = 8, name = "RdYlBu"),
    title = "Correlation matrix"
  )

################################################################################
# REMOVING HIGHLY CORRELATED VARIABLES
################################################################################

# Removing VHC18
digital_twins <- digital_twins %>% dplyr::select(-VHC18)
digital_twins %>% cor() %>% corrplot::corrplot(
  method = "color", type = "lower",
  tl.col = "black", tl.srt = 1,
  addCoef.col = "black",
  number.cex = 0.6,
  outline = TRUE,
  number.font = 1,
  number.digits = 1,
  col = RColorBrewer::brewer.pal(n = 8, name = "RdYlBu")
)

# Removing VAC18
digital_twins <- digital_twins %>% dplyr::select(-VAC18)
digital_twins %>% cor() %>% corrplot::corrplot(
  method = "color", type = "lower",
  tl.col = "black", tl.srt = 1,
  addCoef.col = "black",
  number.cex = 0.6,
  outline = TRUE,
  number.font = 1,
  number.digits = 1,
  col = RColorBrewer::brewer.pal(n = 8, name = "RdYlBu")
)

# Removing VTOTC18
digital_twins <- digital_twins %>% dplyr::select(-VTOTC18)
digital_twins %>% cor() %>% corrplot::corrplot(
  method = "color", type = "lower",
  tl.col = "black", tl.srt = 1,
  addCoef.col = "black",
  number.cex = 0.6,
  outline = TRUE,
  number.font = 1,
  number.digits = 1,
  col = RColorBrewer::brewer.pal(n = 8, name = "RdYlBu")
)

# Removing QREF_T201
digital_twins <- digital_twins %>% dplyr::select(-QREF_T201)
digital_twins %>% cor() %>% corrplot::corrplot(
  method = "color", type = "lower",
  tl.col = "black", tl.srt = 1,
  addCoef.col = "black",
  number.cex = 0.6,
  outline = TRUE,
  number.font = 1,
  number.digits = 1,
  col = RColorBrewer::brewer.pal(n = 8, name = "RdYlBu")
)

# Removing QCOND_T202
digital_twins <- digital_twins %>% dplyr::select(-QCOND_T202)
digital_twins %>% cor() %>% corrplot::corrplot(
  method = "color", type = "lower",
  tl.col = "black", tl.srt = 1,
  addCoef.col = "black",
  number.cex = 0.6,
  outline = TRUE,
  number.font = 1,
  number.digits = 1,
  col = RColorBrewer::brewer.pal(n = 8, name = "RdYlBu"),
  title = "Final correlation matrix"
)

################################################################################
# HISTOGRAMS OF ALL FEATURES (normalized 0–1)
################################################################################

data <- digital_twins[, -1]
data <- BBmisc::normalize(
  data,
  method = "range",
  range = c(0, 1),
  margin = 1L,
  on.constant = "quiet"
)

data <- data %>%
  tidyr::gather(key = "text", value = "value") %>%
  dplyr::mutate(text = gsub("\\.", " ", text))

data %>%
  dplyr::mutate(text = forcats::fct_reorder(text, value)) %>%
  ggplot2::ggplot(ggplot2::aes(x = value, color = text, fill = text)) +
  ggplot2::geom_histogram(alpha = 0.8, binwidth = 0.1) +
  ggplot2::labs(subtitle = "Model input features") +
  viridis::scale_fill_viridis(discrete = TRUE) +
  viridis::scale_color_viridis(discrete = TRUE) +
  ggplot2::theme_minimal() +
  ggplot2::theme(
    axis.text.x = ggplot2::element_blank(),
    legend.position = "none",
    panel.spacing = grid::unit(0.2, "lines"),
    strip.text.x = ggplot2::element_text(size = 8)
  ) +
  ggplot2::xlab("") +
  ggplot2::ylab("Count of instances") +
  ggplot2::facet_wrap(~text)

################################################################################
# TARGET PLOTS (Propylene glycol purity)
################################################################################

# Boxplot of Propylene glycol purity (target feature)
ggplot2::ggplot(digital_twins, ggplot2::aes(x = "", y = PZPROPC18)) +
  ggplot2::geom_boxplot(fill = "indianred", color = "indianred", alpha = 0.9) +
  ggplot2::labs(subtitle = "Target feature", y = "", x = "Propylene glycol purity (%)") +
  ggplot2::theme_bw()

# Histogram of Propylene glycol purity (target feature)
digital_twins %>%
  ggplot2::ggplot(ggplot2::aes(x = PZPROPC18, y = ..density..)) +
  ggplot2::geom_histogram(binwidth = 0.1, fill = "indianred", color = "indianred", alpha = 0.9) +
  ggplot2::geom_density(ggplot2::aes(y = ..density..), color = "orange2") +
  ggplot2::scale_x_reverse() +
  ggplot2::labs(
    x = "Propylene glycol purity (%)",
    y = "Relative frequency",
    title = "Propylene glycol purity histogram"
  ) +
  ggplot2::theme_bw() +
  ggplot2::theme(
    legend.position = "bottom",
    legend.title = ggplot2::element_blank(),
    panel.background = ggplot2::element_blank(),
    panel.grid.minor = ggplot2::element_blank(),
    panel.grid.major.y = ggplot2::element_blank(),
    panel.grid.major.x = ggplot2::element_blank()
  )

################################################################################
# DATA PREPARATION
################################################################################
set.seed(123)

# Split data into train and test sets (70:30)
train_index <- caret::createDataPartition(digital_twins$PZPROPC18, times = 1, p = 0.7, list = FALSE)

train <- digital_twins[train_index, ] %>% glimpse()
val   <- digital_twins[-train_index, ] %>% glimpse()

X <- data.matrix(train[, -1])
train_matrix <- xgboost::xgb.DMatrix(X, label = as.integer(train[, 1]) - 1)

input_y_val <- data.matrix(val)
val_matrix  <- xgboost::xgb.DMatrix(input_y_val, label = as.integer(val[, 1]) - 1)

input_x     <- data.table::data.table(train[, -1])
input_y     <- data.table::data.table((train[, 1]))
input_x_val <- data.table::data.table(val[, -1])

################################################################################
# VISUAL TUNING PARAMETERS USING CARET
# By Jani Pelkola (University of Tampere - Finland)
# https://www.kaggle.com/code/pelkoja/visual-xgboost-tuning-with-caret/report
################################################################################

t0 <- Sys.time()

# What are the adjustable hyperparameters of a model:
caret::modelLookup(model = "xgbTree")

# XGBoost with default hyperparameters:
set.seed(333)

grid_default <- expand.grid(
  nrounds = 100,
  max_depth = 6,
  eta = 0.3,
  gamma = 0,
  colsample_bytree = 1,
  min_child_weight = 1,
  subsample = 1
)

train_control <- caret::trainControl(
  method = "none",
  verboseIter = FALSE,   # no training log
  allowParallel = TRUE   # set FALSE for reproducible results
)

y <- as.numeric(input_y[[1]])
input_x_mat <- as.matrix(input_x)
storage.mode(input_x_mat) <- "double"

xgb_base <- caret::train(
  x = input_x_mat,
  y = y,
  trControl = train_control,
  tuneGrid = grid_default,
  method = "xgbTree",
  metric = "RMSE",
  verbose = FALSE
)


# Step 1 - Number of iterations and learning rate
nrounds <- 1000

tune_grid <- expand.grid(
  nrounds = seq(from = 200, to = nrounds, by = 50),
  eta = c(0.025, 0.05, 0.1, 0.3),
  max_depth = c(2, 3, 4, 5, 6),
  gamma = 0,
  colsample_bytree = 1,
  min_child_weight = 1,
  subsample = 1
)

# CROSS VALIDATION
tune_control <- caret::trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 3,
  verboseIter = FALSE,
  allowParallel = TRUE
)

xgb_tune <- caret::train(
  objective = "reg:squarederror",
  x = input_x,
  y = unlist(input_y),
  trControl = tune_control,
  tuneGrid = tune_grid,
  method = "xgbTree",
  metric = "RMSE",
  verbose = FALSE,
  verbosity = 0
)

# Helper function for plots
tuneplot <- function(x, probs = 0.90) {
  ggplot2::ggplot(x) +
    ggplot2::coord_cartesian(
      ylim = c(min(x$results$RMSE), stats::quantile(x$results$RMSE, probs = probs))
    ) +
    ggplot2::theme_bw()
}

tuneplot(xgb_tune)
xgb_tune$bestTune

# Step 2: Maximum depth and minimum child weight
tune_grid2 <- expand.grid(
  nrounds = seq(from = 50, to = nrounds, by = 50),
  eta = xgb_tune$bestTune$eta,
  max_depth = ifelse(
    xgb_tune$bestTune$max_depth == 2,
    c(xgb_tune$bestTune$max_depth:4),
    xgb_tune$bestTune$max_depth - 1:xgb_tune$bestTune$max_depth + 1
  ),
  gamma = 0,
  colsample_bytree = 1,
  min_child_weight = c(1, 2, 3),
  subsample = 1
)

xgb_tune2 <- caret::train(
  objective = "reg:squarederror",
  x = input_x,
  y = unlist(input_y),
  trControl = tune_control,
  tuneGrid = tune_grid2,
  method = "xgbTree",
  metric = "RMSE",
  verbose = TRUE,
  verbosity = 0
)

tuneplot(xgb_tune2)
xgb_tune2$bestTune

# Step 3: Column and row sampling
tune_grid3 <- expand.grid(
  nrounds = seq(from = 50, to = nrounds, by = 50),
  eta = xgb_tune$bestTune$eta,
  max_depth = xgb_tune2$bestTune$max_depth,
  gamma = 0,
  colsample_bytree = c(0.4, 0.6, 0.8, 1.0),
  min_child_weight = xgb_tune2$bestTune$min_child_weight,
  subsample = c(0.5, 0.75, 1.0)
)

xgb_tune3 <- caret::train(
  objective = "reg:squarederror",
  x = input_x,
  y = unlist(input_y),
  trControl = tune_control,
  tuneGrid = tune_grid3,
  method = "xgbTree",
  metric = "RMSE",
  verbose = TRUE,
  verbosity = 0
)

tuneplot(xgb_tune3, probs = 0.95)
xgb_tune3$bestTune

# Step 4: Gamma
tune_grid4 <- expand.grid(
  nrounds = seq(from = 50, to = nrounds, by = 50),
  eta = xgb_tune$bestTune$eta,
  max_depth = xgb_tune2$bestTune$max_depth,
  gamma = c(0, 0.1, 0.5, 0.7, 0.9, 1.0),
  colsample_bytree = xgb_tune3$bestTune$colsample_bytree,
  min_child_weight = xgb_tune2$bestTune$min_child_weight,
  subsample = xgb_tune3$bestTune$subsample
)

xgb_tune4 <- caret::train(
  objective = "reg:squarederror",
  x = input_x,
  y = unlist(input_y),
  trControl = tune_control,
  tuneGrid = tune_grid4,
  method = "xgbTree",
  metric = "RMSE",
  verbose = TRUE,
  verbosity = 0
)

tuneplot(xgb_tune4)
xgb_tune4$bestTune

# Step 5: Reducing the learning rate
tune_grid5 <- expand.grid(
  nrounds = seq(from = 100, to = 10000, by = 100),
  eta = c(0.01, 0.015, 0.025, 0.05, 0.1),
  max_depth = xgb_tune2$bestTune$max_depth,
  gamma = xgb_tune4$bestTune$gamma,
  colsample_bytree = xgb_tune3$bestTune$colsample_bytree,
  min_child_weight = xgb_tune2$bestTune$min_child_weight,
  subsample = xgb_tune3$bestTune$subsample
)

xgb_tune5 <- caret::train(
  objective = "reg:squarederror",
  x = input_x,
  y = unlist(input_y),
  trControl = tune_control,
  tuneGrid = tune_grid5,
  method = "xgbTree",
  metric = "RMSE",
  verbose = TRUE,
  verbosity = 0
)

tuneplot(xgb_tune5)
xgb_tune5$bestTune

Sys.time() - t0
xgb_tune5$bestTune

################################################################################
# XGBOOST TRAINING (final model)
################################################################################

# Hyperparameter tuning results
param_list <- list(
  objective = "reg:squarederror",
  method = "xgbTree",
  eta = xgb_tune5$bestTune[3],
  max_depth = xgb_tune5$bestTune[2],
  gamma = xgb_tune5$bestTune[4],
  subsample = xgb_tune5$bestTune[7],
  colsample_bytree = xgb_tune5$bestTune[5],
  min_child_weight = xgb_tune5$bestTune[6],
  eval_metric = "error"
)

t0 <- Sys.time()
mod <- xgboost::xgboost(
  data = as.matrix(input_x),
  label = as.matrix(input_y),
  params = param_list,
  nrounds = unlist(xgb_tune5$bestTune[1]), # Number of boosting iterations
  verbose = FALSE,
  nthread = parallel::detectCores() - 2     # CPU threads for parallel processing
)
Sys.time() - t0

mod

################################################################################
# PREDICTION AND MODEL EVALUATION
################################################################################

# In-sample performance
pred_on_sample <- predict(mod, newdata = as.matrix(input_x), reshape = TRUE)
xgb_base_r2_in <- MLmetrics::R2_Score(as.matrix(train[, 1]), pred_on_sample)

# Out-of-sample performance
pred <- predict(mod, newdata = as.matrix(input_x_val), reshape = TRUE)

xgb_rmse <- ModelMetrics::rmse(as.matrix(val[, 1]), pred)
xgb_mae  <- ModelMetrics::mae(as.matrix(val[, 1]), pred)
xgb_r2   <- MLmetrics::R2_Score(as.matrix(val[, 1]), pred)

################################################################################
# SHAPVIZ FOR XGBOOST
################################################################################

X_pred <- data.matrix(train[, -1])
shp <- shapviz::shapviz(mod, X_pred = X_pred)

shapviz::sv_importance(shp, show_numbers = TRUE)
shapviz::sv_importance(shp, kind = "beeswarm")

shapviz::sv_dependence(shp, "VPROPC18")
shapviz::sv_dependence(shp, "TR")
shapviz::sv_dependence(shp, "VOXPC2")
shapviz::sv_dependence(shp, "VAC1")

shapviz::sv_waterfall(shp, row_id = 1) +
  ggplot2::theme(axis.text = ggplot2::element_text(size = 11))

shapviz::sv_force(shp, row_id = 1)

################################################################################
# SHAP FOR XGBOOST
################################################################################

# SHAP values are calculated for each feature in the training set.
# The SHAP values table has the same dimensions as the independent variables table.

# Return SHAP values and ranked features by mean|SHAP|
shap_values <- SHAPforxgboost::shap.values(mod, as.matrix(input_x))
shap_values

# Demonstrate that rowSum matches the model output:
# The sum of SHAP values for each row (plus BIAS, interpreted as intercept)
# equals the model prediction for that row.
shap_data <- data.table::copy(shap_values$shap_score)
shap_data[, BIAS := shap_values$BIAS0]

pred_mod <- predict(mod, as.matrix(input_x), iteration_range = 100)
shap_data[, `:=`(
  rowSum  = round(rowSums(shap_data), 6),
  pred_mod = round(pred_mod, 6)
)]

# Prepare long-format data (Top N features)
shap_long <- SHAPforxgboost::shap.prep(xgb_model = mod, X_train = as.matrix(input_x), top_n = 15)

# Equivalent alternative using precomputed SHAP contributions:
shap_long <- SHAPforxgboost::shap.prep(shap_contrib = shap_values$shap_score, X_train = as.matrix(input_x), top_n = 15)

# SHAP summary plot
SHAPforxgboost::shap.plot.summary(shap_long, x_bound = 0.5, dilute = FALSE)

# Dependence plots: plot SHAP values versus feature values
fig_list <- lapply(names(shap_values$mean_shap_score)[1:4],
                   SHAPforxgboost::shap.plot.dependence, data_long = shap_long)

gridExtra::grid.arrange(grobs = fig_list, ncol = 2, nrow = 2)

# Interaction effects:
# SHAP interaction values separate feature impact into main effects and interaction effects.
# They approximately add up to the dependence context.
# (This step can be slow, because it calculates all feature combinations.)
shap_int <- SHAPforxgboost::shap.prep.interaction(xgb_mod = mod, X_train = as.matrix(input_x))
# Alternative:
# shap_int <- predict(mod, dataX, predinteraction = TRUE)

# SHAP force plot:
# The SHAP force plot stacks SHAP values for each observation,
# showing how the final output is obtained as a sum of contributions.
plot_data <- SHAPforxgboost::shap.prep.stack.data(
  shap_contrib = shap_values$shap_score,
  top_n = 6,
  n_groups = 1
)

# Plot all clusters
SHAPforxgboost::shap.plot.force_plot_bygroup(plot_data)

# Plot a specific cluster/group
SHAPforxgboost::shap.plot.force_plot(plot_data, zoom_in_group = 1)

# Reference / citation
citation("SHAPforxgboost")
