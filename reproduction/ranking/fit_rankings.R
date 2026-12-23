script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
module <- dirname(normalizePath(sub("^--file=", "", script_arg[[1]]), mustWork = TRUE))
source(file.path(module, "observed_hits.R"), local = TRUE)
shared_data <- file.path(dirname(module), "data")
input <- file.path(module, "data")
output <- file.path(module, "generated")
dir.create(output, showWarnings = FALSE)
args <- commandArgs(TRUE)
if (length(args) > 1L) stop("Usage: Rscript fit_rankings.R [graf_holdout_predictions.csv.gz]")
graf_file <- if (length(args) == 1L) args[[1L]] else file.path(input, "graf_holdout_predictions.csv.gz")

datasets <- c("cifar10", "cifar100", "svhn")
seeds <- c(11L, 22L, 33L, 44L, 55L)
repetitions <- 100L
subsets <- read.csv(file.path(input, "training_subsets_30.csv"))
features <- read.csv(file.path(shared_data, "architecture_features.csv"))
measured <- read.csv(file.path(shared_data, "cnn_test_accuracy_by_seed.csv"))
graf <- read.csv(graf_file)
stopifnot(nrow(graf) == 3L * 54L * repetitions * length(seeds),
          !anyDuplicated(graf[c("dataset", "repetition", "cnn_seed", "architecture_id")]),
          setequal(graf$cnn_seed, seeds), setequal(graf$repetition, seq_len(repetitions)),
          nrow(features) == 648L, nrow(measured) == 3240L, nrow(subsets) == 30L * repetitions,
          !anyDuplicated(features[c("dataset", "architecture_id")]),
          !anyDuplicated(measured[c("dataset", "architecture_id", "seed")]))
features$observed_hits <- observed_hits(features, measured, seeds)

design <- function(features, degree_center) {
  # Both topology regressions use the same four terms and training-set center.
  x <- log10(features$avg_degree) - degree_center
  topological <- cbind(log_degree = x,
                       entropy = features$normalized_degree_entropy,
                       assortativity = features$assortativity_coefficient,
                       log_degree_squared = x^2)
  categorical <- matrix(1, nrow(features), 1L)
  for (layer in 1:3) {
    kernel <- features[[paste0("kernel", layer)]]
    groups <- features[[paste0("groups", layer)]]
    categorical <- cbind(categorical, as.numeric(kernel == 5L),
                         as.numeric(groups == 2L), as.numeric(groups == 4L))
  }
  list(topology_three = cbind(1, topological),
       kernels_groups = categorical,
       kernels_groups_topology = cbind(categorical, topological))
}

for (dataset_id in datasets) {
  development <- features[features$dataset == dataset_id & features$split == "development", ]
  holdout <- features[features$dataset == dataset_id & features$split == "holdout", ]
  holdout <- holdout[order(holdout$architecture_id, method = "radix"), ]
  stopifnot(nrow(development) == 162L, nrow(holdout) == 54L)

  observations <- measured[measured$dataset == dataset_id & measured$split == "development", ]
  outcomes <- vapply(seeds, function(seed) {
    labels <- observations[observations$seed == seed, ]
    100 * labels$test_acc[match(development$architecture_id, labels$architecture_id)]
  }, numeric(nrow(development)))
  stopifnot(all(is.finite(outcomes)), max(abs(rowMeans(outcomes) - development$accuracy_pct)) < 1e-8)

  columns <- list(observed = holdout$accuracy_pct, observed_hits = holdout$observed_hits,
                  NASGraph = holdout$nasgraph_average_degree,
                  NASWOT = holdout$naswot, SNIP = holdout$snip, GraSP = holdout$grasp,
                  SynFlow = holdout$synflow)
  for (repetition in seq_len(repetitions)) {
    draw <- subsets[subsets$repetition == repetition, ]
    draw <- draw[order(draw$position), ]
    selection <- match(draw$architecture_id, development$architecture_id)
    stopifnot(length(selection) == 30L, !anyNA(selection), !anyDuplicated(selection))
    training <- development[selection, ]
    degree_center <- mean(log10(training$avg_degree))
    design_train <- design(training, degree_center)
    design_test <- design(holdout, degree_center)
    for (model in names(design_train)) {
      fit <- lm.fit(design_train[[model]], outcomes[selection, , drop = FALSE], tol = 1e-10)
      stopifnot(fit$rank == ncol(design_train[[model]]))
      prediction <- design_test[[model]] %*% fit$coefficients
      fit_ids <- (repetition - 1L) * length(seeds) + seq_along(seeds)
      for (j in seq_along(fit_ids)) columns[[paste0(model, "_", fit_ids[j])]] <- prediction[, j]
    }
  }

  graf_here <- graf[graf$dataset == dataset_id, ]
  graf_fits <- split(graf_here, list(graf_here$repetition, graf_here$cnn_seed), drop = TRUE)
  stopifnot(length(graf_fits) == repetitions * length(seeds))
  for (fit_id in seq_along(graf_fits)) {
    prediction <- graf_fits[[fit_id]]
    order_ids <- match(holdout$architecture_id, prediction$architecture_id)
    stopifnot(nrow(prediction) == 54L, !anyNA(order_ids),
              max(abs(prediction$observed_pct[order_ids] - holdout$accuracy_pct)) < 1e-9)
    columns[[paste0("GRAF_", fit_id)]] <- prediction$predicted_pct[order_ids]
  }
  matrix <- as.matrix(as.data.frame(columns))
  stopifnot(all(is.finite(matrix)))
  header <- paste(c("architecture_id", names(columns)), collapse = ",")
  numeric_rows <- apply(matrix, 1L, function(row) paste(sprintf("%.17g", row), collapse = ","))
  writeLines(c(header, paste(holdout$architecture_id, numeric_rows, sep = ",")),
             file.path(output, paste0(dataset_id, ".csv")), useBytes = TRUE)
}

RNGkind("Mersenne-Twister", "Inversion", "Rejection")
set.seed(20261205L)
counts <- rmultinom(100000L, 54L, rep(1 / 54, 54L))
stopifnot(all(colSums(counts) == 54L))
writeBin(as.raw(counts), file.path(output, "bootstrap_counts.bin"))
cat("Prepared 500 fits for each learned ranking method and 100,000 paired bootstrap samples.\n")
