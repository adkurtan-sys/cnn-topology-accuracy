# Reproduce the current group-count-4 exclusion experiments with base R.
script_path <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
module <- dirname(normalizePath(script_path, mustWork = TRUE))
args <- commandArgs(TRUE)
if (length(args) > 2L) stop("Usage: Rscript reproduce.R [output-directory] [forest-predictions.csv]")
output <- if (length(args) >= 1L) args[[1L]] else file.path(module, "results")
forest_file <- if (length(args) == 2L) args[[2L]] else file.path(module, "inputs", "recorded_forests.csv")

datasets <- c("cifar10", "cifar100", "svhn")
layers <- paste0("Conv", 1:3)
splits <- c(layers, "Conv1-3")
base_models <- c("parameters", "macs", "aggregate")
group_columns <- paste0("groups", 1:3)
keys <- c("dataset", "layer", "architecture_id")

data <- read.csv(file.path(module, "inputs", "model_inputs.csv"))
stopifnot(nrow(data) == 648L, !anyDuplicated(data[c("dataset", "architecture_id")]),
          setequal(data$dataset, datasets), all(table(data$dataset) == 216L))

source(file.path(module, "..", "ranking", "observed_hits.R"), local = TRUE)
runs <- read.csv(file.path(module, "..", "data", "cnn_test_accuracy_by_seed.csv"))
data$hits <- observed_hits(data, runs)

name_key <- function(x, cols) do.call(paste, c(x[cols], sep = "|"))

design <- function(d, train) {
  log_params <- log10(d$params) - mean(log10(d$params[train]))
  log_macs <- log10(d$macs_backbone) - mean(log10(d$macs_backbone[train]))
  # All topology regressions use the same four terms from three graph metrics.
  x <- log10(d$avg_degree) - mean(log10(d$avg_degree[train]))
  top <- cbind(log_degree = x, log_degree_squared = x^2,
               entropy = d$normalized_degree_entropy, assortativity = d$assortativity_coefficient)
  counts <- cbind(n_group2 = rowSums(d[group_columns] == 2), n_group4 = rowSums(d[group_columns] == 4),
                  n_kernel5 = rowSums(d[paste0("kernel", 1:3)] == 5))
  bases <- list(parameters = cbind(intercept = 1, log_params = log_params),
                macs = cbind(intercept = 1, log_macs = log_macs),
                aggregate = cbind(intercept = 1, counts, log_params = log_params,
                                  log_params_squared = log_params^2, log_macs = log_macs,
                                  log_macs_squared = log_macs^2))
  extended <- setNames(lapply(bases, cbind, top), paste0(base_models, "_topology"))
  c(bases, extended, list(topology_three = cbind(intercept = 1, top)))
}

observed <- do.call(rbind, lapply(datasets, function(ds) {
  d <- data[data$dataset == ds, ]
  d <- d[order(d$architecture_id), ]
  test_masks <- setNames(lapply(group_columns, function(col) d[[col]] == 4), layers)
  test_masks[["Conv1-3"]] <- rowSums(d[group_columns] == 4) > 0L
  do.call(rbind, lapply(splits, function(split_name) {
    test <- test_masks[[split_name]]
    stopifnot(sum(test) == if (split_name == "Conv1-3") 152L else 72L)
    matrices <- design(d, !test)
    # A count for a setting never seen in training would be a constant zero column.
    if (split_name == "Conv1-3") matrices <- matrices[!grepl("^aggregate", names(matrices))]
    estimates <- lapply(matrices, function(x) {
      fit <- lm.fit(x[!test, , drop = FALSE], d$accuracy_pct[!test], tol = 1e-10)
      stopifnot(fit$rank == ncol(x), all(is.finite(fit$coefficients)))
      drop(x[test, , drop = FALSE] %*% fit$coefficients)
    })
    if (split_name == "Conv1-3") {
      estimates$aggregate <- estimates$aggregate_topology <- rep(NA_real_, sum(test))
    }
    estimates <- estimates[c(base_models, paste0(base_models, "_topology"), "topology_three")]
    data.frame(dataset = ds, layer = split_name, architecture_id = d$architecture_id[test],
               observed_pct = d$accuracy_pct[test], observed_hits = d$hits[test], as.data.frame(estimates), check.names = FALSE)
  }))
}))
forest <- read.csv(forest_file)
observed_key <- name_key(observed, keys)
forest_key <- name_key(forest, keys)
stopifnot(!anyDuplicated(observed_key), !anyDuplicated(forest_key), setequal(observed_key, forest_key))
forest <- forest[match(observed_key, forest_key), ]
stopifnot(max(abs(observed$observed_pct - forest$observed_pct)) < 1e-9,
          all(is.finite(forest$graf_rf)),
          all(is.finite(forest$topology_rf[forest$layer %in% layers])),
          all(is.na(forest$topology_rf[forest$layer == "Conv1-3"])))
observed$graf_rf <- forest$graf_rf
observed$topology_rf <- forest$topology_rf

score <- function(y, p, hits) {
  error <- y - p
  c(RMSE_pp = sqrt(mean(error^2)), MAE_pp = mean(abs(error)),
    R2 = 1 - sum(error^2) / sum((y - mean(y))^2), Spearman = cor(hits, p, method = "spearman"))
}

point_rows <- do.call(rbind, lapply(splits, function(split_name) {
  do.call(rbind, lapply(datasets, function(ds) {
    d <- observed[observed$layer == split_name & observed$dataset == ds, ]
    models <- setdiff(names(d), c(keys, "observed_pct", "observed_hits"))
    if (split_name == "Conv1-3") models <- models[!grepl("^aggregate$|^aggregate_topology$|^topology_rf$", models)]
    do.call(rbind, lapply(models, function(model) {
      data.frame(dataset = ds, layer = split_name, model = model, n_train = 216L - nrow(d),
                 n_holdout = nrow(d), as.list(score(d$observed_pct, d[[model]], d$observed_hits)))
    }))
  }))
}))

bootstrap <- function(split_names, model_pairs, seed, B = 100000L) {
  family <- length(split_names) * length(datasets) * nrow(model_pairs)
  tails <- c(0.025, 0.975, 0.025 / family, 1 - 0.025 / family)
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(seed)
  do.call(rbind, lapply(split_names, function(split_name) {
    # All models and datasets in a split share the same architecture draws.
    ids <- sort(observed$architecture_id[observed$layer == split_name & observed$dataset == datasets[[1L]]])
    n <- length(ids)
    models <- unique(c(model_pairs$first, model_pairs$second))
    squared <- do.call(cbind, lapply(datasets, function(ds) {
      d <- observed[observed$layer == split_name & observed$dataset == ds, ]
      stopifnot(nrow(d) == n, setequal(ids, d$architecture_id))
      d <- d[match(ids, d$architecture_id), ]
      (as.matrix(d[models]) - d$observed_pct)^2
    }))
    draws <- matrix(NA_real_, nrow = B, ncol = ncol(squared))
    for (start in seq.int(1L, B, by = 2000L)) {
      batch <- start:min(B, start + 1999L)
      counts <- rmultinom(length(batch), n, rep(1 / n, n))
      draws[batch, ] <- sqrt(crossprod(counts, squared) / n)
    }
    do.call(rbind, lapply(seq_along(datasets), function(i) {
      cols <- (i - 1L) * length(models)
      do.call(rbind, lapply(seq_len(nrow(model_pairs)), function(comp) {
        a <- cols + match(model_pairs$first[[comp]], models)
        b <- cols + match(model_pairs$second[[comp]], models)
        points <- sqrt(colMeans(squared[, c(a, b), drop = FALSE]))
        q <- quantile(draws[, a] - draws[, b], tails, type = 7, names = FALSE)
        data.frame(dataset = datasets[[i]], layer = split_name, baseline = model_pairs$first[[comp]],
                   first_RMSE_pp = points[[1L]], second_RMSE_pp = points[[2L]],
                   delta_RMSE_pp = points[[1L]] - points[[2L]], CI95_lower = q[[1L]], CI95_upper = q[[2L]],
                   Bonferroni95_lower = q[[3L]], Bonferroni95_upper = q[[4L]],
                   n_holdout = n, B = B, family_comparisons = family, seed = seed)
      }))
    }))
  }))
}

table4 <- point_rows[point_rows$layer %in% layers & point_rows$model != "topology_rf", ]
s8 <- bootstrap(layers, data.frame(first = base_models, second = paste0(base_models, "_topology")), 20261128L)
names(s8)[match(c("first_RMSE_pp", "second_RMSE_pp"), names(s8))] <- c("RMSE_baseline_pp", "RMSE_topology_pp")
s9 <- bootstrap(splits, data.frame(first = "graf_rf", second = "topology_three"), 20261214L)
s9$baseline <- NULL
s9$n_train <- 216L - s9$n_holdout
names(s9)[match(c("layer", "first_RMSE_pp", "second_RMSE_pp", "delta_RMSE_pp"), names(s9))] <-
  c("held_out_group4_layer", "RMSE_GRAF_pp", "RMSE_topology_pp", "delta_GRAF_minus_topology_pp")
s9 <- s9[c("dataset", "held_out_group4_layer", "n_train", "n_holdout", "RMSE_GRAF_pp", "RMSE_topology_pp",
           "delta_GRAF_minus_topology_pp", "CI95_lower", "CI95_upper", "Bonferroni95_lower", "Bonferroni95_upper",
           "B", "family_comparisons", "seed")]
with_layer <- point_rows[point_rows$layer %in% layers, ]
s13 <- merge(with_layer[with_layer$model == "graf_rf", c("dataset", "layer", "n_train", "n_holdout", "RMSE_pp")],
             with_layer[with_layer$model == "topology_rf", c("dataset", "layer", "RMSE_pp")],
             by = c("dataset", "layer"), suffixes = c("_graf", "_topology"))
names(s13)[match(c("n_holdout", "RMSE_pp_graf", "RMSE_pp_topology"), names(s13))] <-
  c("n_test", "graf_rf_rmse_pp", "topology_rf_rmse_pp")
s13$graf_minus_topology_rmse_pp <- s13$graf_rf_rmse_pp - s13$topology_rf_rmse_pp
s14 <- point_rows[point_rows$layer == "Conv1-3" & point_rows$model %in% c("parameters", "parameters_topology", "macs", "macs_topology"), ]
s14$layer <- NULL
stopifnot(nrow(table4) == 72L,
          nrow(s8) == 27L, all(s8$delta_RMSE_pp > 0),
          all(vapply(datasets, function(ds) sum(s8$dataset == ds & s8$Bonferroni95_lower > 0),
                     integer(1L)) == c(6L, 9L, 5L)),
          sum(s9$Bonferroni95_lower > 0 & s9$n_train == 144L) == 5L,
          all(s9$Bonferroni95_lower[s9$n_train == 64L] > 0),
          sum(s13$graf_minus_topology_rmse_pp > 0) == 7L,
          nrow(s14) == 12L)

check <- function(actual, file, by) {
  expected <- read.csv(file.path(module, "expected", file))
  a <- name_key(actual, by)
  e <- name_key(expected, by)
  stopifnot(!anyDuplicated(a), !anyDuplicated(e), setequal(a, e), all(names(expected) %in% names(actual)))
  error <- max(vapply(setdiff(names(expected), by), function(column) {
    max(abs(actual[[column]][match(e, a)] - expected[[column]]))
  }, numeric(1L)))
  if (!is.finite(error) || error > 1e-9) stop(file, " differs from archived results. Max deviation = ", error)
  message(file, " verified, max deviation ", format(error, digits = 3))
  actual[match(e, a), names(actual), drop = FALSE]
}

tables <- list(table4_layer_rmse.csv = check(table4, "table4_layer_rmse.csv", c("dataset", "layer", "model")),
               S8_intervals.csv = check(s8, "S8_intervals.csv", c("dataset", "layer", "baseline")),
               S9_graf_intervals.csv = check(s9, "S9_graf_intervals.csv", c("dataset", "held_out_group4_layer")),
               S13_matched_forests.csv = check(s13, "S13_matched_forests.csv", c("dataset", "layer")),
               S14_all_layers_regression.csv = check(s14, "S14_all_layers_regression.csv", c("dataset", "model")))
dir.create(output, recursive = TRUE, showWarnings = FALSE)
for (file in names(tables)) write.csv(tables[[file]], file.path(output, file), row.names = FALSE)
message("Wrote ", length(tables), " verified tables to ", normalizePath(output))
