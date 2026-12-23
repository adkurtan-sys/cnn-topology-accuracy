script_arg <- grep('^--file=', commandArgs(FALSE), value = TRUE)
stopifnot(length(script_arg) == 1L)
module <- dirname(normalizePath(sub('^--file=', '', script_arg)))
args <- commandArgs(TRUE)
holdout_only <- '--holdout-only' %in% args
args <- args[args != '--holdout-only']
if (length(args) > 1L || any(startsWith(args, '--'))) {
  stop('Usage: Rscript reproduce.R [output-directory] [--holdout-only]')
}
out <- if (length(args)) args[1] else file.path(module, 'generated')
dir.create(out, recursive = TRUE, showWarnings = FALSE)
read_input <- function(name) read.csv(file.path(module, 'data', name))
write_output <- function(values, name) {
  write.csv(values, file.path(out, paste0(name, '.csv')), row.names = FALSE, na = '')
}

# Fixed inputs, responses are mean test accuracy over five CNN runs, in percentage points.
datasets <- c('cifar10', 'cifar100', 'svhn')
inputs <- read_input('architecture_inputs.csv')
# A single-precision accuracy can break an exact tie when five runs are averaged.
# Keep the recorded percentages for fitting and errors. Rank only by total hits.
source(file.path(module, '..', 'ranking', 'observed_hits.R'), local = TRUE)
runs <- read.csv(file.path(module, '..', 'data', 'cnn_test_accuracy_by_seed.csv'))
inputs$hits <- observed_hits(inputs, runs)
subsets <- read_input('training_selections.csv')
sizes <- c(30L, 50L, 80L, 162L)
repetitions <- c(100L, 100L, 100L, 1L)
topology_terms <- c('log_degree', 'log_degree_squared', 'entropy', 'assortativity')
architecture_models <- c('parameters', 'macs', 'kernels_groups', 'broad_architecture')
base_models <- c(architecture_models, 'zcp4')
augmented_models <- c(paste0(architecture_models, '_topology'), 'zcp4_topology3')
models <- c(rbind(base_models, augmented_models), 'topology_three')
cv_candidates <- c('params_linear', 'params_log_quadratic', 'macs_linear',
                   'macs_log_quadratic', 'kernels_groups', 'within_layer_interactions',
                   'broad_architecture')
by_dataset <- setNames(lapply(datasets, function(key) {
  values <- inputs[inputs$dataset == key, ]
  values[order(values$architecture_id), ]
}), datasets)
stopifnot(nrow(inputs) == 648L, !anyDuplicated(inputs[c('dataset', 'architecture_id')]),
          all(inputs$split %in% c('development', 'holdout')),
          all(is.finite(inputs$accuracy_pct)))
reference_ids <- by_dataset[[1]]$architecture_id
reference_splits <- by_dataset[[1]]$split
for (values in by_dataset) {
  stopifnot(identical(values$architecture_id, reference_ids),
            identical(values$split, reference_splits), sum(values$split == 'holdout') == 54L,
            sum(values$split == 'development') == 162L)
}
development_ids <- reference_ids[reference_splits == 'development']
holdout_ids <- reference_ids[reference_splits == 'holdout']

architecture_design <- function(values, train) {
  center_log <- function(z) log10(z) - mean(log10(z[train]))
  log_params <- center_log(values$params)
  log_macs <- center_log(values$macs_backbone)
  topology <- cbind(log_degree = center_log(values$avg_degree),
                   entropy = values$normalized_degree_entropy,
                   assortativity = values$assortativity_coefficient)
  main <- matrix(1, nrow(values), 1L, dimnames = list(NULL, 'intercept'))
  for (layer in 1:3) {
    kernel5 <- values[[paste0('kernel', layer)]] == 5
    groups <- values[[paste0('groups', layer)]]
    main <- cbind(main, as.numeric(kernel5), as.numeric(groups == 2), as.numeric(groups == 4))
    colnames(main)[(ncol(main) - 2L):ncol(main)] <- paste0(c('kernel5_', 'group2_', 'group4_'), layer)
  }
  interactions <- main
  for (layer in 1:3) {
    for (groups in c(2, 4)) {
      indicator <- values[[paste0('kernel', layer)]] == 5 &
        values[[paste0('groups', layer)]] == groups
      interactions <- cbind(interactions, as.numeric(indicator))
      colnames(interactions)[ncol(interactions)] <- paste0('kernel5_group', groups, '_', layer)
    }
  }
  list(parameters = cbind(intercept = 1, log_params = log_params),
       macs = cbind(intercept = 1, log_macs = log_macs),
       kernels_groups = main,
       broad_architecture = cbind(interactions, log_params = log_params,
                                  log_params_squared = log_params^2, log_macs = log_macs,
                                  log_macs_squared = log_macs^2),
       # The same four terms enter every topology-augmented regression.
       topology_three = cbind(intercept = 1, log_degree = topology[, 'log_degree'],
                               log_degree_squared = topology[, 'log_degree']^2,
                               topology[, c('entropy','assortativity'), drop = FALSE]),
       params_linear = cbind(intercept = 1, params = values$params / 1e5),
       params_log_quadratic = cbind(intercept = 1, log_params = log_params,
                                    log_params_squared = log_params^2),
       macs_linear = cbind(intercept = 1, macs = values$macs_backbone / 1e6),
       macs_log_quadratic = cbind(intercept = 1, log_macs = log_macs,
                                  log_macs_squared = log_macs^2),
       within_layer_interactions = interactions)
}

full_design <- function(values, train) {
  designs <- architecture_design(values, train)
  features <- as.matrix(values[c('naswot', 'snip', 'grasp', 'synflow')])
  features[, 'snip'] <- log10(features[, 'snip'])
  features[, 'synflow'] <- log10(features[, 'synflow'])
  grasp_scale <- median(abs(features[train, 'grasp']))
  if (grasp_scale == 0) grasp_scale <- 1
  features[, 'grasp'] <- asinh(features[, 'grasp'] / grasp_scale)
  scales <- apply(features[train, , drop = FALSE], 2, sd)
  stopifnot(all(is.finite(scales)), all(scales > 0))
  features <- sweep(features, 2, colMeans(features[train, , drop = FALSE]), '-')
  designs$zcp4 <- cbind(intercept = 1, sweep(features, 2, scales, '/'))
  topology <- designs$topology_three[, topology_terms, drop = FALSE]
  for (i in seq_along(base_models)) {
    designs[[augmented_models[i]]] <- cbind(designs[[base_models[i]]], topology)
  }
  designs[models]
}

fit_ols <- function(x, y, train) lm.fit(x[train, , drop = FALSE], y[train], tol = 1e-10)
strict_predict <- function(x, y, train, test) {
  estimate <- fit_ols(x, y, train)
  stopifnot(estimate$rank == ncol(x))
  drop(x[test, , drop = FALSE] %*% estimate$coefficients)
}
metrics <- function(y, predicted, hits) {
  error <- predicted - y
  c(rmse_pp = sqrt(mean(error^2)), mae_pp = mean(abs(error)),
    r2 = 1 - sum(error^2) / sum((y - mean(y))^2),
    spearman = cor(hits, predicted, method = 'spearman'))
}
metric_frame <- function(y, predicted_matrix, hits) {
  m <- t(apply(predicted_matrix, 2, function(p) metrics(y, p, hits)))
  data.frame(model = rownames(m), m, row.names = NULL)
}

# Original paired bootstrap in S7. One draw of held-out architecture IDs is held
# in common for paired fits. A second draw selects fit/repetition IDs at n < 162.
# Bonferroni families are the 48 architectural and the 12 ZCP comparisons.
if (!holdout_only) {
  B <- 100000L
  boot_seed <- 20261130L
  RNGkind('Mersenne-Twister', 'Inversion', 'Rejection')
  set.seed(boot_seed)
  arch_counts <- rmultinom(B, 54L, rep(1 / 54, 54))
  all_rep_counts <- rmultinom(B, 100L, rep(1 / 100, 100))
  rep_counts_95 <- local({
    set.seed(boot_seed + 95L)
    rmultinom(B, 95L, rep(1 / 95, 95))
  })
}
bootstrap_pair <- function(first, second, y, family_size) {
  n_fits <- ncol(first)
  stopifnot(identical(dim(first), dim(second)), n_fits %in% c(1L, 95L, 100L))
  ea <- (first - y)^2
  eb <- (second - y)^2
  rep_counts <- if (n_fits == 95L) rep_counts_95 else all_rep_counts
  draws <- numeric(B)
  for (lo in seq.int(1L, B, by = 2000L)) {
    i <- lo:min(lo + 1999L, B)
    counts <- arch_counts[, i, drop = FALSE]
    dif <- sqrt(crossprod(counts, ea) / 54) - sqrt(crossprod(counts, eb) / 54)
    draws[i] <- if (n_fits == 1L) c(dif) else rowSums(dif * t(rep_counts[, i, drop = FALSE])) / n_fits
  }
  limits <- quantile(draws, c(.025, .975, .05 / (2 * family_size), 1 - .05 / (2 * family_size)), names = FALSE, type = 7)
  a <- mean(sqrt(colMeans(ea)))
  b <- mean(sqrt(colMeans(eb)))
  data.frame(valid_pairs = n_fits, RMSE_baseline = a, RMSE_topology = b, delta_RMSE_pp = a - b,
             CI95_lower = limits[1], CI95_upper = limits[2], family95_lower = limits[3],
             family95_upper = limits[4], family_comparisons = family_size, B = B, seed = boot_seed)
}

holdout_runs <- holdout_summary <- full_predictions <- intervals <- list()
for (ds in datasets) {
  values <- by_dataset[[ds]]
  test <- which(values$split == 'holdout')
  y <- values$accuracy_pct
  for (scenario in seq_along(sizes)) {
    n <- sizes[scenario]
    n_repeats <- repetitions[scenario]
    pred <- array(NA_real_, c(54L, n_repeats, length(models)), dimnames = list(NULL, NULL, models))
    for (rep_id in seq_len(n_repeats)) {
      draw <- subset(subsets, n_train == n & repetition == rep_id)
      train <- match(draw$architecture_id[order(draw$position)], reference_ids)
      stopifnot(length(train) == n, !anyNA(train), !anyDuplicated(train), !any(train %in% test))
      designs <- full_design(values, train)
      for (m in models) {
        fit <- fit_ols(designs[[m]], y, train)
        valid <- fit$rank == ncol(designs[[m]])
        if (valid) pred[, rep_id, m] <- drop(designs[[m]][test, , drop = FALSE] %*% fit$coefficients)
        scores <- if (valid) metrics(y[test], pred[, rep_id, m], values$hits[test]) else setNames(rep(NA_real_, 4L), c('rmse_pp','mae_pp','r2','spearman'))
        holdout_runs[[length(holdout_runs) + 1L]] <- data.frame(
          dataset = ds, n_train = n, repetition = rep_id, model = m,
          coefficients = ncol(designs[[m]]), rank = fit$rank, valid = valid, as.list(scores))
        if (n == 162L) {
          stopifnot(valid)
          full_predictions[[length(full_predictions) + 1L]] <- data.frame(
            dataset = ds, model = m, architecture_id = holdout_ids,
            observed_pct = y[test], predicted_pct = pred[, rep_id, m])
        }
      }
    }
    if (holdout_only) next
    for (i in seq_along(base_models)) {
      a <- matrix(pred[, , base_models[i]], nrow = 54L)
      b <- matrix(pred[, , augmented_models[i]], nrow = 54L)
      valid <- !is.na(a[1, ]) & !is.na(b[1, ])
      family <- if (base_models[i] == 'zcp4') 12L else 48L
      intervals[[length(intervals) + 1L]] <- cbind(
        data.frame(dataset = ds, n_train = n, baseline = base_models[i], alternative = augmented_models[i]),
        bootstrap_pair(a[, valid, drop = FALSE], b[, valid, drop = FALSE], y[test], family))
    }
    cat('Completed holdout and matched intervals:', ds, n, '\n')
  }
}
hr <- do.call(rbind, holdout_runs)
ss <- c('rmse_pp', 'mae_pp', 'r2', 'spearman')
for (block in split(hr, hr[c('dataset', 'n_train', 'model')])) {
  x <- block[block$valid, ss]
  y <- c(setNames(lapply(x, mean), paste0(ss, '_mean')), setNames(lapply(x, sd), paste0(ss, '_sd')))
  holdout_summary[[length(holdout_summary) + 1L]] <- data.frame(
    block[1L, c('dataset','n_train','model','coefficients')],
    attempted = nrow(block), valid = nrow(x), failed = sum(!block$valid), y)
}
write_output(hr, 'holdout_runs')
write_output(do.call(rbind, holdout_summary), 'holdout_summary')
write_output(do.call(rbind, full_predictions), 'predictions_162_54')
if (holdout_only) {
  cat('Saved holdout results to', normalizePath(out), '\n')
  quit(save = 'no')
}
write_output(do.call(rbind, intervals), 'paired_intervals_rmse')

# S17: pooled out-of-fold predictions within each repetition. Transform kinds
# for ZCP4 stay fixed, with all scaling parameters re-estimated within each fold.
folds <- read_input('cv_folds.csv')
stopifnot(setequal(folds$architecture_id, development_ids), setequal(folds$repetition, 1:20),
          nrow(folds) == 3240L, !anyDuplicated(folds[c('architecture_id', 'repetition')]))
cv_runs <- list()
for (ds in datasets) {
  values <- subset(by_dataset[[ds]], split == 'development')
  y <- values$accuracy_pct
  for (rep_id in 1:20) {
    fold_data <- folds[folds$repetition == rep_id, ]
    fold <- fold_data$fold[match(values$architecture_id, fold_data$architecture_id)]
    stopifnot(!anyNA(fold), setequal(fold, 1:5))
    predictions <- matrix(NA_real_, 162L, length(models), dimnames = list(NULL, models))
    for (k in 1:5) {
      train <- fold != k
      x <- full_design(values, train)
      predictions[!train, ] <- vapply(x, strict_predict, numeric(sum(!train)),
                                      y = y, train = train, test = !train)
    }
    cv_runs[[length(cv_runs) + 1L]] <- cbind(dataset = ds, repetition = rep_id, metric_frame(y, predictions, values$hits))
  }
}
cv <- do.call(rbind, cv_runs)
cv_summary <- do.call(rbind, lapply(split(cv, cv[c('dataset', 'model')]), function(x) {
  data.frame(x[1L, c('dataset','model')], n_repetitions = nrow(x),
             setNames(lapply(x[ss], mean), paste0('cv_', ss, '_mean')),
             setNames(lapply(x[ss], sd), paste0('cv_', ss, '_sd')))
}))
held <- subset(do.call(rbind, holdout_summary), n_train == 162L)[c('dataset','model',paste0(ss, '_mean'))]
colnames(held)[3:6] <- paste0('holdout_', ss)
write_output(cv, 'repeated_cv_repetitions')
write_output(merge(cv_summary, held, by = c('dataset','model')), 'repeated_cv_current')

# Table S4 adds one term at a time to the intercept on the same folds.
stages <- list(degree_only = 1:2, degree_quadratic = 1:3,
               degree_quadratic_entropy = 1:4, topology_three = 1:5)
ablation_cv <- function(values) {
  x <- subset(values, split == 'development')
  y <- x$accuracy_pct
  vapply(1:20, function(rep_id) {
    block <- folds[folds$repetition == rep_id, ]
    fold <- block$fold[match(x$architecture_id, block$architecture_id)]
    predicted <- matrix(NA_real_, length(y), length(stages))
    for (k in 1:5) {
      keep <- fold != k
      topology <- architecture_design(x, keep)$topology_three
      predicted[!keep, ] <- vapply(stages, function(cols) {
        strict_predict(topology[, cols, drop = FALSE], y, keep, !keep)
      }, numeric(sum(!keep)))
    }
    setNames(sqrt(colMeans((predicted - y)^2)), names(stages))
  }, setNames(numeric(length(stages)), names(stages)))
}

# Full development-fit coefficients and the current-model checks in S3 through S6.
coef_rows <- ablation_rows <- influence_rows <- transfer_rows <- list()
transfer_models <- c('topology_three','kernels_groups','kernels_groups_topology')
transfer_source <- by_dataset[['cifar100']]
transfer_train <- transfer_source$split == 'development'
transfer_design <- full_design(transfer_source, transfer_train)
transfer_predictions <- lapply(transfer_design[transfer_models], strict_predict,
                               y = transfer_source$accuracy_pct, train = transfer_train, test = !transfer_train)
for (ds in datasets) {
  values <- by_dataset[[ds]]
  train <- which(values$split == 'development')
  test <- which(values$split == 'holdout')
  y <- values$accuracy_pct
  designs <- full_design(values, train)
  fitted <- lapply(designs, function(x) lm(y[train] ~ ., data = as.data.frame(x[train, -1L, drop = FALSE])))
  for (m in models) {
    model <- fitted[[m]]
    limits <- confint(model)
    stats <- coef(summary(model))
    coef_rows[[length(coef_rows) + 1L]] <- data.frame(
      dataset = ds, model = m, term = colnames(designs[[m]]), estimate = unname(coef(model)),
      std_error = stats[,2], ci_low = limits[,1], ci_high = limits[,2], p_value = stats[,4],
      n = nobs(model), df_residual = model$df.residual, row.names = NULL)
  }
  topology <- designs$topology_three
  validation <- ablation_cv(values)
  for (step in names(stages)) {
    p <- strict_predict(topology[, stages[[step]], drop = FALSE], y, train, test)
    ablation_rows[[length(ablation_rows) + 1L]] <- data.frame(
      dataset = ds, model = step, as.list(metrics(y[test], p, values$hits[test])),
      cv_rmse_pp_mean = mean(validation[step, ]), cv_rmse_pp_sd = sd(validation[step, ]))
  }
  cook <- cooks.distance(fitted$topology_three)
  removed <- which.max(cook)
  kept <- train[-removed]
  old_rmse <- metrics(y[test], strict_predict(topology, y, train, test), values$hits[test])[['rmse_pp']]
  new_rmse <- metrics(y[test], strict_predict(architecture_design(values, kept)$topology_three, y, kept, test), values$hits[test])[['rmse_pp']]
  influence_rows[[length(influence_rows) + 1L]] <- data.frame(dataset = ds,
    architecture_id = values$architecture_id[train[removed]], cooks_d = unname(cook[removed]),
    rmse_full_pp = old_rmse, rmse_refit_pp = new_rmse, rmse_diff_pp = new_rmse - old_rmse)
  for (m in transfer_models) {
    transfer_rows[[length(transfer_rows) + 1L]] <- data.frame(dataset = ds, model = m,
      as.list(metrics(y[test], transfer_predictions[[m]], values$hits[test])))
  }
}
coefficients <- do.call(rbind, coef_rows)
included <- coefficients$term %in% topology_terms
stopifnot(sum(included) == 72L)
coefficients$p_holm_topology_family <- NA_real_
coefficients$p_holm_topology_family[included] <- p.adjust(coefficients$p_value[included], method = 'holm')
write_output(coefficients, 'coefficients_162')
write_output(do.call(rbind, ablation_rows), 'ablation')
write_output(do.call(rbind, influence_rows), 'influence')
write_output(do.call(rbind, transfer_rows), 'frozen_cifar100_transfer')

# S5: choose among seven architectural baselines using inner folds only, then
# fit the chosen baseline, its three-metric addition and standalone topology on
# the outer development fold. The 54 external holdout rows remain outside CV.
nested_summary <- nested_selection <- list()
inner_folds <- read_input('inner_folds.csv')
inner_by_outer <- split(inner_folds, interaction(inner_folds$outer_repetition, inner_folds$outer_fold))
for (ds in datasets) {
  values <- subset(by_dataset[[ds]], split == 'development')
  y <- values$accuracy_pct
  for (rep_id in 1:20) {
    ff <- folds[folds$repetition == rep_id, ]
    fold <- ff$fold[match(values$architecture_id, ff$architecture_id)]
    nm <- c('topology_three','selected_architecture','selected_architecture_topology')
    predictions <- matrix(NA_real_, 162L, 3L, dimnames = list(NULL, nm))
    for (k in 1:5) {
      tr <- fold != k
      inner_data <- values[tr, ]
      blocks <- split(inner_by_outer[[paste(rep_id, k, sep = '.')]], inner_by_outer[[paste(rep_id, k, sep = '.')]]$inner_repetition)
      stopifnot(length(blocks) == 20L)
      inner_rmse <- vapply(blocks, function(block) {
        ff <- block$inner_fold[match(inner_data$architecture_id, block$architecture_id)]
        stopifnot(!anyNA(ff), setequal(ff, 1:5))
        pp <- matrix(NA_real_, nrow(inner_data), length(cv_candidates), dimnames = list(NULL, cv_candidates))
        for (j in 1:5) {
          train <- ff != j
          x <- architecture_design(inner_data, train)
          x <- x[cv_candidates]
          pp[!train, ] <- vapply(x, strict_predict, numeric(sum(!train)),
                                  y = y[tr], train = train, test = !train)
        }
        sqrt(colMeans((pp - y[tr])^2))
      }, numeric(length(cv_candidates)))
      winner <- cv_candidates[which.min(rowMeans(inner_rmse))]
      x <- architecture_design(values, tr)
      combinations <- list(x$topology_three, x[[winner]],
                           cbind(x[[winner]], x$topology_three[, topology_terms, drop = FALSE]))
      predictions[!tr, ] <- vapply(combinations, strict_predict, numeric(sum(!tr)),
                                    y = y, train = tr, test = !tr)
      nested_selection[[length(nested_selection) + 1L]] <- data.frame(
        dataset = ds, outer_repetition = rep_id, outer_fold = k, selected_model = winner)
    }
    nested_summary[[length(nested_summary) + 1L]] <- cbind(dataset = ds, repetition = rep_id,
                                                         metric_frame(y, predictions, values$hits))
  }
  cat('Completed nested development CV:', ds, '\n')
}
nc <- do.call(rbind, nested_summary)
write_output(do.call(rbind, nested_selection), 'nested_cv_selections')
write_output(nc, 'nested_cv_repetitions')
write_output(do.call(rbind, lapply(split(nc, nc[c('dataset', 'model')]), function(x) {
  data.frame(x[1L, c('dataset','model')], n_repetitions = nrow(x),
             setNames(lapply(x[ss], mean), paste0(ss, '_mean')),
             setNames(lapply(x[ss], sd), paste0(ss, '_sd')))
})), 'nested_cv_current')
capture.output(sessionInfo(), file = file.path(out, 'sessionInfo.txt'))
cat('Saved regression results to', normalizePath(out), '\n')
