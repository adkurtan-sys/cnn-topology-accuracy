# Table 1 describes fixed image partitions, independent of the architecture splits.
image_splits <- function() {
  data.frame(Dataset = c("CIFAR-10", "CIFAR-100", "SVHN (selected subset)"),
             "Number of Classes" = c(10L, 100L, 10L),
             Training = "45,000", Validation = "5,000", Testing = "10,000",
             check.names = FALSE)
}

# Check unrounded results as well as the printed values in Tables 2 and 3.
check_regressions <- function(root, summary) {
  ref <- read_input(root, "regression/data/reference_values.csv")
  ref <- ref[ref$file == "holdout_summary.csv", ]
  keys <- with(summary, paste(dataset, n_train, model, sep = "|"))
  index <- match(ref$key, keys)
  stopifnot(nrow(summary) == 132L, !anyDuplicated(keys), !anyNA(index),
            setequal(keys, ref$key), all(ref$column %in% names(summary)))
  actual <- vapply(seq_len(nrow(ref)), function(i) summary[[ref$column[i]]][index[i]], numeric(1))
  stopifnot(all(is.finite(actual)), all(abs(actual - ref$value) <= ref$absolute_tolerance))
  message("Verified ", length(actual), " unrounded regression statistics.")
}

# Table 5 uses the mean of 500 correlations for each fitted predictor.
# Each direct indicator gives one correlation. Preserve its original sign.
rank_table <- function(root) {
  result <- data.frame("Model or Indicator" = unname(rank_labels), check.names = FALSE)
  for (ds in names(dataset_labels)) {
    scores <- read_input(root, file.path("ranking", "generated", paste0(ds, ".csv")))
    stopifnot(nrow(scores) == 54L, !anyDuplicated(scores$architecture_id))
    rho <- vapply(names(rank_labels), function(method) {
      cols <- if (method %in% c("NASWOT", "SNIP", "GraSP", "SynFlow", "NASGraph")) {
        method
      } else {
        paste0(method, "_", seq_len(500L))
      }
      # Total correct classifications across the five runs preserve exact ties.
      mean(cor(scores$observed_hits, as.matrix(scores[cols]), method = "spearman"))
    }, numeric(1))
    result[[dataset_labels[[ds]]]] <- fmt_number(unname(rho))
  }
  result
}

build_main <- function(root) {
  r <- r_executable()
  results <- file.path(root, "generated")
  message("Tables 2 and 3: refitting 11 regressions at four training sizes.")
  run_checked(r, c("--vanilla", file.path(root, "regression", "reproduce.R"),
                   file.path(results, "main_regression"), "--holdout-only"))
  summary <- read_input(results, "main_regression/holdout_summary.csv")
  check_regressions(root, summary)

  message("Table 4: evaluating the four-group holdout splits with recorded GRAF predictions.")
  run_checked(r, c("--vanilla", file.path(root, "group_holdout", "reproduce.R"),
                   file.path(results, "group_holdout")))
  holdout <- read_input(results, "group_holdout/table4_layer_rmse.csv")
  group_labels <- c(model_labels[1:5], aggregate = "Aggregated Architectural",
                    aggregate_topology = "Aggregated Architectural + Topology", graf_rf = "GRAF")
  t2 <- t3 <- data.frame(Model = unname(model_labels))
  t4 <- data.frame(Model = unname(group_labels))
  for (ds in names(dataset_labels)) {
    ds_label <- dataset_labels[[ds]]
    for (n in c(162L, 30L, 50L, 80L)) {
      block <- summary[summary$dataset == ds & summary$n_train == n, ]
      stopifnot(!anyDuplicated(block$model), setequal(block$model, names(model_labels)))
      block <- block[match(names(model_labels), block$model), ]
      if (n == 162L) {
        t2[[paste(ds_label, "RMSE")]] <- fmt_number(block$rmse_pp_mean)
        t2[[paste(ds_label, "R\u00b2")]] <- fmt_number(block$r2_mean)
      } else {
        t3[[paste(ds_label, n)]] <- fmt_number(block$rmse_pp_mean)
      }
    }
    for (layer in paste0("Conv", 1:3)) {
      block <- holdout[holdout$dataset == ds & holdout$layer == layer, ]
      stopifnot(!anyDuplicated(block$model), setequal(block$model, names(group_labels)))
      t4[[paste(ds_label, layer)]] <- fmt_number(block$RMSE_pp[match(names(group_labels), block$model)])
    }
  }
  message("Table 5: fitting ranking models and evaluating all nine methods.")
  run_checked(r, c("--vanilla", file.path(root, "ranking", "fit_rankings.R")))
  list(Table_1 = image_splits(), Table_2 = t2, Table_3 = t3,
       Table_4 = t4, Table_5 = rank_table(root))
}
