# Resolve local program paths without editing the scripts or changing PATH.
find_program <- function(root, variable, candidates) {
  setting <- Sys.getenv(variable)
  config <- file.path(root, "local-runtime.dcf")
  if (!nzchar(setting) && file.exists(config)) {
    local_paths <- read.dcf(config)
    if (variable %in% colnames(local_paths)) setting <- local_paths[1L, variable]
  }
  if (nzchar(setting)) candidates <- setting
  for (candidate in candidates) {
    if (!nzchar(candidate)) next
    path <- if (file.exists(candidate)) candidate else unname(Sys.which(candidate))
    if (nzchar(path) && !dir.exists(path)) {
      # Keep the final symlink so Python can locate its virtual environment.
      return(file.path(normalizePath(dirname(path), winslash = "/"), basename(path)))
    }
  }
  stop("Program not found. Set ", variable, " to the executable path. See README.md.")
}

run_analysis <- function(root) {
  venv <- if (.Platform$OS.type == "windows") "Scripts/python.exe" else "bin/python"
  python <- find_program(root, "CNN_PYTHON", c(file.path(root, ".venv", venv),
                                             "python", "python3"))
  node <- find_program(root, "CNN_NODE", c("node", "nodejs"))
  message("Python: ", python, "\nNode.js: ", node)
  run_checked(python, c(file.path(root, "scripts", "reproduce_all.py"),
                        "--rscript", r_executable(), "--node", node))
}

# S2 reports a fixed protocol. Check it against the implementation and batch manifests.
zcp_protocol <- function(root) {
  implementation <- readLines(file.path(root, "upstream/zcp/compute_zcp.py"), encoding = "UTF-8")
  for (pattern in c("SEEDS = (11, 22, 33)", "BATCH = 128", "default_rng(20261116)",
                    'astype("float32")/255')) {
    stopifnot(any(grepl(pattern, implementation, fixed = TRUE)))
  }
  for (ds in names(dataset_labels)) {
    batch <- read_input(root, paste0("upstream/zcp/batch_indices_", ds, ".csv"))
    stopifnot(all(batch$dataset == ds), nrow(batch) == 384L,
              !anyDuplicated(batch$source_train_row), !anyNA(batch$source_train_row),
              all(batch$seed == rep(c(11, 22, 33), each = 128)))
  }
  data.frame(
    Setting = c("Initializations", "Sampling", "Mini-batches", "Preprocessing"),
    Value = c(
      "Seeds 11, 22, and 33.",
      paste("For each dataset, 384 distinct images were sampled from the original training set",
            "using numpy.random.default_rng with a seed of 20261116."),
      paste("Three nonoverlapping mini-batches of 128 images each, one per initialization.",
            "For each dataset and seed, all architectures received the same input."),
      paste("The 32 \u00d7 32 RGB images were converted to float32 and scaled by dividing pixel",
            "values by 255. SNIP and GraSP also used the class labels.")
    )
  )
}

# Show the dataset or split only once per block, as in the supplementary document.
blocks <- function(values, make_block) {
  do.call(rbind, lapply(values, function(value) {
    block <- make_block(value)
    block[-1L, 1L] <- ""
    block
  }))
}

terms_topology <- c(log_degree = "Centered log\u2081\u2080 of average degree",
                    log_degree_squared = "Squared centered log\u2081\u2080 of average degree",
                    entropy = "Normalized degree entropy",
                    assortativity = "Degree assortativity")

coefficient_tables <- function(root) {
  coefs <- read_input(root, "generated/regression/coefficients_162.csv")
  # The same four terms in six regressions on each of the three datasets.
  family <- coefs$term %in% names(terms_topology)
  stopifnot(sum(family) == 72L)
  coefs$holm <- NA_real_
  coefs$holm[family] <- p.adjust(coefs$p_value[family], method = "holm")
  stopifnot(all(abs(coefs$holm[family] - coefs$p_holm_topology_family[family]) < 1e-12))
  p_cell <- function(p) {
    if (is.na(p)) "\u2014" else if (p < 0.001) "<0.001" else fmt_number(p)
  }
  terms <- c(intercept = "Intercept", terms_topology)
  standalone <- blocks(names(dataset_labels), function(ds) {
    rows <- coefs[coefs$dataset == ds & coefs$model == "topology_three", ]
    stopifnot(nrow(rows) == 5L, setequal(rows$term, names(terms)))
    rows <- rows[match(names(terms), rows$term), ]
    data.frame(Dataset = dataset_labels[[ds]], Predictor = unname(terms),
               "Estimate (\u03b2)" = fmt_number(rows$estimate),
               "Standard error" = fmt_number(rows$std_error),
               "95% CI" = fmt_interval(rows$ci_low, rows$ci_high),
               p = vapply(rows$p_value, p_cell, character(1L)),
               "Holm p" = vapply(rows$holm, p_cell, character(1L)), check.names = FALSE)
  })
  p_text <- function(label, p) {
    if (p < 0.001) paste(label, "< 0.001") else paste(label, "=", fmt_number(p))
  }
  combined_models <- model_labels[c(3, 5, 7, 9, 11)]
  combined <- blocks(names(dataset_labels), function(ds) {
    result <- data.frame(Dataset = dataset_labels[[ds]], Model = unname(combined_models))
    for (term in names(terms_topology)) {
      result[[terms_topology[[term]]]] <- vapply(names(combined_models), function(key) {
        r <- one_row(coefs, dataset = ds, model = key, term = term)
        paste0(fmt_number(r$estimate, 2L), "\n", fmt_interval(r$ci_low, r$ci_high, 2L),
               "\n", p_text("p", r$p_value), " \u00b7 ", p_text("p\u2095", r$holm))
      }, character(1L), USE.NAMES = FALSE)
    }
    result
  })
  list(Table_S3 = standalone, Table_S3_continued = combined)
}

# S7 and S8 report the baseline minus augmented RMSE, then both intervals.
difference_table <- function(data, sizes = NULL) {
  by_size <- !is.null(sizes)
  groups <- if (by_size) sizes else paste0("Conv", 1:3)
  labels <- if (by_size) model_labels[c(2, 4, 6, 8, 10)] else
    c(model_labels[c(2, 4)], aggregate = "Aggregated Architectural")
  adjusted <- if (by_size) "family95" else "Bonferroni95"
  blocks(groups, function(group) {
    values <- by_dataset(labels, "Baseline model", function(ds, key) {
      r <- if (by_size) one_row(data, dataset = ds, baseline = key, n_train = group) else
        one_row(data, dataset = ds, baseline = key, layer = group)
      delta <- fmt_number(r$delta_RMSE_pp)
      if (by_size && group != 162L && r$valid_pairs != 100L) {
        delta <- sprintf("%s (%d pairs)", delta, r$valid_pairs)
      }
      paste(delta, fmt_interval(r$CI95_lower, r$CI95_upper),
            fmt_interval(r[[paste0(adjusted, "_lower")]], r[[paste0(adjusted, "_upper")]]),
            sep = "\n")
    })
    result <- data.frame(group = as.character(group), values, check.names = FALSE)
    names(result)[1L] <- if (by_size) "Training size" else "Held-out layer"
    result
  })
}

# S9 compares the regression and GRAF. S13 compares matched random forests.
forest_comparisons <- function(root) {
  paired <- read_input(root, "generated/group_holdout/S9_graf_intervals.csv")
  matched <- read_input(root, "generated/group_holdout/S13_matched_forests.csv")
  layers <- paste0("Conv", 1:3)
  s9 <- blocks(c(layers, "Conv1-3"), function(layer) {
    do.call(rbind, lapply(names(dataset_labels), function(ds) {
      r <- one_row(paired, dataset = ds, held_out_group4_layer = layer)
      data.frame(Holdout = if (layer == "Conv1-3") "64/152" else layer,
                 Dataset = dataset_labels[[ds]],
                 "RMSE Topology" = fmt_number(r$RMSE_topology_pp),
                 "RMSE GRAF" = fmt_number(r$RMSE_GRAF_pp),
                 "\u0394RMSE" = fmt_number(r$delta_GRAF_minus_topology_pp),
                 "95% CI" = fmt_interval(r$CI95_lower, r$CI95_upper),
                 "Adjusted CI" = fmt_interval(r$Bonferroni95_lower, r$Bonferroni95_upper),
                 check.names = FALSE)
    }))
  })
  s13 <- blocks(layers, function(layer) {
    do.call(rbind, lapply(names(dataset_labels), function(ds) {
      r <- one_row(matched, dataset = ds, layer = layer)
      data.frame(Layer = layer, Dataset = dataset_labels[[ds]],
                 "Random forest with topological metrics" = fmt_number(r$topology_rf_rmse_pp),
                 "Random forest with GRAF features" = fmt_number(r$graf_rf_rmse_pp),
                 Difference = fmt_number(r$graf_minus_topology_rmse_pp), check.names = FALSE)
    }))
  })
  list(Table_S9 = s9, Table_S13 = s13)
}

ranking_tables <- function(root) {
  scores <- read_input(root, "ranking/generated/table5_s11_rank_metrics.csv")
  paired <- read_input(root, "ranking/generated/s12_spearman_intervals.csv")
  top <- read_input(root, "ranking/generated/s16_top_five.csv")
  s11 <- by_dataset(rank_labels, "Model or indicator", function(ds, key) {
    r <- one_row(scores, dataset = ds, method = key)
    paste(fmt_number(r$spearman_rho), fmt_number(r$kendall_tau_b), sep = " / ")
  })
  s12 <- by_dataset(rank_labels[4:7], "Proxy", function(ds, key) {
    r <- one_row(paired, dataset = ds, proxy = key)
    paste(fmt_number(r$delta_rho), fmt_interval(r$percentile_lower, r$percentile_upper),
          fmt_interval(r$bonferroni_lower, r$bonferroni_upper), sep = "\n")
  })
  s16 <- by_dataset(rank_labels, "Model or indicator", function(ds, key) {
    r <- one_row(top, dataset = ds, method = key)
    paste(fmt_number(r$top_five_overlap), fmt_number(r$regret_pp), sep = " / ")
  })
  list(Table_S11 = s11, Table_S12 = s12, Table_S16 = s16)
}

build_supplement <- function(root) {
  if (!file.exists(file.path(root, "ranking/generated/s12_spearman_intervals.csv"))) {
    stop("No completed run found. Set options(cnn.recompute = TRUE) and run the script again.")
  }
  balance <- read_input(root, "generated/descriptives/S01_holdout_balance.csv")
  s1 <- balance[c("layer", "kernel3", "kernel5", "group1", "group2", "group4")]
  names(s1) <- c("Layer", "3 \u00d7 3 kernel", "5 \u00d7 5 kernel", "1 group", "2 groups", "4 groups")
  ablation <- read_input(root, "generated/regression/ablation.csv")
  steps <- c(degree_only = "x", degree_quadratic = "x + x\u00b2",
             degree_quadratic_entropy = "x + x\u00b2 + Hnorm",
             topology_three = "x + x\u00b2 + Hnorm + r")
  s4 <- by_dataset(steps, "Model terms", function(ds, key) {
    r <- one_row(ablation, dataset = ds, model = key)
    paste0(fmt_number(r$cv_rmse_pp_mean), " \u00b1 ", fmt_number(r$cv_rmse_pp_sd),
           "\n", fmt_number(r$rmse_pp))
  })

  nested <- read_input(root, "generated/regression/nested_cv_current.csv")
  selected <- c(model_labels[1], selected_architecture = "Selected architectural model",
                selected_architecture_topology = "Selected architectural model + topology")
  s5 <- by_dataset(selected, "Model", function(ds, key) {
    r <- one_row(nested, dataset = ds, model = key)
    paste(fmt_number(r$rmse_pp_mean), "\u00b1", fmt_number(r$rmse_pp_sd))
  })
  transfer <- read_input(root, "generated/regression/frozen_cifar100_transfer.csv")
  s6 <- by_dataset(rank_labels[1:3], "Model", function(ds, key) {
    fmt_number(one_row(transfer, dataset = ds, model = key)$spearman)
  })
  sizes <- read_input(root, "generated/regression/paired_intervals_rmse.csv")
  layers <- read_input(root, "generated/group_holdout/S8_intervals.csv")
  curve <- read_input(root, "generated/S10_graf_comparison.csv")
  n <- c("30", "50", "80", "162")
  s10 <- by_dataset(setNames(n, n), "Training set size", function(ds, key) {
    r <- one_row(curve, dataset = ds, n_train = key)
    paste(fmt_number(r$topology_ols_rmse_pp), fmt_number(r$graf_rf_rmse_pp), sep = " / ")
  })
  all_layers <- read_input(root, "generated/group_holdout/S14_all_layers_regression.csv")
  s14 <- by_dataset(model_labels[2:5], "Model", function(ds, key) {
    fmt_number(one_row(all_layers, dataset = ds, model = key)$RMSE_pp)
  })
  absolute <- read_input(root, "generated/regression/holdout_absolute_162_54.csv")
  measures <- c(rmse = "RMSE (percentage points)", mae = "MAE (percentage points)",
                predictive_r2 = "Predictive R\u00b2", spearman = "Spearman\u2019s \u03c1")
  s15 <- by_dataset(measures, "Measure", function(ds, key) {
    r <- one_row(absolute, dataset = ds)
    paste(fmt_number(r[[paste0(key, "_value")]]),
          fmt_interval(r[[paste0(key, "_lower")]], r[[paste0(key, "_upper")]]), sep = "\n")
  })
  repeated <- read_input(root, "generated/regression/repeated_cv_current.csv")
  s17 <- by_dataset(model_labels, "Model", function(ds, key) {
    r <- one_row(repeated, dataset = ds, model = key)
    paste0(fmt_number(r$cv_rmse_pp_mean), " \u00b1 ", fmt_number(r$cv_rmse_pp_sd),
           "\n", fmt_number(r$holdout_rmse_pp))
  })
  description <- read_input(root, "generated/descriptives/S18_test_accuracy_variability.csv")
  statistics <- c(
    mean_accuracy_pct = "Mean test accuracy (%)",
    min_mean_accuracy_pct = "Minimum mean test accuracy (%)",
    max_mean_accuracy_pct = "Maximum mean test accuracy (%)",
    sd_architecture_means_pp = "SD of mean accuracy across architectures",
    mean_within_architecture_sd_pp = "Mean within-architecture SD of accuracy",
    rms_estimated_se_five_run_mean_pp = "RMS of the standard errors of the five-run means"
  )
  s18 <- by_dataset(statistics, "Measure", function(ds, key) {
    fmt_number(one_row(description, dataset = ds)[[key]])
  })
  c(list(Table_S1 = s1, Table_S2 = zcp_protocol(root)), coefficient_tables(root),
    list(Table_S4 = s4, Table_S5 = s5, Table_S6 = s6,
         Table_S7 = difference_table(sizes, c(30L, 50L)),
         Table_S7_continued = difference_table(sizes, c(80L, 162L)),
         Table_S8 = difference_table(layers), Table_S10 = s10, Table_S14 = s14,
         Table_S15 = s15, Table_S17 = s17, Table_S18 = s18),
    forest_comparisons(root), ranking_tables(root))
}
