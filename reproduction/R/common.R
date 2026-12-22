# Shared labels, table formatting and validation. Requires only base R.
dataset_labels <- c(cifar10 = "CIFAR-10", cifar100 = "CIFAR-100", svhn = "SVHN")
model_labels <- c(
  topology_three = "Topology only",
  parameters = "Parameters", parameters_topology = "Parameters + Topology",
  macs = "MAC", macs_topology = "MAC + Topology",
  kernels_groups = "Kernels and Groups",
  kernels_groups_topology = "Kernels and Groups + Topology",
  broad_architecture = "Broader Architectural",
  broad_architecture_topology = "Broader Architectural + Topology",
  zcp4 = "ZCP4", zcp4_topology3 = "ZCP4 + Topology"
)
rank_labels <- c(model_labels[c("topology_three", "kernels_groups", "kernels_groups_topology")],
                 NASWOT = "NASWOT", SNIP = "SNIP", GraSP = "GraSP", SynFlow = "SynFlow",
                 NASGraph = "NASGraph", GRAF = "GRAF")

read_input <- function(root, path, ...) {
  read.csv(file.path(root, path), check.names = FALSE, stringsAsFactors = FALSE,
           encoding = "UTF-8", ...)
}

read_reference <- function(root, name) {
  read_input(root, file.path("reference", paste0(name, ".csv")),
             colClasses = "character", na.strings = character())
}

# Guard against missing or duplicated model/dataset/split combinations.
one_row <- function(data, ...) {
  key <- list(...)
  stopifnot(length(key) > 0, all(names(key) %in% names(data)), !anyNA(key))
  keep <- rep(TRUE, nrow(data))
  for (field in names(key)) keep <- keep & data[[field]] == key[[field]]
  if (sum(keep) != 1L) {
    stop("Expected one row for ", paste(names(key), unlist(key), sep = "=", collapse = ", "))
  }
  data[keep, , drop = FALSE]
}

# Preserve small nonzero confidence limits and the mathematical minus sign.
fmt_number <- function(x, digits = 3L) {
  stopifnot(is.numeric(x), all(is.finite(x)))
  places <- ifelse(x != 0 & round(x, digits) == 0, max(digits, 5L), digits)
  sub("^-", "\u2212", sprintf(paste0("%.", places, "f"), x))
}

fmt_interval <- function(lower, upper, digits = 3L) {
  stopifnot(all(lower <= upper))
  paste0("[", fmt_number(lower, digits), " to ", fmt_number(upper, digits), "]")
}

# Format reported values independently of the reference CSVs.
by_dataset <- function(labels, first_column, cell) {
  result <- data.frame(label = unname(labels), check.names = FALSE)
  names(result)[1L] <- first_column
  for (ds in names(dataset_labels)) {
    result[[dataset_labels[[ds]]]] <- vapply(names(labels), function(key) {
      cell(ds, key)
    }, character(1L), USE.NAMES = FALSE)
  }
  result
}

run_checked <- function(executable, args) {
  status <- system2(executable, shQuote(args))
  if (status != 0L) stop("Command failed (status ", status, "): ", paste(args, collapse = " "))
}

r_executable <- function() {
  file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")
}

verify_table <- function(actual, expected, name) {
  if (!identical(dim(actual), dim(expected)) ||
      !identical(enc2utf8(names(actual)), enc2utf8(names(expected)))) {
    stop(name, " has unexpected dimensions or column names.")
  }
  for (j in seq_along(actual)) {
    a <- enc2utf8(as.character(actual[[j]]))
    b <- enc2utf8(expected[[j]])
    bad <- which(is.na(a) | a != b)
    if (length(bad)) {
      i <- bad[1L]
      stop(name, ", row ", i, ", column ", names(actual)[j], ": computed '", a[i],
           "', expected '", b[i], "'.")
    }
  }
  invisible(TRUE)
}

# Check every cell before writing any of the display tables.
publish_tables <- function(root, tables, group) {
  index <- read_reference(root, "captions")
  is_supp <- startsWith(index$object, "Table_S")
  index <- index[is_supp == (group == "supplementary"), , drop = FALSE]
  stopifnot(!anyDuplicated(names(tables)), setequal(names(tables), index$object))
  tables <- tables[index$object]
  for (name in names(tables)) verify_table(tables[[name]], read_reference(root, name), name)
  dest <- file.path(root, "generated", "tables", group)
  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  write_table <- function(x, file) {
    write.csv(x, file.path(dest, paste0(file, ".csv")), row.names = FALSE,
              fileEncoding = "UTF-8", na = "")
  }
  write_table(index, "captions")
  for (name in names(tables)) {
    write_table(tables[[name]], name)
    message(name, "  ", index$title[match(name, index$object)])
  }
  message("All cells verified. Tables saved in ", normalizePath(dest, winslash = "/"))
  list(tables = tables, captions = index)
}

# Evaluate in a private environment, restoring the caller's settings on exit.
run_project <- function(root, group, recompute = TRUE) {
  old_options <- options(OutDec = ".")
  on.exit(options(old_options), add = TRUE)
  if (!l10n_info()[["UTF-8"]]) {
    old_ctype <- Sys.getlocale("LC_CTYPE")
    on.exit(Sys.setlocale("LC_CTYPE", old_ctype), add = TRUE)
    Sys.setlocale("LC_CTYPE", if (.Platform$OS.type == "windows") ".UTF-8" else "C.UTF-8")
  }
  if (group == "main") {
    source(file.path(root, "R", "main.R"), local = TRUE)
    tables <- build_main(root)
  } else {
    source(file.path(root, "R", "supplement.R"), local = TRUE)
    if (recompute) run_analysis(root)
    tables <- build_supplement(root)
  }
  publish_tables(root, tables, group)
}
