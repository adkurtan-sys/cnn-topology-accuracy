# An architecture's mean test accuracy has denominator 5 x 10,000. Its integer
# numerator preserves ties that can disappear in the mean of the stored floats.
observed_hits <- function(data, measured, seeds = c(11L, 22L, 33L, 44L, 55L)) {
  test_size <- 10000L
  keys <- c("dataset", "architecture_id")
  stopifnot(nrow(data) > 0L, all(c(keys, "accuracy_pct") %in% names(data)),
            all(c(keys, "seed", "test_acc") %in% names(measured)),
            !anyNA(data[keys]), !anyNA(measured[keys]))
  key <- function(x) paste(x$dataset, x$architecture_id, sep = "|")
  ids <- key(data)
  stopifnot(!anyDuplicated(ids), length(seeds) == 5L, !anyDuplicated(seeds),
            nrow(measured) == nrow(data) * length(seeds),
            setequal(measured$seed, seeds), !anyNA(measured$seed))

  accuracies <- vapply(seeds, function(seed) {
    runs <- measured[measured$seed == seed, ]
    index <- match(ids, key(runs))
    stopifnot(nrow(runs) == nrow(data), !anyNA(index))
    if ("split" %in% names(data)) stopifnot(identical(runs$split[index], data$split))
    runs$test_acc[index]
  }, numeric(nrow(data)))
  hits <- round(accuracies * test_size)
  # The maximum rounding error of a float32 proportion in [0, 1] is 2^-25.
  stopifnot(all(is.finite(accuracies)), all(accuracies >= 0 & accuracies <= 1),
            max(abs(accuracies - hits / test_size)) <= 2^-25 + .Machine$double.eps,
            max(abs(100 * rowMeans(accuracies) - data$accuracy_pct)) < 1e-8)
  as.integer(rowSums(hits))
}
