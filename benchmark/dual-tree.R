# Reproduce the three-cluster dual-tree benchmark in README.Rmd.
# Run once per installed revision with single-threaded BLAS.
# Rscript --vanilla benchmark/dual-tree.R label results.rds 15000,49152 1,2,4 9
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) == 5L)
parse_counts <- function(value) {
  counts <- as.integer(x = strsplit(x = value, split = ",", fixed = TRUE)[[1L]])
  stopifnot(length(x = counts) > 0L, all(counts > 0L))
  counts
}
sizes <- parse_counts(value = args[[3L]])
threads <- parse_counts(value = args[[4L]])
reps <- parse_counts(value = args[[5L]])
stopifnot(length(x = reps) == 1L, all(sizes %% 3L == 0L))

make_points <- function(n) {
  set.seed(seed = 42452654L)
  centers <- .75 * matrix(data = c(-1, -1, 1, 1, -1, 1), nrow = 3L)
  factor <- diag(x = c(.5, .25))
  groups <- lapply(X = seq_len(length.out = nrow(x = centers)), FUN = function(i) {
    z <- matrix(data = rnorm(n = 2L * n / 3L), nrow = 2L)
    crossprod(x = factor, y = z) + centers[i, ]
  })
  X <- do.call(what = cbind, args = groups)
  ws <- exp(x = rnorm(n = ncol(x = X)))
  list(X = X, ws = ws / sum(ws))
}

measure <- function(n) {
  data <- make_points(n = n)
  evaluate <- function(n_threads) {
    mssm:::FSKA(
      X = data$X, ws = data$ws, Y = data$X, N_min = 10L, eps = 5e-3,
      n_threads = n_threads)
  }

  reference <- evaluate(n_threads = 1L)
  timings <- lapply(X = threads, FUN = function(n_threads) {
    warmup <- evaluate(n_threads = n_threads)
    stopifnot(isTRUE(x = all.equal(target = reference, current = warmup,
                                   tolerance = 1e-12)))
    elapsed <- replicate(n = reps, expr = system.time(
      expr = invisible(evaluate(n_threads = n_threads)), gcFirst = FALSE
    )[["elapsed"]])
    times <- quantile(x = elapsed, probs = c(.25, .5, .75), names = FALSE)
    data.frame(points = n, threads = n_threads,
               lower = times[1L], median = times[2L], upper = times[3L])
  })

  list(timings = do.call(what = rbind, args = timings), weights = reference)
}

measurements <- lapply(X = sizes, FUN = measure)
report <- list(
  label = args[[1L]], sizes = sizes, threads = threads,
  library = find.package(package = "mssm"),
  blas_threads = Sys.getenv(x = c("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")),
  session = sessionInfo(), measurements = measurements)
print(x = do.call(what = rbind,
                  args = lapply(X = measurements, FUN = `[[`, "timings")))
saveRDS(object = report, file = args[[2L]])
