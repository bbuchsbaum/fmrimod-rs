# Rebuild the independent CompCor and GLS fixture with the pinned fmriphysio
# checkout as the first argument and an output JSON path as the second.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L, requireNamespace("jsonlite", quietly = TRUE))
reference <- normalizePath(args[[1]])
revision <- system2("git", c("-C", shQuote(reference), "rev-parse", "HEAD"), stdout = TRUE)
stopifnot(identical(revision, "ca7e0f0dd29551b495f1050a1fdb2171dcf1ee35"))
files <- file.path(reference, "R", c("compcor.R", "extractors.R", "utils_matrix.R"))
hashes <- sub(" .*", "", system2("shasum", c("-a", "256", shQuote(files)), stdout = TRUE))
stopifnot(identical(hashes, c(
  "83b66f265082a598b783f968fdf3d628a1e4891d79f4ded5a38f0797df9f2c3f",
  "6fff7777c750ff928f594763d202a374e3a9e4ab33ca0612dd8767076b5e651f",
  "ecb09461a805f349b72f5aa51625db8fec26e94dc0f59e0034dda6563b4f92f3"
)))
for (path in files) source(path)

n <- 36L
t <- seq_len(n)
q <- qr.Q(qr(cbind(1, t, sin(t / 3), cos(t / 5), sin(t / 2), cos(t / 1.6))))
task <- 0.5 * q[, 3] + sqrt(0.75) * q[, 5]
x <- cbind(
  sapply(1:20, function(j) 100 + j / 30 * t + j / 8 * task +
           sqrt(j) * q[, 3] + j / 9 * q[, 4] + (1 + j / 13) * q[, 6]),
  100 + outer(q[, 3], 2:7) + outer(q[, 4], c(1, 1, 2, -2, -1, -1))
)
baseline <- cbind(t, cos(pi * (t - 0.5) / n))
base <- cbind(1, task, baseline)
ref <- function(mode) {
  fit <- compcor_denoise(
    x, tr = 2, mode = mode, n_comp = 2L, mask = 1:20,
    nuisance_mask = if (mode == "acompcor") 21:26 else NULL,
    top_var_n = if (mode == "tcompcor") 5L else NULL,
    pre_highpass = "dct", highpass_hz = 1 / 100,
    orientation = "time_by_voxels", svd_engine = "svd"
  )
  stopifnot(fit$diagnostics$highpass$n_regressors == 2L)
  design <- cbind(base, fit$regressors)
  result <- lm.fit(design, x[, 1:20])
  variance <- diag(chol2inv(chol(crossprod(design))))[2] *
    colSums(result$residuals^2) / result$df.residual
  list(
    reference = which(fit$nuisance_voxels) - 1L,
    scores = fit$regressors,
    singular_values = fit$diagnostics$singular_values,
    task_beta = result$coefficients[2, ],
    task_var = variance,
    rank = result$rank, df = result$df.residual
  )
}

# Independent selected stationary GLS. Form the covariance on original scan
# indices and use direct residualization, SVD and a dense Cholesky solve.
lengths <- c(19L, 17L)
run <- rep(1:2, lengths)
keep <- setdiff(t, c(3, 7, 8, 23, 29, 33))
phi <- c(0.4, -0.2)
z <- matrix(0, n, 4L)
V <- matrix(0, length(keep), length(keep))
selected_base <- cbind(run == 1, run == 2, task, t * (run == 1), t * (run == 2))
for (j in 1:2) {
  position <- which(run[keep] == j)
  rows <- keep[position]
  residual <- qr.resid(qr(cbind(1, t[rows])), x[rows, 21:26])
  residual <- sweep(residual, 2, sqrt(colSums(residual^2)), "/")
  z[rows, ((2*j - 1):(2*j))] <- svd(residual, nu = 2, nv = 0)$u * sqrt(length(rows) - 1L)
  V[position, position] <- phi[j]^abs(outer(rows, rows, "-")) / (1 - phi[j]^2)
}
L <- t(chol(V))
X <- forwardsolve(L, cbind(selected_base, z)[keep, ])
Y <- forwardsolve(L, x[keep, 1:20])
fit <- lm.fit(X, Y)
variance <- diag(chol2inv(chol(crossprod(X))))[3] *
  colSums(fit$residuals^2) / fit$df.residual
selected <- list(lengths = lengths, rows = keep - 1L, phi = phi,
                 design = selected_base, task_beta = fit$coefficients[3, ],
                 task_var = variance, rank = fit$rank, df = fit$df.residual)

# An independent leave-one-run-out prediction oracle. Use a fixed anatomical
# reference and a single shared task coefficient, plus polynomial drift.
cv_source <- x
for (j in 1:20) {
  cv_source[, j] <- 100 + t * j / 40 + (0.5 + j / 40) * task +
    ifelse(run == 1, 1.3, -0.8) * (1 + j / 60) * q[, 3] +
    (0.4 + j / 200) * q[, 6]
}
cv_pcs <- matrix(0, n, 4)
for (fold in 1:2) {
  held <- which(run == fold)
  B <- qr(cbind(1, t[held]))
  nuisance <- qr.resid(B, cv_source[held, 21:26])
  nuisance <- scale(nuisance, center = FALSE, scale = TRUE)
  cv_pcs[held, (2 * fold - 1):(2 * fold)] <- svd(nuisance)$u[, 1:2] * sqrt(length(held) - 1)
}
cv_scores <- lapply(0:2, function(k) {
  columns <- if (k == 0) integer() else c(seq_len(k), 2 + seq_len(k))
  design <- cbind(selected_base, cv_pcs[, columns, drop = FALSE])
  denom <- error <- numeric(20)
  for (fold in 1:2) {
    held <- which(run == fold)
    train <- which(run != fold)
    b <- lm.fit(design[train, ], cv_source[train, 1:20])$coefficients[3, ]
    projection <- qr(cbind(1, t[held]))
    target <- qr.resid(projection, cv_source[held, 1:20])
    prediction <- qr.resid(projection, outer(task[held], b))
    denom <- denom + colSums(target^2)
    error <- error + colSums((target - prediction)^2)
  }
  median(1 - error / denom)
})
cv_scores <- unlist(cv_scores)
gain <- cv_scores - cv_scores[1]
chosen <- which(gain >= 0.95 * max(gain))[1] - 1L
stopifnot(chosen >= 1L, cv_scores[chosen + 1L] > cv_scores[1])
columns <- c(seq_len(chosen), 2 + seq_len(chosen))
cv_design <- cbind(selected_base, cv_pcs[, columns, drop = FALSE])
cv_fit <- lm.fit(cv_design, cv_source[, 1:20])
cv_var <- diag(chol2inv(chol(crossprod(cv_design))))[3] *
  colSums(cv_fit$residuals^2) / cv_fit$df.residual
rank_selection <- list(
  source = cv_source, medians = cv_scores, chosen = chosen,
  task_beta = cv_fit$coefficients[3, ], task_var = cv_var,
  rank = cv_fit$rank, df = cv_fit$df.residual
)

jsonlite::write_json(list(
  provider = list(revision = revision, R = R.version.string,
                  sha256 = as.list(setNames(hashes, basename(files)))),
  source = x, baseline = baseline, design = base,
  anatomical = ref("acompcor"), temporal = ref("tcompcor"), selected = selected,
  rank_selection = rank_selection
), args[[2]], digits = NA, auto_unbox = TRUE, pretty = FALSE)
