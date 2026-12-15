# Independent reconstruction of primary errors, intervals, and discordant
# detections. One input block is 25 full maps. See recheck.py for the layout.
args <- commandArgs(TRUE)
stopifnot(length(args) == 3L)
design <- args[[1L]]
folder <- args[[2L]]
stopifnot(design %in% c("block40", "block28"))
d <- if (design == "block40") c(2, 40) else c(1, 28)
lag <- 1:24
time <- lag * d[1]
peak <- function(tau, hz) exp(-time / tau) * cos(2 * pi * hz * time)
# The generating code uses a hand-written ARMA formula and the impulse
# response of the AR(6) filter. Here stats supplies both correlations.
truth <- cbind(white = 0, moderate = .4 ^ lag,
    arma = ARMAacf(.45, .25, lag.max = 24)[-1],
    persistent = .9 ^ lag, mixed_drift = .6 * exp(-time / 3) + .4 * exp(-time / 50),
    breathing = .3 * exp(-time / 4) + .25 * peak(12, .286),
    near_task = .35 * exp(-time / 5) + .30 * peak(18, 1 / d[2] + .0017),
    order_six = ARMAacf(c(.57, -.22, .13, -.10, .12, -.18), lag.max = 24)[-1],
    pink = rowMeans(exp(-outer(time, exp(seq(log(.2), log(200), length.out = 24)), "/"))))
stopifnot(identical(dim(truth), c(24L, 9L)))
rho <- as.numeric(truth[, rep(1:9, each = 6)])
fitted <- c("AFNI", "FILM", "SPM-AR", "SPM-FAST", "REML", "REML-wide",
            "voxel-AR6", "local-AR1", "local-AR6", "FAST-Rust", "shared-shape",
            "nonspatial", "library", "adaptive", "Nilearn-AR1", "Nilearn-AR6",
            "smoothed-YW6")
all.methods <- c("oracle", fitted, "directional-base", "directional", "envelope",
                 "fixed", "population")
method.count <- length(all.methods)
cells <- expand.grid(effect = c("null", "active"), position = c("interior", "edge", "island"),
                     noise = colnames(truth), method = all.methods, stringsAsFactors = FALSE)
score <- penalty <- matrix(NA_real_, 5000, length(fitted), dimnames = list(NULL, fitted))
sent <- cover <- reject <- mismatch <- width <- matrix(0, 54, method.count)
pipe <- file("stdin", open = "rb")
getarray <- function(dims) {
    values <- readBin(pipe, "double", n = prod(dims), endian = "little")
    stopifnot(length(values) == prod(dims))
    array(values, dims)
}
critical <- function(df) {
    values <- unique(as.vector(df))
    array(qt(.975, values)[match(df, values)], dim(df))
}
for (i in seq(1, 5000, 25)) {
    data <- getarray(c(27, 54, 17, 25))
    oracle <- getarray(c(3, 54, 25))
    shift <- getarray(c(54, 25))
    unit <- getarray(c(54, 25))
    previous <- getarray(c(2, 54, 5, 25))
    stopifnot(max(abs(shift / unit - rep(c(0, 2.8), 27))) < 1e-12)
    squared <- (data[4:27, , , ] - rho) ^ 2
    loss <- matrix(colMeans(matrix(squared, 24)), 54)
    ix <- i + 0:24
    score[ix, ] <- t(matrix(colMeans(loss, na.rm = TRUE), 17))
    loss[!is.finite(loss)] <- 1
    penalty[ix, ] <- t(matrix(colMeans(loss), 17))
    center <- half <- array(NA_real_, c(54, method.count, 25))
    center[, 1, ] <- oracle[1, , ]
    half[, 1, ] <- oracle[2, , ] * critical(oracle[3, , ])
    center[, 2:18, ] <- data[1, , , ]
    half[, 2:18, ] <- data[2, , , ] * critical(data[3, , , ])
    center[, 19:23, ] <- previous[1, , , ]
    half[, 19:23, ] <- previous[2, , , ]
    valid <- is.finite(center) & is.finite(half) & half > 0
    accepted <- valid & (abs(center - c(shift[, rep(1:25, each = method.count)])) <= half)
    detected <- valid & (abs(center) > half)
    sent <- sent + rowSums(valid, dims = 2)
    cover <- cover + rowSums(accepted, dims = 2)
    reject <- reject + rowSums(detected, dims = 2)
    same <- detected[, rep(1, method.count), ] == detected
    mismatch <- mismatch + rowSums(!same, dims = 2)
    half[!valid] <- 0
    width <- width + rowSums(half / c(unit[, rep(1:25, each = method.count)]), dims = 2)
}
stopifnot(length(readBin(pipe, "raw", 1)) == 0L)
close(pipe)

data <- read.csv(file.path(folder, paste0(design, "-intervals.csv")))
extra <- read.csv(file.path(folder, "supplement-intervals.csv"))
data <- rbind(data, extra[extra$task == design & extra$method %in% fitted[15:17], ])
tag <- function(x) with(x, paste(noise, position, effect, method))
stopifnot(nrow(data) == nrow(cells), !anyDuplicated(tag(data)), setequal(tag(cells), tag(data)))
data <- data[match(tag(cells), tag(data)), ]
n <- 5000L
stopifnot(all(data$attempts == n), all(data$delivered == sent), all(data$covered == cover),
          all(data$rejected == reject), all(sent > 0))
# Match original widths after scaling each series by its own true effect SD.
relative <- sweep(width / sent, 1, width[, 1] / sent[, 1], "/")
width.error <- max(abs(relative - data$width_ratio))
# Paired difference in two binary decisions is +1, 0, or -1. Its squared
# sum is exactly the number of discordant decisions.
delta <- (reject[, 1] - reject) / n
se <- sqrt((mismatch - n * delta ^ 2) / (n - 1) / n)
bound <- delta + qt(.975, n - 1) * se
gap.error <- max(abs(bound - data$gap_hi), abs(delta - data$oracle_minus_reject))
stopifnot(width.error < 1e-10, gap.error < 1e-10)
limits <- function(x, trials) {
    suppressWarnings(prop.test(x, trials, conf.level = .95, correct = FALSE)$conf.int)
}
band <- function(x, trials) mapply(limits, c(x), c(trials))
conditional <- band(cover, sent)
joint <- band(cover, n)
fail <- band(n - sent, n)[2, ]
inside <- function(a) a[1, ] >= .93 & a[2, ] <= .97
pass <- inside(conditional) & inside(joint) & fail <= .01
both <- apply(matrix(pass & rep(pass[1:54], method.count), 2), 2, all)
power <- c(bound[seq(2, 54, by = 2), ]) <= .10
stopifnot(all(pass == data$endpoint_pass), all(rep(both, each = 2) == data$both_effects_pass),
          all(rep(power, each = 2) == data$power_cost_pass))
wilson.error <- max(abs(conditional[1, ] - data$coverage_lo), abs(conditional[2, ] - data$coverage_hi),
                    abs(joint[1, ] - data$joint_lo), abs(joint[2, ] - data$joint_hi),
                    abs(fail - data$failure_hi))
stopifnot(wilson.error < 1e-10)
f <- gzfile(file.path(folder, paste0(design, "-maps.csv.gz")), "rt")
maps <- read.csv(f, check.names = FALSE)
close(f)
base <- fitted[1:14]
stopifnot(nrow(maps) == n, !anyDuplicated(maps$input))
acf.error <- max(abs(score[, base] - as.matrix(maps[paste0("acf_", base)])),
                 abs(penalty[, base] - as.matrix(maps[paste0("penalized_", base)])))
ext <- jsonlite::read_json(file.path(folder, "supplement-results.json"))[[design]]$estimation
for (m in fitted[15:17]) {
    acf.error <- max(acf.error, abs(mean(score[, m]) - ext[[m]]$acf$estimate),
                     abs(mean(penalty[, m]) - ext[[m]]$penalized$estimate))
}
stopifnot(acf.error < 1e-10)
count <- function(k) setNames(as.list(colSums(matrix(k, 27))), all.methods)
out <- list(design = design, R = R.version.string, maps = n, endpoint_cells = nrow(data),
            interval_attempts = n * nrow(data), acf_attempts = n * 54 * length(fitted),
            max_error = list(autocorrelation = acf.error, width = width.error,
                             paired_gap = gap.error, wilson = wilson.error),
            coverage = count(both), with_power = count(both & power))
jsonlite::write_json(out, args[[3]], auto_unbox = TRUE, digits = 16)
cat(design, "R verified", out$interval_attempts, "interval attempts and", out$acf_attempts,
    "ACF sequences. Maximum difference", max(unlist(out$max_error)), "\n")
