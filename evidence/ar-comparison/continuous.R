# Reconstruct complete trajectories from the stationary process covariance.
# This reference uses neither partial autocorrelations nor sequential startup.
options(digits=17)
ar <- as.matrix(read.table("ar.txt"))
z <- as.matrix(read.table("z.txt"))
acf <- t(apply(ar, 1, function(p) unname(stats::ARMAacf(ar=p, lag.max=nrow(z)-1))))
y <- sapply(seq_len(ncol(z)), function(j) {
  drop(crossprod(chol(toeplitz(acf[j, ])), z[, j]))
})
write.table(acf[,1:25], "acf.txt", row.names=FALSE, col.names=FALSE)
write.table(y, "samples.txt", row.names=FALSE, col.names=FALSE)
