# Run from the repository root. Independent dense projection, ARMAacf and GLS.
source_path <- "evidence/ar-comparison/spatial.R"
set.seed(121290)
runs <- c(62L, 70L)
take <- setdiff(seq_len(sum(runs)), c(3L, 10L, 11L, 50L, 68L, 70L, 102L))
run <- rep(1:2, runs)[take]
X <- cbind(run == 1, run == 2, sin(take / 7), cos(take / 13))
n <- nrow(X)
Y <- matrix(rnorm(n * 12), n)
for (j in seq_len(ncol(Y))) {
    Y[,j] <- (as.numeric(filter(Y[,j], .25+j/40, method="recursive")) +
               .7 * X[,4] + rnorm(1)) * j
}
w <- c(3, 2, rep(1, 10))
R <- diag(n) - tcrossprod(qr.Q(qr(X)))
Z <- R %*% Y
S <- tcrossprod(sweep(Z, 2, sqrt(w / sum(w) / colSums(Z^2)), "*"))
cases <- function(restart, order) {
    g <- if (restart) cumsum(c(TRUE, diff(take)!=1 | diff(run)!=0)) else run
    same <- outer(g,g,"==")
    delta <- abs(outer(take,take,"-"))
    indices <- lapply(0:16, function(k) same & delta==k)
    average <- function(B) vapply(indices, function(I) mean(B[I]), 0.)
    A <- sapply(indices, function(B) average(R %*% B %*% R))
    gamma <- solve(A, average(S))
    phi <- solve(toeplitz(gamma[seq_len(order)]), gamma[1+seq_len(order)])
    rho <- unname(ARMAacf(ar=phi, lag.max=max(delta)))
    C <- matrix(rho[1+delta],n) * same
    stopifnot(max(abs(rho[1:(order+1)] - gamma[1:(order+1)]/gamma[1])) < 1e-10)
    W <- solve(C)
    V <- solve(crossprod(X,W%*%X))
    b <- V %*% crossprod(X,W%*%Y)
    r <- Y-X%*%b
    se <- sqrt(V[4,4] * colSums(r*(W%*%r)) / (n-ncol(X)))
    list(restart=restart, order=order, phi=phi, rho=rho, beta=b[4,], se=se)
}
out <- list(source=source_path, sha256=digest::digest(file=source_path,algo="sha256"),
            R=R.version.string, X=X, Y=Y, kept=take-1L, weights=w,
            cases=list(cases(FALSE,1),cases(FALSE,6),cases(TRUE,6),cases(FALSE,10)))
jsonlite::write_json(out,"crates/fmri-reg/tests/fixtures/spatial.json",
                     auto_unbox=TRUE, digits=17, pretty=TRUE)
