# R_LIBS=/path/to/fresh/library Rscript scripts/generate_rank_ar.R /path/to/provider.tar
# Use git archive ca27f2772bb4675573fae717a992c993c2f986c8 of fmriAR for the install.
library(fmriAR)
library(jsonlite)
archive <- commandArgs(TRUE)[1]
sha <- function(path) strsplit(system2("shasum", c("-a", "256", shQuote(path)), stdout=TRUE), " ")[[1]][1]
stopifnot(normalizePath(find.package("fmriAR")) == normalizePath(file.path(Sys.getenv("R_LIBS"), "fmriAR")))
provider <- list(commit="ca27f2772bb4675573fae717a992c993c2f986c8",
                 archive_sha256=sha(archive), version=as.character(packageVersion("fmriAR")),
                 binary_sha256=sha(system.file("libs", "fmriAR.so", package="fmriAR")),
                 generator_sha256=sha("scripts/generate_rank_ar.R"), R=R.version.string)
t <- 0:159
u <- (-1)^(t %/% 4)
w <- (-1)^(t %/% 8)
y <- sapply(0:7, function(f) .7*w + sin(.31*t+.1*f) + .4*cos(.931*t+.7*f))
cases <- list()
for (rank in 2:3) {
    # Analytic retained spaces, independent of the ill-conditioned SVD.
    x <- cbind(1,u,w)[,seq_len(rank)]
    residuals <- qr.resid(qr(x),y)
    for (p in 1:2) {
        plan <- fit_noise(resid=residuals, runs=rep(1L,160), p=p, p_max=p,
                          pooling="run", design=x, correction_max_lag=10L, exact_first="none")
        phi <- unname(plan$phi[[1]])
        # Stationary innovation-variance-one covariance. Dense Cholesky + QR.
        rho <- ARMAacf(ar=phi,lag.max=159)
        cov <- toeplitz(rho)/(1-sum(phi*rho[1+seq_len(p)]))
        lower <- t(chol(cov))
        q <- qr(forwardsolve(lower,x))
        yw <- forwardsolve(lower,y)
        df <- nrow(x)-q$rank
        variance <- colSums(qr.resid(q,yw)^2)/df
        effect <- qr.coef(q,yw)[2,]
        se <- sqrt(variance * chol2inv(qr.R(q))[2,2])
        cases[[length(cases)+1L]] <- list(rank=rank, order=p, phi=phi, df=df, effect=effect,
                                          se=se, t=effect/se, p=2*pt(-abs(effect/se),df))
    }
}
write_json(list(provider=provider,cases=cases), "crates/fmri-reg/tests/fixtures/rank_ar.json",
           digits=17, pretty=TRUE, auto_unbox=TRUE)
