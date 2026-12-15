# Independently solve each CI endpoint by root finding on the original scale.
d <- commandArgs(trailingOnly=TRUE)[1]
files <- list.files(d, pattern="[.]csv$",full.names=TRUE)
stopifnot(length(files)==12)
worst <- 0
for (file in files) {
  rows <- as.matrix(read.csv(file, header=FALSE))
  stopifnot(nrow(rows)==12)
  for (i in seq_len(nrow(rows))) {
    y <- rows[i,-(1:7)]
    n <- length(y)
    m <- mean(y)
    s <- sd(y)/sqrt(n)
    g <- n/((n-1)*(n-2))*sum(as.numeric(scale(y))^3)
    G <- function(mu) {
      z <- (m-mu)/s
      z+g*(2*z^2+1)/(6*sqrt(n))+g^2*z^3/(27*n)
    }
    ci <- vapply(qt(c(.975,.025),n-1),function(q)
      uniroot(function(x) G(x)-q, m+c(-30,30)*s, tol=1e-13)$root,numeric(1))
    expected <- c(m,s,G(0),2*pt(-abs(G(0)),n-1),ci,g)
    worst <- max(worst,abs(rows[i,1:7]-expected)/(1+abs(expected)))
  }
}
stopifnot(worst < 1e-9)
cat("PASS 144 R reference rows. Maximum scaled error",worst,"\n")
