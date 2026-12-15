# Independent base R reconstruction of the slow design, oracle power and control integral.
# No Python matrices, eigenvalues, quadrature points or sample outputs are inputs.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
nscan <- 180L
indices <- setdiff((0:(nscan-1))[(0:(nscan-1)) %% 11L != 0], c(24,25,26,91,92))
run <- indices %/% 90L
X <- cbind(1-run, run, sin(indices*.071))
stopifnot(nrow(X) == 158L)
d <- nrow(X)-ncol(X)
n <- d+1L
delta <- 2.8
lag <- 2*abs(outer(indices,indices,"-"))
slow <- function(w) {
    ((1-w)*exp(-lag/3)+w*exp(-lag/50))*outer(run,run,"==")
}
# Work in the residual space of the run indicators, then diagonalize
# the alternative covariance for a symmetric inverse square root.
Q <- qr.Q(qr(X[,1:2]),complete=TRUE)[,-(1:2)]
A <- crossprod(Q, slow(.40) %*% Q)
B <- crossprod(Q, slow(.60) %*% Q)
ev <- eigen(A,symmetric=TRUE)
stopifnot(min(ev$values)>0)
W <- tcrossprod(sweep(ev$vectors,2,sqrt(ev$values),"/"),ev$vectors)
v <- W %*% crossprod(Q,X[,3])
v <- v / sqrt(sum(v^2))
R <- qr.Q(qr(v),complete=TRUE)
P <- solve(crossprod(R,W %*% B %*% W %*% R))
P <- P / exp(as.numeric(determinant(P,logarithm=TRUE)$modulus)/n)
a <- P[1,1]
lambda <- eigen(P[-1,-1],symmetric=TRUE,only.values=TRUE)$values

# Adaptive integration on the half-line of the complex characteristic
# function. The power is evaluated via the noncentral F distribution.
positive <- function(values) {
    if (all(values>=0)) return(1)
    if (all(values<=0)) return(0)
    coef <- values / sqrt(sum(values^2))
    kernel <- function(t) {
        if (t == 0) return(sum(coef)/2)
        Im(exp(-.5*sum(log(1-1i*t*coef))))/t
    }
    .5+integrate(Vectorize(kernel),0,Inf,abs.tol=2e-13,rel.tol=2e-12,
                 subdivisions=500L)$value/pi
}
check <- c(1,3,23,105)
errors <- vapply(check,function(k) {
    z <- k/d
    expected <- pbeta(z,k/2,(d-k)/2,lower.tail=FALSE)
    abs(positive(c(rep(1-z,k),rep(-z,d-k)))-expected)
},numeric(1))
stopifnot(max(errors)<1e-10)
density <- function(z) {
    s <- z^2/(d+z^2)
    g <- 2*z*df(z^2,1,d,ncp=delta^2)
    ratio <- g/(2*dt(z,d))
    H <- (3.82/ratio)^(2/n)
    m <- s*a+(1-s)*lambda
    if (H>=max(m)) return(0)
    term <- positive(m-H)-exp(.5*sum(log(H/m)))*positive(1-H/m)
    stopifnot(is.finite(term),term>=-1e-9,term<=1+1e-9)
    g*term
}
value <- integrate(Vectorize(density),0,16,rel.tol=2e-11,abs.tol=2e-11,subdivisions=500L)
oracle <- pf(qf(.95,1,d),1,d,ncp=delta^2,lower.tail=FALSE)
results <- c(control=value$value,quadrature_error=value$abs.error,oracle_power=oracle,
             beta_error=max(errors),first_precision=a,min_eigen=min(lambda),max_eigen=max(lambda))
writeLines(paste(names(results),sprintf("%.17g",results)),args[1])
cat(R.version.string,"\n")
