# Fresh base R reference. Every covariance is constructed independently of
# the Rust innovation recursion using the theoretical ACF in stats.
.libPaths(.Library, include.site = FALSE)
stopifnot(length(.libPaths()) == 1L, as.character(getRversion()) == '4.5.1')
args <- commandArgs(trailingOnly = TRUE)
root <- args[1L]
n <- as.integer(args[2L])
p <- as.integer(args[3L])
g <- as.integer(args[4L])
m <- as.integer(args[5L])
v <- as.integer(args[6L])
input <- file(file.path(root, 'input.bin'), 'rb')
take <- function(r, k) matrix(readBin(input, 'double', r*k, endian='little'), r, k, byrow=TRUE)
X <- take(n, p)
contrast <- take(p, 1L)
Z <- take(n, m)
Y <- take(n, v)
grid <- take(g, 2L)
t <- drop(take(n, 1L))
run <- drop(take(n, 1L))
stopifnot(length(readBin(input,'double',1L)) == 0L)
close(input)
lag <- abs(outer(t,t,'-'))
d <- n-p
alpha <- c(.05,.01,.001)

prepare <- function(i){
  ac <- ARMAacf(grid[i,1], grid[i,2], lag.max=max(lag))
  corr <- matrix(ac[lag+1],n,n) * outer(run,run,'==')
  L <- t(chol(corr))
  qrX <- qr(forwardsolve(L, X))
  stopifnot(qrX$rank==p)
  R <- qr.R(qrX)
  constant <- sum(log(diag(L))) + sum(log(abs(diag(R))))
  unit <- sqrt(sum(forwardsolve(t(R), contrast[qrX$pivot])^2))
  list(L=L, fit=function(y){
    xy <- forwardsolve(L, y)
    beta <- qr.coef(qrX, xy)
    scale <- sqrt(colSums(qr.resid(qrX, xy)^2)/d)
    rbind(d*log(scale)+constant, crossprod(contrast,beta), unit*scale)
  })
}
models <- lapply(seq_len(g),prepare)
fit <- function(y){
  ans <- lapply(models, function(s) s$fit(y))
  field <- function(i) do.call(rbind,lapply(ans,function(a) a[i,]))
  score <- field(1L)
  k <- max.col(-t(score), ties.method='first')
  at <- cbind(k,seq_along(k))
  list(k=k,e=field(2L)[at],s=field(3L)[at],all=ans)
}
target <- fit(Y)
res <- lapply(seq_len(g),function(i){
  result <- fit(models[[i]]$L %*% Z)
  exact <- result$all[[i]]
  list(k=result$k, ratio=result$s/exact[3L,], delta=(result$e-exact[2L,])/exact[3L,])
})
# Mean-SE multipliers by penalized least squares using augmented QR.
A <- t(vapply(res,function(s) vapply(seq_len(g),function(j)
  mean(s$ratio*(s$k==j)),0.) * exp(lgamma((d+1)/2)-lgamma(d/2))*sqrt(2/d) /
  sqrt(1+mean(s$delta^2)),numeric(g)))
fac <- drop(qr.solve(rbind(A,sqrt(.005)*diag(g)),c(rep(1,g),rep(sqrt(.005),g))))
fac <- pmin(2,pmax(.5,fac))
if(g==1L) fac <- 1
# Independent bounded minimization of the scalar penalized loss.
critical <- function(a) {
  student <- qt(1-a/2,d)
  objective <- function(z,gradient=FALSE){
    error <- numeric(g)
    grad <- numeric(g)
    for(i in seq_along(res)) {
      s <- res[[i]]
      r <- (1+z[s$k])*student*s$ratio
      l <- s$delta-r
      u <- s$delta+r
      error[i] <- (mean(pt(l,d)+pt(u,d,lower.tail=FALSE))-a)/(5*a)
      if(gradient){
        jac <- -student*s$ratio*(dt(l,d)+dt(u,d))/(5*a)
        grad <- grad+2*error[i]*vapply(seq_len(g),function(j) sum(jac[s$k==j])/m,0.)
      }
    }
    if(gradient) grad+.01*z else sum(error^2)+.005*sum(z^2)
  }
  opt <- optim(rep(0,g),objective,function(z) objective(z,TRUE),method='L-BFGS-B',
               lower=-.35,upper=1,control=list(factr=1,pgtol=1e-10,maxit=1000))
  stopifnot(is.finite(opt$value),opt$convergence==0)
  (1+opt$par)*student
}
q <- matrix(vapply(alpha,critical,numeric(g)),nrow=g)
q[,2] <- pmax(q[,1],q[,2])
q[,3] <- pmax(q[,2],q[,3])
answer <- cbind(target$e,target$s,target$s*fac[target$k],target$s*q[target$k,,drop=FALSE],
                grid[target$k,,drop=FALSE])
writeBin(as.double(t(answer)),file.path(root,'answer.bin'),endian='little')
writeBin(as.double(t(cbind(fac,q))),file.path(root,'table.bin'),endian='little')
cat(R.version.string,sessionInfo()$BLAS,sessionInfo()$LAPACK,normalizePath(.Library),sep='\n')
