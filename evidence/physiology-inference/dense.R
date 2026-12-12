# Fresh base R reference. Dense inverses and the ordinary residual basis
# replace the Python triangular residual maps and profile determinants.
options(warn=2)
paths <- commandArgs(trailingOnly=TRUE)
fin <- file(paths[1], "rb")
fout <- file(paths[2], "wb")
getmat <- function(n,k=1) matrix(readBin(fin, "double", n*k, endian="little"), n, k)
put <- function(x) writeBin(as.double(x), fout, endian="little")
lengths <- c(21L,23L)
rows <- setdiff(0:43,c(2,4,16,27,28,40))
tr <- 1.3
n <- length(rows)
runs <- findInterval(rows,c(0,cumsum(lengths)))
X <- cbind(1*(runs==1),1*(runs==2),sin(.18*rows),cos(.49*rows))
contrast <- c(.2,-.2,1.2,.35)
k <- ncol(X)
d <- n-k
U <- qr.Q(qr(X),complete=TRUE)[,(k+1):n]
stopifnot(qr(X)$rank==k, max(abs(crossprod(U,X))) < 1e-10)
lag <- abs(outer(rows,rows,"-"))
same <- outer(runs,runs,"==")
W <- diag(n)
S <- function(tau) same*exp(-lag*tr/tau)
L <- function(tau,f) S(tau)*cos(2*pi*f*lag*tr)
arma <- function(ar,ma) {
  ac <- ARMAacf(ar=ar,ma=ma,lag.max=max(lag))
  same*matrix(ac[1+lag],n,n)
}
drift <- function(w) (1-w)*S(3)+w*S(50)
resp <- function(w) (1-w)*(.6*W+.4*S(4))+w*L(12,.286)
pulse <- function(w) (1-w)*(.5*W+.5*S(5))+w*L(18,1.016)
pink <- function(lo,hi,m) Reduce("+",lapply(exp(seq(log(lo),log(hi),length.out=m)),S))/m
V <- c(list(W,arma(.4,0),arma(.45,.25),arma(.7,-.2),arma(.8,.6),arma(.95,0),arma(.99,0)),
       lapply(c(0,.15,.30,.40,.60),drift),lapply(c(0,.12,.25,.40),resp),
       lapply(c(0,.15,.30),pulse),list(pink(.2,200,24),.2*W+.8*pink(.15,160,16)))
J <- length(V)
q <- getmat(J)
scale <- getmat(1)[1]
fac <- getmat(J)
obs <- getmat(n,51)
B <- 2048
z <- getmat(n,B)
count <- as.integer(getmat(1)[1])
keys <- getmat(2,count)
stopifnot(length(readBin(fin,"double",1))==0L)
close(fin)
for (v in V) put(v)
design <- function(v) {
  P <- solve(v)
  A <- solve(crossprod(X,P%*%X))
  b <- crossprod(contrast,A%*%crossprod(X,P))
  unit <- sqrt(drop(crossprod(contrast,A%*%contrast)))
  G <- crossprod(U,v%*%U)
  list(unit=unit, b=b, inv=solve(G), logdet=as.numeric(determinant(G,logarithm=TRUE)$modulus))
}
maps <- lapply(V,design)
fits <- function(m,y,u) {
  r <- sqrt(colSums(u*(m$inv%*%u))/d)
  rbind(drop(m$b%*%y),m$unit*r,-.5*m$logdet-d*log(r))
}
evaluate <- function(y,truth=NULL) {
  u <- crossprod(U,y)
  mat <- vapply(maps, function(m) fits(m,y,u), matrix(0,3,ncol(y)))
  e <- mat[1,,]
  s <- mat[2,,]
  lp <- mat[3,,]
  w <- exp(lp-apply(lp,1,max))
  w <- w/rowSums(w)
  m <- rowSums(w*e)
  h <- drop((w*s)%*%q)
  if (is.null(truth)) return(cbind(m,h*scale,drop((w*s)%*%fac)))
  o <- fits(design(truth),y,u)
  delta <- (m-o[1,])/o[2,]
  rad <- h/o[2,]
  risk <- function(r) mean(pt(-r*rad-delta,d)+pt(r*rad-delta,d,lower.tail=FALSE))
  cutoff <- ((B+1)*.0485-1)/B
  root <- if (risk(1)<=cutoff) 1 else uniroot(function(r) risk(r)-cutoff,c(1,64),tol=1e-12)$root
  c(risk(1),root,risk(scale))
}
put(evaluate(obs))
for (i in seq_len(count)) {
  path <- keys[1,i]
  t <- keys[2,i]
  v <- if (path==0) V[[1+t]] else if (path==1) drift(.60*t) else if (path==2) resp(.40*t) else pulse(.30*t)
  put(evaluate(t(chol(v))%*%z,v))
}
close(fout)
cat(R.version.string,"\n")
