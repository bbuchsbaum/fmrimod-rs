# Run from the repository root. Linear algebra is in the QR residual space.
# Independent optimizer and gradients, with no nalgebra or Rust output as inputs.
path <- "evidence/ar-comparison/components.R"
set.seed(481301)
lengths <- c(36L,40L)
keep <- setdiff(seq_len(sum(lengths)),c(3L,10L,11L,35L,45L,48L,65L))
run <- rep(1:2,lengths)[keep]
n <- length(keep)
X <- cbind(run==1,run==2,sin(keep/4),cos(keep/8))
delta <- abs(outer(keep,keep,"-"))
within_run <- outer(run,run,"==")
V <- (.65*.68^delta + .35*diag(n))*within_run
Y <- t(chol(V)) %*% matrix(rnorm(n*80L),n)
U <- qr.Q(qr(X),complete=TRUE)[,-seq_len(ncol(X))]
Z <- crossprod(U,Y)
B <- tcrossprod(sweep(Z,2,sqrt(colSums(Z^2)),"/")) * ncol(U)/ncol(Y)
tr <- 1.2
lag <- delta*tr
dictionary <- do.call(cbind,lapply(2^(-2:3),function(sec) {
    h <- lag/sec
    sapply(0:2,function(j) as.numeric(h^j*exp(-h)*(delta>0)*within_run))
}))
dictionary <- sweep(dictionary,2,sqrt(colSums(dictionary^2)),"/")
s <- svd(dictionary)
K <- cbind(as.numeric(diag(n)),sqrt(n)*s$u[,s$d>1e-6*s$d[1]])
project <- apply(K,2,function(k) as.numeric(crossprod(U,matrix(k,n)%*%U)))
ridge <- .01
start <- c(1,rep(0,ncol(K)-1))
objective <- function(a,gradient=FALSE) {
    P <- matrix(project%*%a,ncol(U))
    C <- try(chol(P),silent=TRUE)
    Sigma <- matrix(K%*%a,n)
    full <- try(chol(Sigma),silent=TRUE)
    if(inherits(C,"try-error") || inherits(full,"try-error")) return(1e20)
    L <- chol2inv(C)
    if(gradient) return(as.vector(crossprod(project,as.numeric(L-L%*%B%*%L))) + ridge*n*c(0,a[-1]) +
        ridge*as.vector(crossprod(K,as.numeric(diag(n)-chol2inv(full)))))
    2*sum(log(diag(C))) + sum(B*L) + .5*n*ridge*sum(a[-1]^2) +
        ridge*(sum(diag(Sigma))-2*sum(log(diag(full)))-n)
}
opt <- optim(start,objective,function(a) objective(a,TRUE),method="BFGS",control=list(reltol=2e-15,maxit=500))
score <- max(abs(objective(opt$par,TRUE)))
stopifnot(opt$convergence==0, score < 1e-4)
C <- matrix(K%*%opt$par,n)/opt$par[1]
W <- solve(C)
vv <- solve(crossprod(X,W%*%X))
b <- vv%*%crossprod(X,W%*%Y)
r <- Y-X%*%b
se <- sqrt(vv[4,4]*colSums(r*(W%*%r))/ncol(U))
out <- list(source=path,sha256=digest::digest(file=path,algo="sha256"),R=R.version.string,
            score=score,rank=ncol(K),X=X,Y=Y,kept=keep-1L,scale=opt$par[1],
            objective=opt$value,correlation=C,beta=b[4,],se=se)
jsonlite::write_json(out,"crates/fmri-reg/tests/fixtures/components.json",digits=17,auto_unbox=TRUE)
print(c(rank=ncol(K),objective=opt$value,scale=opt$par[1],score=score))
