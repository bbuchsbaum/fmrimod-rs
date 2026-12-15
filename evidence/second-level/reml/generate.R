# Independent error-contrast likelihood plus a fresh metafor fit.
set.seed(719414)
stopifnot(requireNamespace("metafor"),requireNamespace("jsonlite"))
cases <- list()
for (n in c(8L,30L,100L)) for (p in c(1L,3L)) for (signal in c(0.1,1.4)) {
  X <- cbind(1,seq(-1,1,length.out=n),rep(c(-1,1),n/2))[,seq_len(p),drop=FALSE]
  v <- runif(n,.1,1.1)
  y <- signal*rnorm(n) + as.numeric(X%*%seq_len(p))
  K <- qr.Q(qr(X),complete=TRUE)[,-seq_len(p),drop=FALSE]
  dec <- eigen(crossprod(K,v*K),symmetric=TRUE)
  z <- drop(crossprod(dec$vectors,crossprod(K,y)))
  obj <- function(t) sum(log(dec$values+t)+z^2/(dec$values+t))
  slope <- function(t) sum(1/(dec$values+t)-z^2/(dec$values+t)^2)
  grid <- c(0,exp(seq(log(1e-10),log(100),length.out=2000)))
  slopes <- vapply(grid,slope,numeric(1))
  roots <- which(diff(sign(slopes))>0)
  candidates <- c(0,vapply(roots,function(j) uniroot(slope,grid[j+0:1],tol=1e-13)$root,numeric(1)))
  t <- candidates[which.min(vapply(candidates,obj,numeric(1)))]
  w <- 1/(v+t)
  b <- lm.wfit(X,y,w)$coefficients
  cov <- solve(crossprod(X,w*X))
  fit <- metafor::rma.uni(y,v,mods=X,intercept=FALSE,method="REML",test="z",control=list(threshold=1e-11,maxiter=1000))
  stopifnot(max(abs(c(t-fit$tau2,b-as.numeric(fit$b),cov-fit$vb)))<2e-8)
  cases[[length(cases)+1]] <- list(n=n,p=p,y=y,v=v,x=as.vector(t(X)),tau=t,b=as.numeric(b),
      covariance=as.vector(t(cov)),delta=obj(t)-obj(0),metafor_tau=fit$tau2)
}
jsonlite::write_json(list(R=R.version.string,metafor=as.character(packageVersion("metafor")),cases=cases),
     "crates/fmri-group/tests/fixtures/reml.json",auto_unbox=TRUE,digits=17,pretty=TRUE)
