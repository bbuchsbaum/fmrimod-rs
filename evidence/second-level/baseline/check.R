# Run from the workspace root. First 25 features include all sampled endpoints.
stopifnot(requireNamespace("jsonlite"),requireNamespace("metafor"))
root <- commandArgs(TRUE)[1]
records <- lapply(readLines(file.path(root,"fits.jsonl")),jsonlite::fromJSON,simplifyVector=FALSE)
inputs <- Filter(function(r) r$kind=="input",records)
fits <- Filter(function(r) r$kind=="fit",records)
stopifnot(length(inputs)==50L,length(fits)==96L)
check <- function(x,ref) {
  stopifnot(length(x)==7L,length(ref)==7L,all(is.finite(c(x,ref))))
  error <- max(abs(x-ref)/(1+abs(ref)))
  if(error>2e-8) stop("reference mismatch")
  error
}
base <- function(y,v,X,method) {
  df <- length(y)-ncol(X)
  Q <- function(t) { w <- 1/(v+t); sum(w*lm.wfit(X,y,w)$residuals^2) }
  tau <- 0
  if(method=="OLS") v <- rep(1,length(y))
  if(method=="PM" && Q(0)>df) tau <- uniroot(function(t) Q(t)-df,c(0,100),tol=1e-13)$root
  if(method=="DL") {
    W <- diag(1/v)
    P <- W-W%*%X%*%solve(crossprod(X,W%*%X))%*%t(X)%*%W
    tau <- max(0,(Q(0)-df)/sum(diag(P)))
  }
  w <- 1/(v+tau)
  effect <- unname(lm.wfit(X,y,w)$coefficients[1])
  scale <- switch(method, OLS=Q(0)/df, PM=max(1,Q(tau)/df), 1)
  se <- sqrt(solve(crossprod(X,w*X))[1,1]*scale)
  stat <- effect/se
  student <- method %in% c("PM","OLS")
  p <- 2*if(student) pt(-abs(stat),df) else pnorm(-abs(stat))
  half <- se*if(student) qt(.975,df) else qnorm(.975)
  c(effect,se,stat,p,effect-half,effect+half,tau)
}
max_base <- max_meta <- nb <- nm <- 0
for(n in c(30L,100L)) for(p in c(1L,3L)) for(m in c("OLS","FE","DL","PM")) {
  f <- Filter(function(r) r$n==n && r$p==p && r$method==m,fits)
  stopifnot(identical(as.integer(sapply(f,"[[","trial")),0:5),
    all(sapply(f,function(r) r$features==if(n==30) 100000 else 200000)),
    all(sapply(f,function(r) r$failed==0 && identical(r$sum,f[[1]]$sum) && r$seconds>0)),
    length(f[[1]]$samples)==25)
  i <- 0:(n-1)
  X <- cbind(1,(i-(n-1)/2)/(n/2),i%%2-.5)[,seq_len(p),drop=FALSE]
  for(j in 0:24) {
    obs <- Filter(function(r) r$n==n && r$j==j,inputs)
    s <- f[[1]]$samples[[j+1]]
    stopifnot(length(obs)==1,s[[1]]==j)
    y <- unlist(obs[[1]]$y); v <- unlist(obs[[1]]$v)
    stopifnot(length(y)==n,length(v)==n,all(v>=0.1 & v<=1.1))
    actual <- unlist(s[[2]])
    ref <- base(y,v,X,m)
    max_base <- max(max_base,check(actual,ref));nb <- nb+1
    if(nb==1) {
      changed <- actual
      changed[2] <- changed[2]*sqrt((n-p)/n)
      stopifnot(inherits(try(check(changed,ref),silent=TRUE),"try-error"))
    }
    if(m!="OLS") {
      a <- metafor::rma.uni(y,v,mods=X,intercept=FALSE,method=m,
         test=if(m=="PM") "adhoc" else "z",control=list(tol=1e-12,maxiter=1000))
      max_meta <- max(max_meta,check(actual,c(a$b[1],a$se[1],a$zval[1],a$pval[1],a$ci.lb[1],a$ci.ub[1],a$tau2)))
      nm <- nm+1
    }
  }
  cat(sprintf("%d x %d p=%d %s %.6f s median, %d weighted evaluations\n",
    n,f[[1]]$features,p,m,median(sapply(f[-1],"[[","seconds")),f[[1]]$evaluations))
}
cat(sprintf("PASS %s, metafor %s. Base R %d max scaled error %.4g, metafor %d max %.4g. Wrong residual df rejected.\n",R.version.string,packageVersion("metafor"),nb,max_base,nm,max_meta))
visits <- lapply(readLines(file.path(root,"visits.jsonl")),jsonlite::fromJSON,simplifyVector=FALSE)
stopifnot(length(visits)==8,length(unique(sapply(visits,function(x) paste(x$subjects,x$scenario))))==8)
for(x in visits) {
  stopifnot(x$replicates==50,x$successes+sum(unlist(x$failures))==50,length(x$samples)>=8)
  cat(sprintf("n=%d %s %d/50 %.4f ms/attempt\n",x$subjects,x$scenario,x$successes,x$fit_ms/50))
}
# Reuse the existing independent balanced-layout audit in a private directory.
audit <- normalizePath("scripts/repeated_calibration.R")
tmp <- tempfile()
dir.create(file.path(tmp,"evidence/completion"),recursive=TRUE)
stopifnot(file.copy(file.path(root,"visits.jsonl"),file.path(tmp,"evidence/completion/repeated-calibration.jsonl")))
setwd(tmp)
source(audit,local=new.env())
