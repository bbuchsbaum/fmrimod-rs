library(jsonlite)
cases <- read_json("evidence/second-level/development/dev/witnesses.json", simplifyVector=TRUE)
errors <- numeric()
check <- function(a,b){
  e <- max(abs(a-b)/(1+abs(b)))
  if (!is.finite(e) || e > 2e-5) stop(paste(i,m,e))
  errors <<- c(errors,e)
}
for(i in seq_len(nrow(cases))){
  x <- cases$x[[i]]
  c0 <- unlist(cases$c[[i]])
  y <- unlist(cases$y[[i]])
  v <- unlist(cases$v[[i]])
  df <- length(y)-ncol(x)
  result <- function(k) cases$results[[k]][[i]]
  point <- function(u){
    W <- diag(1/(v+u))
    A <- solve(t(x)%*%W%*%x)
    P <- W-W%*%x%*%A%*%t(x)%*%W
    a <- W%*%x%*%A%*%c0
    list(b=sum(a*y),s=sqrt(drop(crossprod(c0,A%*%c0))),q=sum(y*(P%*%y)),P=P,a=a)
  }
  for(m in c("PM","REML")){
    fit <- metafor::rma.uni(y,vi=v,mods=x,intercept=FALSE,method=m,
                            control=list(tol=1e-11,threshold=1e-10,maxiter=1000))
    u <- fit$tau2
    z <- point(u)
    test <- function(k,s,d){
       h <- qt(.975,d)*s
       check(result(k)[1:7],c(z$b,s,z$b/s,2*pt(-abs(z$b/s),d),z$b-h,z$b+h,u))
    }
    test(paste0(m,"-z"),z$s,Inf)
    test(paste0(m,"-mKH"),z$s*sqrt(max(1,z$q/df)),df)
    if(m=="REML"){
      nu <- z$s^4*sum(z$P^2)/sum(z$a^2)^2
      test("Satt",z$s,nu)
      check(result("Satt")[8],nu)
    }
  }
  m <- "ML-profile"
  profile <- function(target=NULL){
    objective <- function(u){
      f <- point(u)
      f$q+sum(log(v+u))+if(is.null(target)) 0 else ((target-f$b)/f$s)^2
    }
    a <- optimize(objective,c(0,64),tol=1e-10)
    if(objective(0)<a$objective) list(minimum=0,objective=objective(0)) else a
  }
  best <- profile()
  z <- point(best$minimum)
  lr <- function(b) profile(b)$objective-best$objective
  limit <- function(sign) uniroot(function(b) lr(b)-qchisq(.95,1),sort(c(z$b,z$b+sign*10)),tol=1e-9)$root
  check(result(m),c(z$b,z$s,sign(z$b)*sqrt(lr(0)),pchisq(lr(0),1,lower.tail=FALSE),limit(-1),limit(1),best$minimum))
}
cat(R.version.string,"metafor",as.character(packageVersion("metafor")),"\n")
cat(nrow(cases),"witnesses",length(errors),"vector checks, maximum scaled absolute error",max(errors),"\n")
