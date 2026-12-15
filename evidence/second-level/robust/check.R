library(jsonlite)
a <- read_json("evidence/second-level/robust/diagnostics.json")
checks <- 0
for (r in a){
  y <- unlist(r$y)
  v <- unlist(r$v)
  if (r$cell=="influential") next
  ix <- if (r$cell=="unequal") list(1:10,11:30) else list(seq_along(y))
  for (method in intersect(c("Yuen","separate"),names(r$outputs))){
    parts <- sapply(ix,function(i){
      z <- y[i]
      n <- length(z)
      if(method=="Yuen"){
        h <- n-2*floor(.2*n)
        q <- quantile(z,c((n-h+1)/(2*n),1-(n-h+1)/(2*n)),type=1)
        lim <- range(z[z>=q[1]&z<=q[2]])
        w <- pmax(lim[1],pmin(lim[2],z))
        return(c(mean(z,trim=.2),var(w)*(n-1)/h/(h-1),h-1))
      }
      a <- metafor::rma.uni(z,vi=v[i],method="PM",control=list(tol=1e-11))
      c(coef(a),a$se^2*max(1,sum((z-coef(a))^2/(v[i]+a$tau2))/(n-1)),n-1)
    })
    mu <- if(length(ix)==2) diff(parts[1,]) else parts[1,]
    se <- sqrt(sum(parts[2,]))
    df <- se^4/sum(parts[2,]^2/parts[3,])
    z <- c(mu,se,mu/se,2*pt(-abs(mu/se),df),mu+c(-1,1)*qt(.975,df)*se)
    stopifnot(max(abs(z-unlist(r$outputs[[method]])))<1e-8)
    checks <- checks+1
  }
}
cat(checks,"independent alternative fits passed\n")
