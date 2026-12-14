# Independent reconstruction of SL1 decisions from counts alone.
library(jsonlite)
d <- read_json("evidence/second-level/qualification/scores.json",simplifyVector=FALSE)
stopifnot(length(d)==21L)
cases <- c("mean30","est30","small8","adj100","diff30","ar30","ri30","slope30")
peers <- c("flame1","flame12","mema","spm")
tested <- 0L
checked <- 0L
classify <- function(metric,n,low,high){
  if(n==0)return("fail")
  bounds <- suppressWarnings(prop.test(metric$count,n,correct=FALSE)$conf.int)
  stopifnot(max(abs(bounds-unlist(metric$ci)))<1e-10)
  if(min(metric$all,metric$conditional)<low || max(metric$all,metric$conditional)>high)return("fail")
  if(bounds[1]<low || bounds[2]>high)"inconclusive" else "pass"
}
for(name in names(d)){
  cell <- d[[name]]
  n <- if(name %in% cases) 10000L else 1000L
  decisions <- character()
  for(method in names(cell$scores)){
    s <- cell$scores[[method]]
    test <- classify(s$null$reject,s$null$delivered,.04,.06)
    for(arm in c("null","signal")){
      a <- s[[arm]]
      stopifnot(a$n==n,a$delivered==a$delivery$count,a$reject$count<=a$delivered)
      test <- c(test,if(a$delivered>=.999*n)"pass" else "fail")
    }
    if(!method %in% peers){
      for(arm in c("null","signal")){
        a <- s[[arm]]
        stopifnot(a$coverage$count<=a$delivered)
        test <- c(test,classify(a$coverage,a$delivered,.94,.96))
      }
    }
    stopifnot(all(unlist(s$gates)==test))
    checked <- checked+1L
    if(method==cell$candidate)decisions <- c(decisions,test)
    if(!method %in% peers)next
    b <- cell$pairs[[method]]
    delta <- c(rep(1,b$wins),rep(-1,b$losses),rep(0,n-b$wins-b$losses))
    alpha <- .05/24
    bound <- if(sum(abs(delta))<30){
      binom.test(b$wins,n,conf.level=1-alpha)$conf.int[1]-binom.test(b$losses,n,conf.level=1-alpha)$conf.int[2]
    }else mean(delta)-qnorm(1-alpha)*sd(delta)/sqrt(n)
    stopifnot(abs(bound-b$lower)<1e-10,abs(mean(delta)-b$delta)<1e-10,b$eligible==all(test=="pass"))
    if(b$eligible) decisions <- c(decisions,if(bound>-.02)"pass" else if(mean(delta)<=-.02)"fail" else "inconclusive")
    tested <- tested+1L
  }
  verdict <- if(!name %in% cases)"stress" else if("fail" %in% decisions)"fail" else if("inconclusive" %in% decisions)"inconclusive" else "pass"
  stopifnot(verdict==cell$decision)
}
stopifnot(tested==24L)
cat(checked,"method and cell checks,",tested,"paired bounds and",length(d),"dispositions passed\n")
