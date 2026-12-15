# Run from the root. Verify the delivered fits with independent subject-level
# calculations and compare only matching interior fits with lme4.
library(lmerTest)
library(jsonlite)
root <- normalizePath("evidence/second-level/repeated")
cases <- lapply(readLines(file.path(root,"development.jsonl")),fromJSON,simplifyVector=FALSE)
stopifnot(length(cases)==8)
cat(R.version.string,"\n")
for (pkg in c("lme4","lmerTest","pbkrtest")) cat(pkg,as.character(packageVersion(pkg)),"\n")
ncheck <- 0L
mixed <- c()
for (case in cases) {
  n <- case$subjects
  p <- case$p
  stopifnot(case$replicates==1000,case$successes+sum(unlist(case$failures))==1000)
  cat(sprintf("n=%d %s delivered=%d balanced=%d target normal=%d subject-t=%d\n",n,case$scenario,case$successes,case$balanced,case$covered[[p]],case$student_covered[[p]]))
  for(sample in case$samples) {
    visits <- matrix(unlist(sample$y),n,3,byrow=TRUE)
    coefs <- cbind(rowMeans(visits),(visits[,3]-visits[,1])/2)
    for(k in seq_len(p)) {
      reference <- t.test(coefs[,k])
      ref <- c(mean(coefs[,k]),sd(coefs[,k])/sqrt(n),reference$p.value)
      stopifnot(max(abs(unlist(sample$student[[k]])-ref))<1e-10)
      ncheck <- ncheck+1L
    }
    if(case$scenario!="slope_interior" || sample$eta<1e-4) next
    G <- matrix(unlist(sample$g),2,2)
    if(min(eigen(G,symmetric=TRUE,only.values=TRUE)$values)<1e-4) next
    # S = .25 I + .05 11'. In this interior the unrestricted lmer solution
    # has residual variance .25+eta and random intercept variance .05+G00.
    data <- data.frame(y=unlist(sample$y),time=rep(-1:1,n),id=factor(rep(seq_len(n),each=3)))
    m <- lmer(y ~ time + (1+time|id),data=data,REML=TRUE,control=lme4::lmerControl(optimizer="bobyqa",optCtrl=list(rhoend=1e-10)))
    kr <- contest1D(m,c(0,1),ddf="Kenward-Roger")
    error <- max(abs(c(fixef(m)-unlist(sample$beta),as.matrix(vcov(m))-matrix(unlist(sample$covariance),2),
      as.matrix(VarCorr(m)$id)-G-diag(c(.05,0)),sigma(m)^2-.25-sample$eta)))
    stopifnot(all(c("df","Std. Error","Pr(>|t|)")%in%names(kr)))
    krerr <- max(abs(c(kr[["df"]]-(n-1),kr[["Std. Error"]]-sd(coefs[,2])/sqrt(n),
                       kr[["Pr(>|t|)"]]-t.test(coefs[,2])$p.value)))
    stopifnot(!isSingular(m),is.finite(krerr),error<2e-5,krerr<2e-5,abs(kr[[3]]-(n-1))<2e-5)
    mixed <- rbind(mixed,c(n,sample$replicate,error,krerr))
  }
}
stopifnot(ncheck==120,all(c(8,30)%in%mixed[,1]))
cat(sprintf("PASS %d participant t checks, %d interior lme4 fits, max error %.4g, KR %.4g\n",
            ncheck,nrow(mixed),max(mixed[,3]),max(mixed[,4])))
audit <- normalizePath("scripts/repeated_calibration.R")
tmp <- tempfile()
dir.create(file.path(tmp,"evidence/completion"),recursive=TRUE)
stopifnot(file.copy(file.path(root,"development.jsonl"),file.path(tmp,"evidence/completion/repeated-calibration.jsonl")))
setwd(tmp)
source(audit,local=new.env())
