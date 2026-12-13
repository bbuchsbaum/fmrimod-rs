# Independent reference for the supplementary AR controls.
x <- as.matrix(read.table("x.txt"))
y <- as.matrix(read.table("y.txt"))
r <- qr.resid(qr(x),y)
ar <- t(apply(r,2,function(a)ar.yw(a,aic=FALSE,order.max=6)$ar))
write.table(ar,"r-coeff.txt",row.names=FALSE,col.names=FALSE)
for(k in 0:2) {
  phi <- as.matrix(read.table(paste0("coeff",k,".txt")))
  acf <- t(apply(phi,1,function(p)unname(ARMAacf(ar=p,lag.max=nrow(x)-1)[-1])))
  write.table(acf,paste0("acf",k,".txt"),row.names=FALSE,col.names=FALSE)
}
