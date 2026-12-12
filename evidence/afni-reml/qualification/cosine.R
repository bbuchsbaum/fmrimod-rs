# Dense stationary GLS oracle for the two nuisance-invariance regressions in arp.rs.
out <- list()
for (n in c(128,1200)) {
    p <- if (n==128) 12 else 8
    rho <- if (n==128) .2 else .8
    x <- cos(outer((seq_len(n)-.5)*pi,0:(p-1))/n)
    z <- rep(c(.25,-.25),n/2)
    y <- cbind(z,z+1000*x[,p])
    lag <- abs(outer(seq_len(n/2),seq_len(n/2),"-"))
    lower <- t(chol(kronecker(diag(2),rho^lag)/(1-rho^2)))
    w <- forwardsolve(lower,x)
    fit <- lm.fit(w,forwardsolve(lower,y))
    se <- sqrt(colSums(fit$residuals^2)/(n-p)*chol2inv(qr.R(fit$qr))[p-3,p-3])
    statistic <- fit$coefficients[p-3,]/se
    self <- max(abs(lm.fit(w,w)$coefficients-diag(p)))
    stopifnot(self<1e-11, max(abs(statistic))<1e-8, abs(diff(se))<1e-10)
    out[[as.character(n)]] <- list(n=n,p=p,phi=rho,condition=kappa(w,exact=TRUE),
                                  identity_error=self,se=unname(se),t=unname(statistic))
}
cat(jsonlite::toJSON(out,digits=17,auto_unbox=TRUE,pretty=TRUE),"\n",sep="")
