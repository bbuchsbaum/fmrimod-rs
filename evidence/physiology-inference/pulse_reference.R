# Independent check for the 28 s schedule. Project in the original observation
# space, compute the sign-averaged likelihood via the noncentral F density,
# and draw full signals of both signs using R's own random streams.
args <- commandArgs(trailingOnly=TRUE)
options(warn=2, digits=17)
X <- as.matrix(read.table(file.path(args[1], "design")))
time <- X[, 1]
X <- X[, -1]
Z <- X[, -ncol(X), drop=FALSE]
x <- X[, ncol(X)]
laws <- as.matrix(read.table(file.path(args[1], "laws")))
n <- nrow(X)
d <- n - ncol(X)
stopifnot(n==198L, d==189L, all(diff(time)>0), ncol(laws)==4L,
          all(laws[,3:4]>=0), abs(sum(laws[,3])-1)<1e-13)
q <- d+1
delta <- 2.8
lag <- abs(outer(time,time,"-"))
base <- (diag(n)+exp(-lag/5))/2
# Each column of Y is an observation, retaining the complete nuisance space.
models <- lapply(seq_len(nrow(laws)), function(i) {
    w <- laws[i,1]
    hz <- laws[i,2]
    stopifnot(w>0,w<=.30,abs(hz-1.016)<.0750000001)
    V <- (1-w)*base + w*exp(-lag/18)*cos(2*pi*hz*lag)
    W <- solve(V)
    WZ <- W %*% Z
    ZWZ <- crossprod(Z,WZ)
    P <- W - WZ %*% solve(ZWZ,t(WZ))
    stopifnot(max(abs(P %*% Z))<1e-9)
    sd <- 1/sqrt(drop(crossprod(x, P %*% x)))
    offset <- as.numeric(determinant(V,logarithm=TRUE)$modulus +
                         determinant(ZWZ,logarithm=TRUE)$modulus)
    list(P=P, sd=sd, offset=offset, L=t(chol(V)))
})
set.seed(4610101)
B <- 2048L
steps <- 64L
averages <- numeric(steps)
for (step in seq_len(steps)) {
    idx <- sample.int(nrow(laws),B,replace=TRUE,prob=laws[,3])
    signs <- sample(c(-1,1),B,replace=TRUE)
    Y <- matrix(rnorm(n*B),n,B)
    for (i in unique(idx)) {
        j <- which(idx==i)
        m <- models[[i]]
        Y[,j] <- m$L %*% Y[,j,drop=FALSE] + outer(x*(delta*m$sd),signs[j])
    }
    numer <- denom <- rep(0,B)
    for (i in seq_along(models)) {
        m <- models[[i]]
        PY <- m$P %*% Y
        energy <- colSums(Y*PY)
        score <- drop(crossprod(x,PY))*m$sd
        # The log of the common Euclidean direction factor is arbitrary.
        ll <- -.5*(m$offset+q*log(energy))
        if (i==1L) anchor <- ll
        g <- exp(ll-anchor)
        if (laws[i,4]>0) numer <- numer+laws[i,4]*g
        if (laws[i,3]>0) {
            tsq <- d*score^2/(energy-score^2)
            lr <- exp(df(tsq,1,d,ncp=delta^2,log=TRUE)-df(tsq,1,d,log=TRUE))
            denom <- denom+laws[i,3]*g*lr
        }
    }
    contribution <- pmax(0,1-numer/denom)
    stopifnot(all(is.finite(contribution)),all(contribution<=1),all(denom>0))
    averages[step] <- mean(contribution)
}
dual <- .05*sum(laws[,4])+mean(averages)
margin <- sqrt(log(1000)/(2*steps*B))
oracle <- pf(qf(.95,1,d),1,d,ncp=delta^2,lower.tail=FALSE)
write.table(data.frame(draws=steps*B,dual=dual,margin=margin,upper=dual+margin,
                       block_se=sd(averages)/sqrt(steps),reference=oracle),
            args[2],row.names=FALSE,quote=FALSE)
