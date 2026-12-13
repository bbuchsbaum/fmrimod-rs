# Run at the repository root. Independent reference with a full residual basis,
# dense matrices for each lag and restricted covariance, and dense GLS.
path <- "evidence/ar-comparison/local_spectrum.R"
set.seed(642071)
n <- 53L
v <- 39L
h <- 0:(n-1)
tr <- 1.35
time <- tr*h
X <- cbind(1, cos(pi*(h+.5)/n), scale(h^2), sin(time/4))
U <- qr.Q(qr(X),complete=TRUE)[,-seq_len(ncol(X))]
M <- tcrossprod(U)
S <- list(.72^h, .4*(h==0)+.6*exp(-time/9)*cos(time*1.38),
          (-.49)^h,.3^h)
Y <- sapply(seq_len(v),function(i) {
    L <- t(chol(toeplitz(S[[ceiling(i/10)]])))
    as.vector(1000 + X %*% rnorm(ncol(X)) + runif(1,.1,4)*L %*% rnorm(n))
})
z <- crossprod(U,Y)
z <- sweep(z,2,sqrt(colMeans((U%*%z)^2)),"/")
d <- U%*%z
lag <- abs(outer(h,h,"-"))
D <- cos(pi*outer(h+.5,h)/n)*sqrt(2/n)
D[,1] <- D[,1]/sqrt(2)
Mlags <- lapply(h,function(j) M%*%(lag==j)%*%M)
response <- sapply(Mlags,function(A) sapply(0:13,function(j)mean(A[lag==j])))
H <- sapply(Mlags,function(A) colSums(D*(A%*%D)))
good <- H[,1]>1e-7
H <- H[good,]
power <- crossprod(D[,good],d)^2
moments <- sapply(0:18,function(j) colMeans(d[seq_len(n-j),]*d[j+seq_len(n-j),]))
white <- as.numeric(h==0L)
geo <- function(a,b,n) exp(seq(log(a),log(b),length.out=n))
# Families can appear in any order. Use R's stats::ARMAacf for ARMA(1,1).
bank <- list()
logprior <- numeric()
add <- function(shapes,mass) {
    bank[[length(bank)+1]] <<- shapes
    logprior <<- c(logprior,rep(log(mass/ncol(shapes)),ncol(shapes)))
}
add(matrix(white,n),1)
add(sapply(seq(-.75,.975,length.out=70),function(a)a^h),1)
a <- expand.grid(seq(-.60,.975,length.out=33),seq(-.8,.8,length.out=19))
add(apply(a,1,function(p)ARMAacf(ar=p[1],ma=p[2],lag.max=n-1)),1)
for(noise in list(0,c(.20,.45,.65))) {
    a <- expand.grid(geo(.6,7,7),geo(8,85,5),seq(.12,.82,length.out=6),noise)
    add(apply(a,1,function(p) p[4]*white + (1-p[4])*(
        (1-p[3])*exp(-time/p[1])+p[3]*exp(-time/p[2]))),.6)
}
a <- expand.grid(seq(-.6,.8,length.out=14),c(.1,.7),c(35,135,400),c(0,.25,.6))
add(apply(a,1,function(p){
    tau <- geo(p[2],p[3],20)
    w <- tau^p[1]
    p[4]*white + (1-p[4])*exp(-outer(time,1/tau))%*%w/sum(w)
}),.9)
for(damping in c(4,14,28)){
    a <- expand.grid(seq_len(n%/%2),1:3,c(.11,.23,.37,.58))
    add(apply(a,1,function(p) {
        mix <- c(.32,.56,.84)[p[2]]
        back <- mix*exp(-time/c(2,5,5)[p[2]])+(1-mix)*white
        (1-p[3])*back+p[3]*exp(-time/damping)*cos(2*pi*p[1]*h/n)
    }),.5)
}
lib <- do.call(cbind,bank)
V <- H%*%lib
leverage <- H[,1]
df <- sum(leverage)
stopifnot(all(V>0),abs(df-ncol(U))<1e-6)
normalize <- function(x){a<-exp(x-max(x)); a/sum(a)}
kernel <- 1/(1+abs(outer(1:v,1:v,"-"))^2)
diag(kernel) <- 0
kernel <- kernel/rowSums(kernel)
features <- sweep(moments[,-1],2,sqrt(1:18),"/")
f <- .15*features+.85*kernel%*%features
sq <- function(a)rowSums(sweep(f,2,a,"-")^2)
ix <- which.min(sq(colMeans(f)))
K <- 4L
for(k in 2:K)ix <- c(ix,which.max(apply(sapply(ix,function(i)sq(f[i,])),1,min)))
centers <- f[ix,]
for(step in 1:6) {
    ass <- max.col(-apply(centers,1,sq),ties.method="first")
    r <- diag(K)[ass,]
    centers <- crossprod(r,f)/pmax(1,colSums(r))
}
mass <- r
for(step in 1:4) {
    alive <- colSums(mass)>1e-8
    r <- r[,alive,drop=FALSE]
    mass <- mass[,alive,drop=FALSE]
    G <- sweep(mass,2,colSums(mass),"/")
    K <- ncol(r)
    scores <- scale.weight <- matrix(0,v,K)
    ac <- sapply(seq_len(K),function(k){
        pooled <- power%*%G[,k]
        ratios <- sweep(1/V,1,as.vector(pooled),"*")
        loss <- log(colSums(leverage*ratios))+colSums(leverage*log(V))/df
        base <- as.vector(lib%*%normalize(logprior-.05*df*sum(r[,k])*loss))
        fitted <- as.vector(response%*%base)
        obs <- crossprod(moments[,1:14],G[,k])
        delta <- solve(response[,1:14],fitted[1]*obs-fitted)*
                 exp(-1.5*((0:13)/14)^2)*sum(r[,k])/(20+sum(r[,k]))
        delta <- c(delta,rep(0,n-14))
        while(min(eigen(toeplitz(.95*base+delta),symmetric=TRUE,only.values=TRUE)$values)<=0) delta <- delta/2
        shape <- (base+delta)/(base[1]+delta[1])
        B <- crossprod(U,toeplitz(shape)%*%U)
        rss <- colSums(z*solve(B,z))
        scores[,k] <<- -.5*(as.numeric(determinant(B)$modulus)+ncol(U)*log(rss))
        scale.weight[,k] <<- 1/rss
        shape
    })
    prior <- .3*matrix(colMeans(r),v,K,byrow=TRUE)+.7*kernel%*%r
    r <- t(apply(scores+1.25*log(prior+1e-8),1,normalize))
    mass <- r*scale.weight
}
est <- ac%*%t(r)
out <- sapply(1:v,function(j) {
   A <- solve(toeplitz(est[,j]))
   inv <- solve(crossprod(X,A%*%X))
   b <- inv%*%crossprod(X,A%*%Y[,j])
   res <- Y[,j]-X%*%b
   se <- sqrt(inv[4,4]*sum(res*(A%*%res))/ncol(U))
   ar <- solve(toeplitz(est[1:6,j]),est[2:7,j])
   c(b[4],se,ar)
})
stopifnot(all(is.finite(out)),max(abs(colSums(t(r))-1))<1e-12)
data <- list(source=path,sha256=digest::digest(file=path,algo="sha256"),R=R.version.string,
             X=X,Y=Y,tr=tr,acf=t(est),weights=r,tests=t(out))
jsonlite::write_json(data,"crates/fmri-reg/tests/fixtures/local_spectrum.json",digits=17,auto_unbox=TRUE)
print(c(components=K,lag1=mean(est[2,]),beta=mean(out[1,]),se=mean(out[2,])))
