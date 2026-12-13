# Independent reference using an explicit orthogonal residual basis and
# quadratic forms. This includes an exactly redundant nuisance column.
path <- "evidence/ar-comparison/pooling.R"
i <- 0:42
x <- cbind(1, i/43, cos(i*.19), sin(i*.41), i/86)
y <- as.numeric(400 - 12*x[,2]+sin(i*.29)+cos(i^2*.125))
q <- qr(x)
stopifnot(q$rank == 4L)
u <- qr.Q(q, complete=TRUE)[,-seq_len(q$rank)]
z <- drop(crossprod(u,y))
r <- list(as.numeric(!i), .94^i, (-.58)^i, .7*exp(-i/7)*cos(.39*i)+.3*.6^i)
loss <- vapply(r, function(a) {
    v <- crossprod(u,toeplitz(a)%*%u)
    0.5*(as.numeric(determinant(v,logarithm=TRUE)$modulus)/ncol(u)+
        log(sum(z*solve(v,z))/sum(z^2)))
}, 0.)
stopifnot(abs(loss[1])<1e-12)
data <- list(source=path,sha256=digest::digest(file=path,algo="sha256"),R=R.version.string,
             design=x,y=y,acf=do.call(rbind,r),scores=loss)
jsonlite::write_json(data,"crates/fmrimod/tests/fixtures/pooling.json",digits=17,auto_unbox=TRUE)
print(loss)
