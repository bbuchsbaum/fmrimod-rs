x <- cos(outer(0:479, 0:63) * 0.005)
x[,2] <- x[,3]
s <- svd(x)
v <- s$v[,s$d > 1e-8 * max(s$d)]
residual <- sqrt(colSums((diag(64) - tcrossprod(v))^2))[1:32]
stopifnot(ncol(v) == 57L, min(residual) > 0.01)
print(c(rank = ncol(v), min_error = min(residual)))
print(predict(poly(c(-1,0,1,2,4,7),3),c(-.5,1,6)), digits = 16)

x <- c(0, .4, 1.7, 2.1, 4.8, 5)
y <- c(0, .1, 1, .65, -.15, 0)
v <- c(5, 1.9, 0, .25, 4.999999, 3.7, 1.9)
print(splinefun(x, y, method = "natural")(v), digits = 17)
