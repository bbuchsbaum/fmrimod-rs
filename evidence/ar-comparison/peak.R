# Direct evaluation on the complete frequency grid, without an FFT.
options(digits=17)
x <- as.matrix(read.table("design.txt"))
tr <- scan("tr.txt", quiet=TRUE)
g <- drop(x %*% solve(crossprod(x), tail(diag(ncol(x)), 1)[1, ]))
n <- nrow(x)
lags <- 0:(n-1L)
products <- sapply(lags, function(k) {
  i <- seq_len(n-k)
  sum(g[i]*g[i+k])
})
a <- 2 * products * exp(-tr * lags / 18)
a[1] <- products[1]
grid <- (0:4096)/(8192*tr)
values <- drop(cos(outer(grid, lags*tr) * 2*pi) %*% a)
j <- which.max(values)
k <- exp(-abs(outer(lags,lags,"-"))*tr/18) * cos(outer(lags,lags,"-")*tr*2*pi*grid[j])
stopifnot(abs(drop(crossprod(g,k %*% g)) - values[j]) < 1e-11)
write.table(c(grid[j], values[j]),"peak.txt", row.names=FALSE, col.names=FALSE)
