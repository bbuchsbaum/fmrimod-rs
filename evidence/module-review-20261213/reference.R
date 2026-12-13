options(digits = 15)
print(R.version.string)
print(packageVersion("splines"))
for (h in c(1, 2)) {
    d <- splines::splineDesign(rep(c(0, h), each = 4), c(0, h/2, h),
                               ord = 4, derivs = rep(2, 3))
    expected <- rbind(c(6, -12, 6, 0), c(3, -3, -3, 3), c(0, 6, -12, 6)) / h^2
    stopifnot(max(abs(d - expected)) < 1e-12)
    print(d)
}
v <- c(0, 1.5, 3.75, 4.999999, 5)
natural <- splinefun(0:5, 0:5, method = "natural")
stopifnot(max(abs(natural(v) - v)) < 1e-12)
print(natural(v))
# Direct OLS check for the single-feature slope test. The integer oracle in
# group.rs separately counts all assignments without using lm or any tolerance.
perms <- function(z) {
    if (length(z) == 1) return(matrix(z, 1))
    do.call(rbind, lapply(seq_along(z), function(i) cbind(z[i], perms(z[-i]))))
}
x <- 0:5
response <- c(1, 2, 4, 8, 7, 6)
stat <- function(y) abs(coef(summary(lm(y ~ x)))[2, "t value"])
ts <- apply(perms(response), 1, stat)
observed <- stat(response)
stopifnot(length(ts) == 720, sum(ts >= observed - 1e-10) == 40,
          sum(abs(ts - observed) < 1e-10) == 12)
print(c(t = observed, p = mean(ts >= observed - 1e-10)))
