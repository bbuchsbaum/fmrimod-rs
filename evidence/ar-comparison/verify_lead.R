# Reconstruct the five comparisons separately for simulations and each cohort.
# Run after check_study.py so the source and row identities have been checked.
args <- commandArgs(TRUE)
stopifnot(length(args) == 1L)
receipt <- function(name) file.path(args[[1]], name)
read.design <- function(key) {
    m <- jsonlite::read_json(receipt(paste0(key, ".json")))
    f <- gzfile(receipt(paste0(key, "-maps.csv.gz")), "rt")
    on.exit(close(f))
    d <- read.csv(f, check.names = FALSE)
    stopifnot(nrow(d) == 5000L, !anyDuplicated(d$input), m$task == key)
    list(data = d, estimates = m$estimation)
}
designs <- lapply(c("block40", "block28"), read.design)
stopifnot(!length(intersect(designs[[1]]$data$input, designs[[2]]$data$input)))
primary <- jsonlite::read_json(receipt("primary.json"))
public <- jsonlite::read_json(receipt("public.json"))
people <- read.csv(receipt("public.csv"))
peers <- c("AFNI", "FILM", "SPM-AR", "SPM-FAST", "REML")
compare <- function(actual, oracle) {
    expected <- c(oracle$estimate, oracle$lo95, oracle$hi95, oracle$lo99, oracle$hi99)
    stopifnot(length(expected) == 5L, max(abs(actual - expected)) < 1e-10)
}
# Welch limits for the average of two independent paired means. Negating
# the second one allows using the difference implemented by stats::t.test.
pair <- function(a, b = NULL) {
    ci <- function(p) {
        if (is.null(b)) t.test(a, conf.level = p)$conf.int
        else t.test(a, -b, conf.level = p)$conf.int / 2
    }
    c(if (is.null(b)) mean(a) else mean(c(a, b)), ci(.95), ci(.99))
}
sim <- function(k) {
    get.scores <- function(entry, loss) {
        x <- entry$data
        # All planned methods must cover all target locations here.
        for (m in c("adaptive", k)) {
            stopifnot(entry$estimates[[m]]$attempts == 270000L,
                      entry$estimates[[m]]$missing == 0L)
        }
        x[[paste0(loss, "_adaptive")]] - x[[paste0(loss, "_", k)]]
    }
    values <- lapply(designs, get.scores, loss = "acf")
    result <- pair(values[[1]], values[[2]])
    compare(result, primary$methods[[k]]$paired)
    compare(result, primary$methods[[k]]$paired_penalty)
    c(n = 10000, result)
}
rest <- function(site, k) {
    extract <- function(m) {
        sub <- people[people$method == m & people$study == site, ]
        stopifnot(nrow(sub) == 27L, !anyDuplicated(sub$subject),
                  all(sub$targets == sub$predictions), all(sub$targets == sub$paired))
        sub[order(sub$subject), ]
    }
    a <- extract("adaptive")
    b <- extract(k)
    stopifnot(identical(a$subject, b$subject))
    result <- pair(a$mean_loss - b$mean_loss)
    compare(result, public[[site]]$methods[[k]]$paired)
    c(n = 27, result)
}
out <- do.call(rbind, lapply(c("primary", "ds003673", "ds003592"), function(key) {
    d <- t(vapply(peers, function(k) if (key == "primary") sim(k) else rest(key, k), numeric(6)))
    colnames(d) <- c("n", "difference", "lo95", "hi95", "lo99", "hi99")
    ok <- all(d[, "hi99"] < 0)
    target <- if (key == "primary") primary$meets_simulation_gate else public[[key]]$meets_public_gate
    stopifnot(ok == target)
    data.frame(endpoint = key, method = peers, d, leads = ok, row.names = NULL)
}))
write.csv(out, stdout(), row.names = FALSE, quote = FALSE)
