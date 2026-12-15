# Recompute the within-run choices and paired losses without the Python scorers.
args <- commandArgs(TRUE)
stopifnot(length(args) == 1L)
file <- function(name) file.path(args[[1L]], name)
load.csv <- function(name) {
    read.csv(file(name), check.names = FALSE, na.strings = c("", "nan", "NaN"),
             stringsAsFactors = FALSE)
}
load.json <- function(name) jsonlite::read_json(file(name))
close.to <- function(a, b) {
    stopifnot(length(a) == length(b), identical(is.finite(a), is.finite(b)),
              all(abs(a[is.finite(a)] - b[is.finite(b)]) < 1e-10))
}
check.mean <- function(values, ref) {
    x <- values[is.finite(values)]
    n <- length(x)
    stopifnot(ref$n == n)
    if (n < 2) {
        stopifnot(is.null(ref$estimate))
        return(invisible(NULL))
    }
    radius <- qt(.975, n - 1L) * sd(x) / sqrt(n)
    close.to(mean(x) + c(0, -radius, radius), c(ref$estimate, ref$lo95, ref$hi95))
}
by.unit <- function(x) paste(x$panel, x$index, sep = "/")
align <- function(x, d) {
    ids <- by.unit(d)
    available <- by.unit(x)
    stopifnot(!anyDuplicated(ids), !anyDuplicated(available), all(ids %in% available))
    x[match(ids, available), , drop = FALSE]
}
methods <- c("adaptive", "local-AR6", "nonspatial", "shared-shape")
four <- load.json("shared-results.json")$panels
decisions <- load.csv("shared-choices.csv")
stopifnot(nrow(decisions) == 3510L, length(four) == 8L)
for (sim in c(TRUE, FALSE)) {
    prefix <- if (sim) "selection" else "motor"
    d <- load.csv(paste0(prefix, "-choices.csv"))
    extra <- align(load.csv(if (sim) "shared-simulate.csv" else "shared-motor.csv"), d)
    ledger <- align(load.csv(if (sim) "selection-loss.csv.gz" else "motor.csv"), d)
    joined <- align(decisions, d)
    stopifnot(nrow(d) == (if (sim) 3500L else 10L), all(d$assessment == extra$assessment))
    mean.loss <- (d[paste0("loss0_", methods[1:3])] + d[paste0("loss1_", methods[1:3])])/2
    loss <- cbind(as.matrix(mean.loss), (extra$loss0 + extra$loss1)/2)
    three <- methods[max.col(-loss[,1:3], ties.method = "first")]
    three[!is.na(d$error) | pmin(d$common0, d$common1) < 244] <- "failed"
    selected <- methods[max.col(-loss, ties.method = "first")]
    full <- pmin(d$common0, d$common1, extra$common0, extra$common1) == 256
    selected[!full | !is.na(d$error)] <- "failed"
    stopifnot(all(three == d$method), all(three == joined$three), all(selected == joined$four))
    for (panel in unique(d$panel)) {
        ix <- which(d$panel == panel)
        record <- four[[panel]]
        counts <- unlist(record$decisions)
        stopifnot(length(ix) == (if (sim) 500L else 10L),
                  sum(counts) == length(ix), all(table(selected[ix])[names(counts)] == counts))
        for (metric in names(record$scores)) {
            rec <- record$scores[[metric]]
            if (!rec$full_support) next
            values <- as.matrix(ledger[paste0(metric, "_", methods)])
            values <- cbind(values, if (metric == "penalized") 1 else NA_real_)
            y <- values[cbind(ix, match(selected[ix], c(methods, "failed")))]
            check.mean(y, rec$mean)
            for (m in names(rec$four_minus_method)) {
                interval <- rec$four_minus_method[[m]]
                if (!is.null(interval)) {
                    check.mean(y - ledger[[paste0(metric, "_", m)]][ix], interval)
                }
            }
        }
        cat(panel, "choices verified", length(ix), "\n")
    }
}
# The actual held-out motor comparison for the fixed primary model.
for (m in c("AFNI", "SPM-FAST")) {
    x <- ledger$loss_adaptive - ledger[[paste0("loss_", m)]]
    stopifnot(length(x) == 10L, all(is.finite(x)))
    cat("motor adaptive minus", m, "ahead", sum(x < 0), "mean and 95% limits",
        mean(x), as.numeric(t.test(x)$conf.int), "\n")
}
replay <- load.json("pooling-replay-choices.json")$records
scores <- load.csv("pooling-replay.csv")
ref <- load.json("pooling-replay.json")$cohorts
stopifnot(length(replay) == 70L, nrow(scores) == 70L)
for (i in seq_along(replay)) {
    r <- replay[[i]]
    stopifnot(r$study == scores$study[i], r$subject == scores$subject[i])
    if (!is.null(r$decision$error)) {
        stopifnot(scores$chosen[i] == "failed", is.na(scores$selected[i]))
    } else {
        idx <- which.min(colMeans(do.call(rbind, lapply(r$decision$loss, unlist))))
        m <- methods[idx]
        stopifnot(m == scores$chosen[i], scores$selected[i] == scores[[m]][i])
    }
}
for (site in names(ref)) {
    a <- scores[scores$study == site, ]
    peers <- ref[[site]]$selected_minus_method
    for (m in names(peers)) check.mean(a$selected - a[[m]], peers[[m]])
}
cat("All 70 replay choices and their prediction comparisons verified\n")

# Separate diagnostic for the incomplete four-way trials only.
support <- load.json("shared-support.json")
extra <- load.csv("shared-support.csv")
stopifnot(support$assessments == nrow(extra), !anyDuplicated(by.unit(extra)),
          setequal(by.unit(extra), by.unit(decisions[decisions$four == "failed", ])))
for (sim in c(TRUE, FALSE)) {
    prefix <- if (sim) "selection" else "motor"
    d <- load.csv(paste0(prefix, "-choices.csv"))
    ledger <- align(load.csv(if (sim) "selection-loss.csv.gz" else "motor.csv"), d)
    chosen <- align(decisions, d)$four
    missing <- chosen == "failed"
    x <- align(extra, d[missing, ])
    for (k in 0:1) {
        n <- x[[paste0("common", k)]]
        stopifnot(all(n >= 244), all(n == d[missing, paste0("common", k)]))
        stopifnot(all(x[[paste0("max_error", k)]] < 1e-6))
        for (m in methods[1:3]) {
            v <- paste0("loss", k, "_", m)
            stopifnot(all(abs(d[missing,v] - x[[v]]) < 1e-6))
        }
    }
    losses <- sapply(methods, function(m) {
        z <- if (m == "shared-shape") x else d[missing, ]
        z[[paste0("loss0_", m)]] + z[[paste0("loss1_", m)]]
    })
    chosen[missing] <- methods[max.col(-losses, ties.method = "first")]
    stopifnot(all(chosen[missing] == x$method))
    for (panel in unique(d$panel)) {
        ix <- which(d$panel == panel)
        record <- support$panels[[panel]]
        counts <- unlist(record$counts)
        stopifnot(sum(counts) == length(ix), all(table(chosen[ix])[names(counts)] == counts))
        for (metric in names(record$scores)) {
            rec <- record$scores[[metric]]
            values <- as.matrix(ledger[paste0(metric, "_", methods)])
            y <- values[cbind(ix, match(chosen[ix], methods))]
            check.mean(y, rec$mean)
            for (m in names(rec$four_minus_method)) {
                check.mean(y - ledger[[paste0(metric, "_", m)]][ix], rec$four_minus_method[[m]])
            }
        }
    }
}
cat("Exact common-support sensitivity verified for", nrow(extra), "incomplete assessments\n")
