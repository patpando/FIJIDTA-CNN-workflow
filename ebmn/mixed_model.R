# Mixed-effects statistics for ebmn (called by ebmn/mixed.py; can also be run by hand).
#
#   Rscript mixed_model.R <folder> [<folder>/settings.txt is read]
#
# <folder>/ebs.csv   one row per EB: group, image_id, cell_id, value (and batch, if used)
# <folder>/cells.csv optional, one row per cell: group, image_id, EBs (and batch)
# settings.txt       key=value lines: control, random (cell | image_cell | batch_cell |
#                    batch_image_cell),
#                    nsim, seed
#
# EB measure: Gamma GLMM with log link, value ~ group + random effects (glmmTMB), then Dunnett
# comparisons of every group with the control (emmeans trt.vs.ctrl, ratios of means).
# EBs per cell: negative binomial GLMM (nbinom2) with image (and batch) as random effects.
# Diagnostics: simulation-based quantile residuals (the idea of the DHARMa package, written out
# here so only glmmTMB and emmeans are needed), dispersion, random-effect normality, convergence.

need <- c("glmmTMB", "emmeans")
miss <- need[!vapply(need, requireNamespace, logical(1), quietly = TRUE)]
if (length(miss)) {
  cat("MISSING_R_PACKAGES:", paste(miss, collapse = ","), "\n")
  quit(status = 3)
}
suppressPackageStartupMessages({library(glmmTMB); library(emmeans)})

dir <- commandArgs(TRUE)[1]
kv <- readLines(file.path(dir, "settings.txt"))
s <- setNames(sub("^[^=]*=", "", kv), sub("=.*$", "", kv))
get <- function(k, d) if (!is.na(s[k]) && nzchar(s[k])) s[[k]] else d
control <- get("control", NA)
random <- get("random", "cell")
nsim <- as.integer(get("nsim", "500"))
set.seed(as.integer(get("seed", "1")))
out <- function(x, name) write.csv(x, file.path(dir, name), row.names = FALSE)

df <- read.csv(file.path(dir, "ebs.csv"), stringsAsFactors = FALSE)
df <- df[is.finite(df$value) & df$value > 0, ]
df$group <- relevel(factor(df$group), ref = control)
df$image_id <- factor(df$image_id)
df$cell_id <- factor(df$cell_id)
has_batch <- "batch" %in% names(df) && length(unique(df$batch)) > 1
if (has_batch) df$batch <- factor(df$batch)

re_terms <- list(cell = "(1 | cell_id)",
                 image_cell = "(1 | image_id) + (1 | cell_id)",
                 batch_cell = "(1 | batch) + (1 | cell_id)",
                 batch_image_cell = "(1 | batch) + (1 | image_id) + (1 | cell_id)")
if (!has_batch) re_terms$batch_cell <- re_terms$batch_image_cell <- NULL
if (!random %in% names(re_terms)) random <- "cell"

fit <- function(re, family = Gamma(link = "log"))
  suppressWarnings(glmmTMB(as.formula(paste("value ~ group +", re)), family = family, data = df))

dunnett <- function(m) {
  e <- emmeans(m, trt.vs.ctrl ~ group, type = "response")
  d <- as.data.frame(summary(e$contrasts, infer = TRUE))
  names(d)[names(d) %in% c("asymp.LCL", "lower.CL")] <- "lower"
  names(d)[names(d) %in% c("asymp.UCL", "upper.CL")] <- "upper"
  d[, intersect(c("contrast", "ratio", "SE", "lower", "upper", "z.ratio", "p.value"), names(d))]
}

# every random-effect structure, Gamma; the chosen one with a lognormal error model too
models <- lapply(re_terms, fit)
models[[paste0(random, "_lognormal")]] <- fit(re_terms[[random]], lognormal(link = "log"))
cmp <- do.call(rbind, lapply(names(models), function(n) {
  m <- models[[n]]
  data.frame(model = n, family = family(m)$family, random = re_terms[[sub("_lognormal$", "", n)]],
             AIC = AIC(m), converged = isTRUE(m$sdr$pdHess), chosen = n == random)
}))
cmp$dAIC <- cmp$AIC - min(cmp$AIC, na.rm = TRUE)
out(cmp, "model_comparison.csv")

dun_all <- do.call(rbind, lapply(names(models), function(n) {
  d <- tryCatch(dunnett(models[[n]]), error = function(e) NULL)
  if (is.null(d)) return(NULL)
  cbind(model = n, d)
}))
out(dun_all, "dunnett_all_models.csv")

m <- models[[random]]
dun <- dunnett(m)
out(dun, "dunnett.csv")
emm <- as.data.frame(emmeans(m, ~ group, type = "response"))
names(emm)[names(emm) %in% c("asymp.LCL", "lower.CL")] <- "lower"
names(emm)[names(emm) %in% c("asymp.UCL", "upper.CL")] <- "upper"
emm$EBs <- as.integer(table(df$group)[as.character(emm$group)])
emm$cells <- as.integer(tapply(df$cell_id, df$group, function(x) length(unique(x)))[as.character(emm$group)])
emm$images <- as.integer(tapply(df$image_id, df$group, function(x) length(unique(x)))[as.character(emm$group)])
out(emm, "group_means.csv")
vc <- VarCorr(m)$cond
re_sd <- data.frame(term = names(vc), sd_log_scale = vapply(vc, function(v) attr(v, "stddev")[[1]], numeric(1)))
out(re_sd, "random_effects.csv")

# ---- diagnostics: simulated quantile residuals
sims <- as.matrix(simulate(m, nsim = nsim))
n <- nrow(df)
r <- vapply(seq_len(n), function(i) mean(sims[i, ] < df$value[i]) + runif(1) * mean(sims[i, ] == df$value[i]), 0)
outl <- sum(r == 0 | r == 1)  # outside every simulation
r <- pmin(pmax(r, 1 / (2 * nsim)), 1 - 1 / (2 * nsim))
ks <- suppressWarnings(ks.test(r, "punif"))
sm <- rowMeans(sims)
obs_disp <- var(df$value - sm)
sim_disp <- apply(sims, 2, function(x) var(x - sm))
p_disp <- min(1, 2 * min(mean(sim_disp >= obs_disp), mean(sim_disp <= obs_disp)))
p_out <- binom.test(outl, n, p = 2 / (nsim + 1))$p.value
cre <- ranef(m)$cond$cell_id[, 1]
p_re <- if (length(cre) >= 3 && length(cre) <= 5000) shapiro.test(cre)$p.value else NA
diag <- data.frame(
  check = c("residuals uniform (KS)", "dispersion", "outliers", "cell effects normal (Shapiro-Wilk)", "converged"),
  statistic = c(unname(ks$statistic), obs_disp / mean(sim_disp), outl, NA, NA),
  p_value = c(ks$p.value, p_disp, p_out, p_re, NA),
  ok = c(ks$p.value >= 0.05, p_disp >= 0.05, p_out >= 0.05, is.na(p_re) || p_re >= 0.05, isTRUE(m$sdr$pdHess)),
  meaning = c("the model's distribution fits the EB values",
              "spread of EB values as the model expects (ratio near 1)",
              "EB values outside every simulation, as many as chance gives",
              "cell-to-cell differences look normal on the log scale",
              "the fit found a proper optimum (positive-definite Hessian)"))
out(diag, "diagnostics.csv")
out(data.frame(df[, c("group", "image_id", "cell_id", "value")], residual = r, fitted = fitted(m)), "residuals.csv")

png(file.path(dir, "diagnostics.png"), width = 1600, height = 1200, res = 160)
par(mfrow = c(2, 2), mar = c(5.5, 4.2, 2.5, 1))
plot(qunif(ppoints(n)), sort(r), pch = 16, cex = .5, xlab = "Expected (uniform)",
     ylab = "Simulated quantile residual", main = sprintf("Residual QQ (KS p = %.2g)", ks$p.value))
abline(0, 1, col = "#D55E00", lwd = 2)
boxplot(r ~ df$group, xlab = "", ylab = "Quantile residual", main = "Residuals by group", las = 2, col = "grey90")
abline(h = c(.25, .5, .75), lty = 2, col = "grey50")
qqnorm(cre, pch = 16, cex = .5, main = "Cell random effects (log scale)"); qqline(cre, col = "#D55E00", lwd = 2)
hist(sim_disp, breaks = 40, col = "grey85", border = "white", xlim = range(c(sim_disp, obs_disp)),
     main = sprintf("Dispersion (p = %.2g)", p_disp), xlab = "Simulated variance of residuals")
abline(v = obs_disp, col = "#D55E00", lwd = 2)
invisible(dev.off())

# ---- EBs per cell (cells with none count too)
if (file.exists(file.path(dir, "cells.csv"))) {
  cc <- read.csv(file.path(dir, "cells.csv"), stringsAsFactors = FALSE)
  cc <- cc[is.finite(cc$EBs), ]
  cc$group <- relevel(factor(cc$group), ref = control)
  cc$image_id <- factor(cc$image_id)
  re_c <- "(1 | image_id)"
  if ("batch" %in% names(cc) && length(unique(cc$batch)) > 1 && startsWith(random, "batch"))
    re_c <- "(1 | batch) + (1 | image_id)"
  f <- as.formula(paste("EBs ~ group +", re_c))
  mc <- suppressWarnings(glmmTMB(f, family = nbinom2, data = cc))
  mp <- suppressWarnings(glmmTMB(f, family = poisson, data = cc))
  use <- if (is.finite(AIC(mc)) && AIC(mc) <= AIC(mp)) mc else mp
  e <- emmeans(use, trt.vs.ctrl ~ group, type = "response")
  d <- as.data.frame(summary(e$contrasts, infer = TRUE))
  names(d)[names(d) %in% c("asymp.LCL", "lower.CL")] <- "lower"
  names(d)[names(d) %in% c("asymp.UCL", "upper.CL")] <- "upper"
  d$family <- family(use)$family
  out(d, "cells_dunnett.csv")
  em <- as.data.frame(emmeans(use, ~ group, type = "response"))
  names(em)[names(em) %in% c("asymp.LCL", "lower.CL")] <- "lower"
  names(em)[names(em) %in% c("asymp.UCL", "upper.CL")] <- "upper"
  names(em)[names(em) %in% c("rate", "response")] <- "EBs_per_cell"
  em$cells <- as.integer(table(cc$group)[as.character(em$group)])
  out(em, "cells_group_means.csv")
  out(data.frame(model = c("poisson", "nbinom2"), random = re_c, AIC = c(AIC(mp), AIC(mc)),
                 chosen = c(identical(use, mp), identical(use, mc))), "cells_model_comparison.csv")
}
cat("OK\n")
