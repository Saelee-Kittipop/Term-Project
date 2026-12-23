# GARCH benchmark for formal_v2, estimated with rugarch (Ghalanos).
#
#   Colab : run.py runs this file in the stage "garch_r" (Rscript r/garch_formal_v2.R <run_dir>)
#   RStudio: set RUN_DIR below to the run folder copied from Google Drive, then Source the file.
#
# Inputs  (written by the Python stage "data"):
#   <run_dir>/data/r_settings.csv          key,value  (order grid, horizon, annualization, arms)
#   <run_dir>/data/<arm>_r_input.csv        row,date,r_ref   (row = 0-based panel position)
#   <run_dir>/data/<arm>_windows.csv        window,split,row (forecast origins of each rolling window)
# Outputs (<run_dir>/garch_r/):
#   <arm>_garch_forecasts.csv               window,split,row,date,GARCH,refit_ok   (benchmark, read by Python)
#   <arm>_garch_feature.csv                 window,row,date,garch_feat  (input of LSTM-GARCH variants, read by Python)
#   T_R0_<arm>_pre_garch.csv                ARCH-effect tests on each training block (before any GARCH fit)
#   T_R1_<arm>_aic_grid.csv                 every (p,q) fit on each training block: logLik, k, AIC, BIC, converged
#   T_R2_<arm>_selected.csv                 chosen order per window: parameters, robust SE, persistence, residual tests
#   T_R3_<arm>_test_refits.csv              daily re-estimation in the test block: failures, persistence range
#   R_F1_<arm>_aic_w00.png, R_F2_<arm>_diagnostics_w00.png, R_F3_<arm>_order_by_window.png
#   R_observations.txt, sessionInfo.txt
#
# Method (configs/formal_v2.yaml, baselines.garch), following Roszyk & Slepaczuk (2024):
#   constant mean, GARCH(p,q), normal QMLE; order by AIC over p,q in the configured grid on the training block;
#   validation forecasts filtered with the training parameters; test forecasts re-estimated every day on the latest
#   (train+validation)-length window. Forecast = annualized volatility of the next `horizon` days:
#   sqrt(ann / h * sum_{k=1..h} sigma^2_{t+k|t}).
# LSTM-GARCH feature (as in Roszyk & Slepaczuk, 2024, where the GARCH forecast is an LSTM input): for every panel row a
# window's LSTM sees (lookback rows before the training block through the last test day) the same 5-day forecast made
# with information up to that day: training-block parameters filtered through the data up to the test block, then the
# daily re-estimated test forecasts. Parameters never use data after the training block before the test block.

suppressPackageStartupMessages({ library(rugarch); library(parallel) })

args <- commandArgs(trailingOnly = TRUE)
RUN_DIR <- if (length(args) >= 1) args[1] else "PATH/TO/vix_term_project/runs/formal_v2"   # <- RStudio users edit
stopifnot(dir.exists(file.path(RUN_DIR, "data")))
OUT <- file.path(RUN_DIR, "garch_r"); dir.create(OUT, showWarnings = FALSE)

st <- read.csv(file.path(RUN_DIR, "data", "r_settings.csv"), stringsAsFactors = FALSE)
S <- setNames(st$value, st$key)
P_GRID <- as.integer(strsplit(S[["p"]], ",")[[1]]); Q_GRID <- as.integer(strsplit(S[["q"]], ",")[[1]])
H <- as.integer(S[["horizon"]]); ANN <- as.numeric(S[["annualization"]]); LB <- as.integer(S[["lookback"]])
ARMS <- strsplit(S[["arms"]], ",")[[1]]
CORES <- if (.Platform$OS.type == "windows") 1L else max(1L, detectCores())
logmsg <- function(...) cat(format(Sys.time(), "%H:%M:%S"), ..., "\n", sep = " ")

spec_of <- function(p, q, dist = "norm", fixed = NULL, start = NULL) {
  s <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(p, q)),
                  mean.model = list(armaOrder = c(0, 0), include.mean = TRUE), distribution.model = dist)
  if (!is.null(fixed)) setfixed(s) <- as.list(fixed)
  if (!is.null(start)) setstart(s) <- as.list(start)
  s
}
fit_of <- function(x, p, q, dist = "norm", start = NULL) {
  f <- tryCatch(ugarchfit(spec_of(p, q, dist, start = start), x, solver = "hybrid"), error = function(e) NULL)
  if (is.null(f) || f@fit$convergence != 0) return(NULL)
  f
}
# h-step variance forecasts from parameters and the history ending at origin t (most recent value last)
fc_var <- function(cf, p, q, eps2, sig2, h) {
  om <- cf[["omega"]]; al <- cf[paste0("alpha", seq_len(p))]; be <- cf[paste0("beta", seq_len(q))]
  e <- rev(tail(eps2, p)); s <- rev(tail(sig2, q)); out <- numeric(h)
  for (k in seq_len(h)) {
    v <- om + sum(al * e) + sum(be * s)
    out[k] <- v
    e <- c(v, e)[seq_len(p)]; s <- c(v, s)[seq_len(q)]        # E[eps^2_{t+k}] = sigma^2_{t+k|t}
  }
  out
}
ann_vol <- function(v) sqrt(ANN / H * sum(v)) / 100                       # returns are in percent
jb_p <- function(z) { n <- length(z); s <- mean((z - mean(z))^3) / sd(z)^3; k <- mean((z - mean(z))^4) / sd(z)^4 - 3
  pchisq(n / 6 * (s^2 + k^2 / 4), 2, lower.tail = FALSE) }
arch_lm_p <- function(e, lags = 5) { e2 <- e^2; n <- length(e2)
  X <- sapply(seq_len(lags), function(l) e2[(lags - l + 1):(n - l)]); y <- e2[(lags + 1):n]
  r2 <- summary(lm(y ~ X))$r.squared; pchisq(length(y) * r2, lags, lower.tail = FALSE) }
lb_p <- function(x, lag = 10, fitdf = 0) Box.test(x, lag = lag, type = "Ljung-Box", fitdf = fitdf)$p.value

run_window <- function(arm, k, r, dates, W) {
  ck <- file.path(OUT, sprintf("%s_w%02d.rds", arm, k))
  if (file.exists(ck)) return(readRDS(ck))
  tr <- W$row[W$window == k & W$split == "train"]; va <- W$row[W$window == k & W$split == "val"]
  te <- W$row[W$window == k & W$split == "test"]
  i0 <- min(tr); i1 <- max(tr)
  x <- r[(i0:i1) + 1]                                                    # rows are 0-based
  pre <- data.frame(arm = arm, window = k, train_start = dates[i0 + 1], train_end = dates[i1 + 1], n = length(x),
                    mean = mean(x), sd = sd(x), skew = mean((x - mean(x))^3) / sd(x)^3,
                    excess_kurtosis = mean((x - mean(x))^4) / sd(x)^4 - 3, jarque_bera_p = jb_p(x),
                    ljung_box_r_10_p = lb_p(x), ljung_box_r2_10_p = lb_p(x^2), arch_lm_5_p = arch_lm_p(x - mean(x)))
  # ---- order selection on the training block
  grid <- list(); fits <- list()
  for (p in P_GRID) for (q in Q_GRID) {
    f <- fit_of(x, p, q); key <- paste(p, q)
    if (is.null(f)) { grid[[key]] <- data.frame(p = p, q = q, n = length(x), loglik = NA, k = NA, AIC = NA, BIC = NA,
                                                AIC_per_obs = NA, persistence = NA, converged = FALSE); next }
    ll <- likelihood(f); kk <- length(coef(f)); fits[[key]] <- f
    grid[[key]] <- data.frame(p = p, q = q, n = length(x), loglik = ll, k = kk, AIC = -2 * ll + 2 * kk,
                              BIC = -2 * ll + kk * log(length(x)), AIC_per_obs = infocriteria(f)[1],
                              persistence = persistence(f), converged = TRUE)
  }
  grid <- do.call(rbind, grid); grid$window <- k; grid$arm <- arm
  ok <- grid[grid$converged, ]
  if (!nrow(ok)) stop(sprintf("%s window %d: no GARCH order converged", arm, k))
  best <- ok[which.min(ok$AIC), ]; p <- best$p; q <- best$q
  grid$chosen <- grid$p == p & grid$q == q
  grid$delta_AIC <- grid$AIC - best$AIC
  f <- fits[[paste(p, q)]]; cf <- coef(f)
  z <- as.numeric(residuals(f, standardize = TRUE))
  rob <- f@fit$robust.matcoef
  sb <- tryCatch(signbias(f), error = function(e) NULL)
  ny <- tryCatch(nyblom(f), error = function(e) NULL)
  ft <- fit_of(x, p, q, dist = "std")
  pers <- persistence(f)
  sel <- data.frame(arm = arm, window = k, train_start = dates[i0 + 1], train_end = dates[i1 + 1], p = p, q = q,
                    AIC = best$AIC, AIC_garch11 = grid$AIC[grid$p == 1 & grid$q == 1],
                    persistence = pers, half_life_days = if (pers < 1) log(0.5) / log(pers) else Inf,
                    uncond_vol_ann = if (pers < 1) sqrt(ANN * cf[["omega"]] / (1 - pers)) / 100 else NA,
                    lb_z_10_p = lb_p(z), lb_z2_10_p = lb_p(z^2, fitdf = p + q), arch_lm_z_5_p = arch_lm_p(z),
                    jb_z_p = jb_p(z), sign_bias_joint_p = if (is.null(sb)) NA else sb["Joint Effect", "prob"],
                    nyblom_joint = if (is.null(ny)) NA else ny$JointStat,
                    nyblom_joint_crit5 = if (is.null(ny)) NA else ny$JointCritical[["5%"]],
                    AIC_student_t_same_order = if (is.null(ft)) NA else -2 * likelihood(ft) + 2 * length(coef(ft)),
                    stringsAsFactors = FALSE)
  for (nm in rownames(rob)) {
    sel[[paste0(nm, "_est")]] <- rob[nm, 1]; sel[[paste0(nm, "_robust_se")]] <- rob[nm, 2]
    sel[[paste0(nm, "_p")]] <- rob[nm, 4]
  }
  # ---- validation (and feature rows before the test block): training parameters held fixed, filtered forward
  s0 <- max(0, i0 - LB + 1); s1 <- min(te) - 1
  seg <- r[(s0:s1) + 1]
  flt <- ugarchfilter(spec_of(p, q, fixed = cf), seg, n.old = i1 - s0 + 1)   # recursion start from pre-test data only
  eps2 <- (seg - cf[["mu"]])^2; sig2 <- as.numeric(sigma(flt))^2
  pre_fc <- vapply(s0:s1, function(t) { j <- t - s0 + 1; ann_vol(fc_var(cf, p, q, eps2[1:j], sig2[1:j], H)) }, 0)
  val_fc <- pre_fc[va - s0 + 1]
  # check the hand-written recursion against rugarch on the last validation origin
  jl <- max(va) - s0 + 1
  chk <- ugarchforecast(spec_of(p, q, fixed = cf), data = seg[1:jl], n.ahead = H)
  if (abs(ann_vol(as.numeric(sigma(chk))^2) - val_fc[length(val_fc)]) > 1e-6)
    stop("validation recursion does not match ugarchforecast")
  # ---- test: re-estimated every day on the latest (train+validation)-length window
  L <- max(va) - i0 + 1
  start <- cf; last_cf <- cf; test_fc <- numeric(length(te)); okv <- integer(length(te)); prs <- numeric(length(te))
  for (i in seq_along(te)) {
    t <- te[i]; xs <- r[(max(0, t - L + 1):t) + 1]
    g <- fit_of(xs, p, q, start = start)
    if (!is.null(g)) {
      fc <- ugarchforecast(g, n.ahead = H); test_fc[i] <- ann_vol(as.numeric(sigma(fc))^2)
      start <- coef(g); last_cf <- start; okv[i] <- 1L; prs[i] <- persistence(g)
    } else {                                   # keep the last estimated parameters and filter the latest data
      fl <- ugarchfilter(spec_of(p, q, fixed = last_cf), xs)
      test_fc[i] <- ann_vol(fc_var(last_cf, p, q, (xs - last_cf[["mu"]])^2, as.numeric(sigma(fl))^2, H))
      okv[i] <- 0L; prs[i] <- NA
    }
  }
  fcs <- rbind(data.frame(window = k, split = "val", row = va, date = dates[va + 1], GARCH = val_fc, refit_ok = NA),
               data.frame(window = k, split = "test", row = te, date = dates[te + 1], GARCH = test_fc, refit_ok = okv))
  ref <- data.frame(arm = arm, window = k, p = p, q = q, test_start = dates[min(te) + 1], test_end = dates[max(te) + 1],
                    test_days = length(te), refit_failures = sum(okv == 0), estimation_window = L,
                    persistence_min = min(prs, na.rm = TRUE), persistence_median = median(prs, na.rm = TRUE),
                    persistence_max = max(prs, na.rm = TRUE))
  feat <- rbind(data.frame(window = k, row = s0:s1, date = dates[(s0:s1) + 1], garch_feat = pre_fc),
                data.frame(window = k, row = te, date = dates[te + 1], garch_feat = test_fc))
  res <- list(pre = pre, grid = grid, sel = sel, fcs = fcs, ref = ref, feat = feat, fit = if (k == 0) f else NULL, x = if (k == 0) x else NULL)
  saveRDS(res, ck)
  res
}

plots <- function(arm, R) {
  g0 <- R[[1]]$grid
  png(file.path(OUT, sprintf("R_F1_%s_aic_w00.png", arm)), 900, 700, res = 130)
  m <- matrix(g0$delta_AIC, nrow = length(P_GRID), byrow = TRUE, dimnames = list(P_GRID, Q_GRID))
  image(seq_along(Q_GRID), seq_along(P_GRID), t(m), col = hcl.colors(30, "Blues", rev = TRUE), axes = FALSE,
        xlab = "q (GARCH lags, beta)", ylab = "p (ARCH lags, alpha)",
        main = sprintf("%s window 0: AIC minus best AIC", arm))
  axis(1, seq_along(Q_GRID), Q_GRID); axis(2, seq_along(P_GRID), P_GRID)
  hi <- max(m, na.rm = TRUE)
  for (i in seq_along(P_GRID)) for (j in seq_along(Q_GRID)) text(j, i, ifelse(is.na(m[i, j]), "n/c", sprintf("%.1f", m[i, j])),
                                                               col = ifelse(!is.na(m[i, j]) && m[i, j] > 0.6 * hi, "white", "black"))
  dev.off()
  f <- R[[1]]$fit; x <- R[[1]]$x; z <- as.numeric(residuals(f, standardize = TRUE))
  png(file.path(OUT, sprintf("R_F2_%s_diagnostics_w00.png", arm)), 1400, 1000, res = 130)
  par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))
  plot(abs(x), type = "h", col = "grey70", main = "|return| (%) and conditional SD", xlab = "training day", ylab = "%")
  lines(as.numeric(sigma(f)), col = "#e07b39", lwd = 1.2)
  qqnorm(z, main = "QQ plot of standardized residuals", pch = 20, cex = 0.4); qqline(z, col = "red")
  acf(z^2, lag.max = 30, main = "ACF of squared standardized residuals")
  ni <- newsimpact(f); plot(ni$zx, ni$zy, type = "l", lwd = 2, main = "News impact curve", xlab = ni$xexpr, ylab = ni$yexpr)
  dev.off()
  sel <- do.call(rbind, lapply(R, function(z) z$sel[c("window", "p", "q")]))
  png(file.path(OUT, sprintf("R_F3_%s_order_by_window.png", arm)), 1100, 600, res = 130)
  plot(sel$window, sel$p, type = "b", pch = 19, ylim = range(c(P_GRID, Q_GRID)), xlab = "window", ylab = "order",
       main = sprintf("%s: GARCH order chosen by AIC in each window", arm), col = "#1f77b4")
  lines(sel$window, sel$q, type = "b", pch = 17, col = "#e07b39")
  legend("topright", c("p (ARCH)", "q (GARCH)"), pch = c(19, 17), col = c("#1f77b4", "#e07b39"), bty = "n")
  dev.off()
}

obs <- c(sprintf("GARCH benchmark estimated with rugarch %s, %s", packageVersion("rugarch"), R.version.string),
         sprintf("order grid p = {%s}, q = {%s}; normal QMLE; horizon %d days", S[["p"]], S[["q"]], H), "")
for (arm in ARMS) {
  rin <- read.csv(file.path(RUN_DIR, "data", sprintf("%s_r_input.csv", arm)), stringsAsFactors = FALSE)
  W <- read.csv(file.path(RUN_DIR, "data", sprintf("%s_windows.csv", arm)), stringsAsFactors = FALSE)
  r <- rin$r_ref * 100; dates <- rin$date
  stopifnot(all(rin$row == seq_along(r) - 1))
  ks <- sort(unique(W$window))
  logmsg(sprintf("[garch_r] %s: %d windows on %d cores", arm, length(ks), CORES))
  t0 <- Sys.time()
  R <- mclapply(ks, function(k) run_window(arm, k, r, dates, W), mc.cores = CORES, mc.preschedule = FALSE)
  bad <- vapply(R, function(z) inherits(z, "try-error") || is.null(z$fcs), logical(1))
  if (any(bad)) stop(paste("window failed:", paste(ks[bad], collapse = ","), "\n", R[bad][[1]]))
  logmsg(sprintf("[garch_r] %s done in %.1f min", arm, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  pick <- function(nm) {                       # row-bind, filling parameters absent from smaller orders with NA
    L <- lapply(R, `[[`, nm); cols <- unique(unlist(lapply(L, names)))
    do.call(rbind, lapply(L, function(d) { for (c in setdiff(cols, names(d))) d[[c]] <- NA; d[cols] }))
  }
  write.csv(pick("pre"), file.path(OUT, sprintf("T_R0_%s_pre_garch.csv", arm)), row.names = FALSE)
  write.csv(pick("grid"), file.path(OUT, sprintf("T_R1_%s_aic_grid.csv", arm)), row.names = FALSE)
  sel <- pick("sel"); write.csv(sel, file.path(OUT, sprintf("T_R2_%s_selected.csv", arm)), row.names = FALSE)
  ref <- pick("ref"); write.csv(ref, file.path(OUT, sprintf("T_R3_%s_test_refits.csv", arm)), row.names = FALSE)
  write.csv(pick("fcs"), file.path(OUT, sprintf("%s_garch_forecasts.csv", arm)), row.names = FALSE)
  write.csv(pick("feat"), file.path(OUT, sprintf("%s_garch_feature.csv", arm)), row.names = FALSE)
  plots(arm, R)
  pre <- pick("pre"); ord <- table(paste0("(", sel$p, ",", sel$q, ")"))
  obs <- c(obs, sprintf("[%s] %d windows", arm, nrow(sel)),
    sprintf("  before fitting: ARCH-LM(5) p < 0.05 in %d of %d training blocks; Jarque-Bera p < 0.05 in %d of %d",
            sum(pre$arch_lm_5_p < 0.05), nrow(pre), sum(pre$jarque_bera_p < 0.05), nrow(pre)),
    sprintf("  orders chosen by AIC: %s", paste(names(ord), ord, sep = " x", collapse = ", ")),
    sprintf("  GARCH(1,1) AIC minus chosen AIC: median %.1f, max %.1f", median(sel$AIC_garch11 - sel$AIC),
            max(sel$AIC_garch11 - sel$AIC)),
    sprintf("  persistence (training fit): %.3f to %.3f; half-life %.0f to %.0f days", min(sel$persistence),
            max(sel$persistence), min(sel$half_life_days), max(sel$half_life_days)),
    sprintf("  after fitting: Ljung-Box(10) on z^2 p > 0.05 in %d of %d; ARCH-LM(5) on z p > 0.05 in %d of %d",
            sum(sel$lb_z2_10_p > 0.05), nrow(sel), sum(sel$arch_lm_z_5_p > 0.05), nrow(sel)),
    sprintf("  Jarque-Bera on z p < 0.05 in %d of %d (normal QMLE: robust SE reported)", sum(sel$jb_z_p < 0.05), nrow(sel)),
    sprintf("  Student-t AIC lower than normal AIC (same order) in %d of %d (observation only; not used)",
            sum(sel$AIC_student_t_same_order < sel$AIC, na.rm = TRUE), nrow(sel)),
    sprintf("  Nyblom joint statistic above its 5%% critical value in %d of %d", sum(sel$nyblom_joint > sel$nyblom_joint_crit5, na.rm = TRUE), nrow(sel)),
    sprintf("  test: %d daily re-estimations, %d failures (last parameters kept)", sum(ref$test_days), sum(ref$refit_failures)), "")
}
writeLines(obs, file.path(OUT, "R_observations.txt"))
writeLines(capture.output(sessionInfo()), file.path(OUT, "sessionInfo.txt"))
ins <- c("r_settings.csv", sprintf("%s_r_input.csv", ARMS), sprintf("%s_windows.csv", ARMS))
write.csv(data.frame(file = ins, md5 = unname(tools::md5sum(file.path(RUN_DIR, "data", ins)))),
          file.path(OUT, "inputs_md5.csv"), row.names = FALSE)   # lets Python check the R output matches its data
cat(obs, sep = "\n")
