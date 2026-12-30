# Repeats calc.py's estimates and margins of error with the R package "survey" (Lumley).
# Usage: Rscript check.R path/to/Wellcome_022026_NEW_CHINA_PUBLIC_RELEASE.csv > check.txt
suppressMessages(library(survey))
d <- read.csv(commandArgs(TRUE)[1], fileEncoding = "UTF-8-BOM", na.strings = c("NA", " ", ""))
EU <- strsplit("AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE", " ")[[1]]
P <- list("United States" = "USA", "United Kingdom" = "GBR", "European Union" = EU, Kenya = "KEN", Malawi = "MWI", "South Africa" = "ZAF")
bg <- c("AGE_COHORT", "WP1219", "WP3117", "INCOME_5", "DEGURBA")
cat("Data file SHA-256:", strsplit(system2("sha256sum", shQuote(commandArgs(TRUE)[1]), stdout = TRUE), " ")[[1]][1], "\n", R.version.string, ", survey package ", as.character(packageVersion("survey")), ", ", nrow(d), " people in the file\n", sep = "")
for (rule in c("average", "adjust")) { options(survey.lonely.psu = rule); cat("One-cluster strata:", rule, "\n")
  for (n in names(P)) {
    s <- d[d$COUNTRY_ISO3 %in% P[[n]], ]; s$id <- seq_len(nrow(s))
    s$st <- paste(s$COUNTRY_ISO3, s$WP12258); s$cl <- ifelse(is.na(s$WP12259), paste0("p", s$id), paste0("c", s$WP12259))
    s$y <- as.numeric(s$WP19996 %in% 1); s$m <- as.numeric(s$WP24325 %in% 1:2); s$ok <- s$WP24325 %in% 1:4
    for (v in c(bg, "WP21078", "COUNTRY_ISO3")) s[[v]] <- factor(ifelse(is.na(s[[v]]), "none", as.character(s[[v]])))
    D <- svydesign(ids = ~cl, strata = ~st, weights = ~PROJWT, data = s, nest = TRUE); q <- qt(.975, degf(D)); A <- subset(D, ok)
    sh <- function(k) { r <- svymean(~y, subset(D, ok & m == k)); 100 * c(coef(r), q * SE(r)) }
    gp <- function(x) { if (length(P[[n]]) > 1) x <- c(x, "COUNTRY_ISO3"); f <- svyglm(reformulate(c("m", x), "y"), A); b <- coef(f)["m"]; e <- SE(f)["m"]; c(100 * b, 100 * q * e, 2 * pt(-abs(b / e), degf(D))) }
    r <- c(sh(1), sh(0), gp(NULL), gp(bg), gp(c(bg, "WP21078")))
    cat(sprintf("%-15s df %5d  confident %.2f±%.2f  not %.2f±%.2f  gap %.2f±%.2f p=%.4f  background %.2f±%.2f p=%.4f  hospitals %.2f±%.2f p=%.4f\n", n, degf(D), r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13]))
  } }
