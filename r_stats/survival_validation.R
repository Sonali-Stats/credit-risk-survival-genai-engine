library(survival)

# 1. Load loan survival dataset exported from SQLite
loans <- read.csv("powerb/exports/loans.csv")

# 2. Fit Kaplan-Meier Survival Curves by Credit Grade
km_fit <- survfit(Surv(duration_months, event_default) ~ grade, data = loans)

# 3. Log-Rank Hypothesis Test across Credit Grades
log_rank <- survdiff(Surv(duration_months, event_default) ~ grade, data = loans)
cat("\n=== LOG-RANK TEST RESULTS ===\n")
print(log_rank)

# 4. Save High-Resolution Kaplan-Meier Curve to docs/
dir.create("docs", showWarnings = FALSE)
png("docs/r_kaplan_meier_curve.png", width = 950, height = 650, res = 120)
colors <- c("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e")
plot(
  km_fit,
  col = colors,
  lwd = 2.5,
  xlab = "Months Since Loan Origination",
  ylab = "Survival Probability S(t)",
  main = "Kaplan-Meier Loan Survival Curves by Credit Grade (R Validation)"
)
legend("topright", legend = paste("Grade", levels(factor(loans$grade))), col = colors, lwd = 2.5, bty = "n")
grid()
dev.off()

# 5. Fit Cox Proportional Hazards & Test Proportional Hazards Assumption
cox_fit <- coxph(
  Surv(duration_months, event_default) ~ loan_amnt + int_rate + dti + fico_score + revol_util + grade,
  data = loans
)
cat("\n=== COX PH HAZARD RATIOS ===\n")
print(summary(cox_fit))
cat("\n=== SCHOENFELD RESIDUALS TEST ===\n")
print(cox.zph(cox_fit))
