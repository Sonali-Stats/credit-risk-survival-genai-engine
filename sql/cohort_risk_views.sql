DROP VIEW IF EXISTS vw_grade_risk_summary;
CREATE VIEW vw_grade_risk_summary AS
SELECT 
    grade,
    COUNT(*) AS total_loans,
    ROUND(AVG(loan_amnt), 2) AS avg_loan_amount,
    ROUND(AVG(int_rate), 2) AS avg_interest_rate,
    ROUND(AVG(fico_score), 0) AS avg_fico,
    SUM(event_default) AS total_defaults,
    ROUND(100.0 * SUM(event_default) / COUNT(*), 2) AS default_rate_pct,
    ROUND(AVG(CASE WHEN event_default = 1 THEN duration_months END), 1) AS avg_months_to_default
FROM loans
GROUP BY grade
ORDER BY grade;

DROP VIEW IF EXISTS vw_early_default_cohorts;
CREATE VIEW vw_early_default_cohorts AS
SELECT 
    home_ownership,
    term_months,
    COUNT(*) AS loan_count,
    SUM(CASE WHEN event_default = 1 AND duration_months <= 12 THEN 1 ELSE 0 END) AS early_defaults_12m,
    ROUND(100.0 * SUM(CASE WHEN event_default = 1 AND duration_months <= 12 THEN 1 ELSE 0 END) / COUNT(*), 2) AS early_default_rate_pct
FROM loans
GROUP BY home_ownership, term_months;

DROP VIEW IF EXISTS vw_high_risk_watchlist;
CREATE VIEW vw_high_risk_watchlist AS
SELECT 
    loan_id, grade, loan_amnt, int_rate, dti, fico_score, revol_util, duration_months, event_default
FROM loans
WHERE dti > 25 AND fico_score < 680
ORDER BY int_rate DESC
LIMIT 100;