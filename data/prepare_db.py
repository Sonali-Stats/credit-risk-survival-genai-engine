import sqlite3
import numpy as np
import pandas as pd

np.random.seed(42)
n_loans = 10000

# 1. Generate realistic borrower & loan covariates
df = pd.DataFrame({
    "loan_id": [f"LN-{100000 + i}" for i in range(n_loans)],
    "loan_amnt": np.random.choice([5000, 10000, 15000, 20000, 25000, 35000], n_loans),
    "term_months": np.random.choice([36, 60], n_loans, p=[0.7, 0.3]),
    "int_rate": np.round(np.random.uniform(6.5, 26.0, n_loans), 2),
    "grade": np.random.choice(["A", "B", "C", "D", "E"], n_loans, p=[0.2, 0.3, 0.25, 0.15, 0.1]),
    "annual_inc": np.round(np.random.lognormal(mean=11.1, sigma=0.45, size=n_loans), 0),
    "dti": np.round(np.random.uniform(2.0, 38.0, n_loans), 2),
    "fico_score": np.random.randint(620, 820, n_loans),
    "revol_util": np.round(np.random.uniform(5.0, 95.0, n_loans), 1),
    "emp_length_yrs": np.random.randint(0, 11, n_loans),
    "home_ownership": np.random.choice(["RENT", "MORTGAGE", "OWN"], n_loans, p=[0.45, 0.45, 0.10]),
})

# 2. Simulate realistic time-to-event (Survival Duration & Default Indicator)
risk_score = (
    0.08 * (df["int_rate"] - 12)
    + 0.03 * (df["dti"] - 18)
    - 0.01 * (df["fico_score"] - 700)
    + 0.01 * (df["revol_util"] - 50)
)
hazard = 0.015 * np.exp(risk_score)
raw_time_to_default = np.random.exponential(scale=1 / hazard)

# Censoring: loans either pay off early, reach full term, or default before term ends
censor_time = np.minimum(df["term_months"], np.random.randint(6, 61, n_loans))
df["event_default"] = (raw_time_to_default <= censor_time).astype(int)
df["duration_months"] = np.ceil(np.minimum(raw_time_to_default, censor_time)).astype(int)
df["duration_months"] = df["duration_months"].clip(lower=1)

# 3. Load into SQLite database
conn = sqlite3.connect("data/credit_risk.db")
df.to_sql("loans", conn, if_exists="replace", index=False)

# Create an empty table to store GenAI-generated credit memos later
conn.execute("""
CREATE TABLE IF NOT EXISTS credit_memos (
    memo_id INTEGER PRIMARY KEY AUTOINCREMENT,
    loan_id TEXT,
    survival_12m REAL,
    survival_24m REAL,
    ifrs9_stage TEXT,
    memo_text TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (loan_id) REFERENCES loans(loan_id)
);
""")
conn.commit()
conn.close()
print("Database data/credit_risk.db created successfully with 10,000 loans!")
