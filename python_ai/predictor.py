import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
import shap
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

FEATURES = ["loan_amnt", "int_rate", "dti", "fico_score", "revol_util", "emp_length_yrs"]

def train_and_save_model(db_path="data/credit_risk.db", model_path="python_ai/cox_model.joblib"):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM loans", conn)
    conn.close()

    # One-hot encode grade and home_ownership, and cast all features to float for SHAP compatibility
    df_encoded = pd.get_dummies(
        df[FEATURES + ["grade", "home_ownership", "duration_months", "event_default"]],
        drop_first=True
    ).astype(float)
    
    # Train/Test split (80/20)
    train_df = df_encoded.sample(frac=0.8, random_state=42)
    test_df = df_encoded.drop(train_df.index)

    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(train_df, duration_col="duration_months", event_col="event_default")

    # Evaluate Concordance Index on test set
    c_idx = concordance_index(
        test_df["duration_months"],
        -cph.predict_partial_hazard(test_df),
        test_df["event_default"]
    )
    print(f"Model trained! Test Concordance Index (C-index): {c_idx:.4f}")

    # Save model, feature columns, and numeric background sample for SHAP
    feature_cols = [c for c in train_df.columns if c not in ["duration_months", "event_default"]]
    background = train_df[feature_cols].sample(100, random_state=42).astype(float)
    
    joblib.dump(
        {"model": cph, "feature_cols": feature_cols, "background": background, "c_index": c_idx},
        model_path
    )
    return c_idx

def predict_borrower_risk(loan_id, db_path="data/credit_risk.db", model_path="python_ai/cox_model.joblib"):
    bundle = joblib.load(model_path)
    cph = bundle["model"]
    feature_cols = bundle["feature_cols"]
    background = bundle["background"].astype(float)

    # Fetch borrower from SQL
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM loans", conn)
    conn.close()

    df_encoded = pd.get_dummies(df[FEATURES + ["grade", "home_ownership"]], drop_first=True)
    df_encoded = df_encoded.reindex(columns=feature_cols, fill_value=0).astype(float)
    
    borrower_idx = df[df["loan_id"] == loan_id].index[0]
    borrower_row = df_encoded.iloc[[borrower_idx]]
    raw_borrower = df.iloc[borrower_idx].to_dict()

    # 1. Predict Survival Curve across 60 months
    surv_func = cph.predict_survival_function(borrower_row, times=[6, 12, 24, 36, 48, 60])
    survival_probs = {f"month_{int(t)}": round(float(surv_func.loc[t].values[0]), 4) for t in surv_func.index}

    # 2. Compute SHAP values on log-partial-hazard using numpy arrays
    explainer = shap.Explainer(
        lambda x: np.log(cph.predict_partial_hazard(pd.DataFrame(x, columns=feature_cols))),
        background.to_numpy()
    )
    shap_vals = explainer(borrower_row.to_numpy()).values[0]
    
    drivers = sorted(zip(feature_cols, shap_vals), key=lambda x: abs(x[1]), reverse=True)[:4]
    top_drivers = [
        {"feature": feat, "impact": round(float(val), 4), "direction": "Increases Risk" if val > 0 else "Reduces Risk"}
        for feat, val in drivers
    ]

    return {
        "loan_id": loan_id,
        "borrower_profile": raw_borrower,
        "survival_probabilities": survival_probs,
        "top_shap_drivers": top_drivers,
    }

if __name__ == "__main__":
    train_and_save_model()
    sample_output = predict_borrower_risk("LN-100005")
    print("\nSample Borrower Risk JSON:")
    print(sample_output)
