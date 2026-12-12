import os
import sys
import json
import sqlite3

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from predictor import predict_borrower_risk  # type: ignore

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# Resolve project root dynamically so paths work from root AND from Django subfolder
ROOT_DIR = os.path.dirname(CURRENT_DIR)
DEFAULT_DB_PATH = os.path.join(ROOT_DIR, "data", "credit_risk.db")
DEFAULT_MODEL_PATH = os.path.join(CURRENT_DIR, "cox_model.joblib")
DEFAULT_POLICY_PATH = os.path.join(ROOT_DIR, "data", "credit_policy.txt")


def retrieve_relevant_policy(risk_data, policy_path=DEFAULT_POLICY_PATH):
    """Lightweight keyword-based RAG retriever over internal credit policy rules."""
    if not os.path.exists(policy_path):
        return "Stage 2 (Watchlist / SICR)", "Standard IFRS 9 credit monitoring rules apply."

    with open(policy_path, "r", encoding="utf-8") as f:
        policy_text = f.read()

    surv_12m = risk_data["survival_probabilities"]["month_12"]
    dti = risk_data["borrower_profile"]["dti"]
    revol_util = risk_data["borrower_profile"]["revol_util"]

    # Determine IFRS 9 Stage deterministically from policy thresholds
    if surv_12m < 0.75:
        stage = "Stage 3 (High Default Risk)"
    elif surv_12m < 0.90 or dti > 32:
        stage = "Stage 2 (Watchlist / SICR)"
    else:
        stage = "Stage 1 (Performing)"

    # Retrieve matching policy sections
    sections = policy_text.split("\n\n")
    retrieved = [sections[0]]  # Always include IFRS 9 staging rules
    if len(sections) > 1 and (dti > 28 or revol_util > 75 or surv_12m < 0.85):
        retrieved.append(sections[1])

    return stage, "\n\n".join(retrieved)


def generate_credit_memo(
    loan_id,
    user_question=None,
    save_to_db=True,
    db_path=DEFAULT_DB_PATH,
    model_path=DEFAULT_MODEL_PATH,
    policy_path=DEFAULT_POLICY_PATH,
):
    """Combines Survival JSON + SHAP Drivers + Policy RAG into an executive Credit Risk Memo."""
    risk_data = predict_borrower_risk(loan_id, db_path=db_path, model_path=model_path)
    ifrs9_stage, policy_context = retrieve_relevant_policy(risk_data, policy_path=policy_path)

    prompt = f"""
You are a Senior Credit Risk Analyst at a commercial bank. Write a concise, structured Credit Risk Review Memo based strictly on the quantitative survival model output and internal credit policy below. Do not invent numbers.

=== BORROWER & SURVIVAL MODEL OUTPUT ===
{json.dumps(risk_data, indent=2)}

=== DETERMINED IFRS 9 CLASSIFICATION ===
{ifrs9_stage}

=== RETRIEVED INTERNAL CREDIT POLICY (RAG CONTEXT) ===
{policy_context}

=== REQUIRED OUTPUT FORMAT ===
1. **Executive Risk Summary & IFRS 9 Stage** (2-3 sentences)
2. **Survival Trajectory Analysis** (Highlight 12-month vs. 24-month vs. 60-month survival probabilities and when risk peaks)
3. **Key Risk Drivers (SHAP Attribution)** (Explain the top factors increasing or reducing risk)
4. **Policy-Grounded Action Plan** (Specific underwriting or monitoring actions citing the policy rules above)
"""
    if user_question:
        prompt += f"\n5. **Analyst What-If / Follow-Up Answer:** Answer this specific question: {user_question}\n"

    api_key = os.environ.get("GEMINI_API_KEY")
    if HAS_GENAI and api_key:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        memo_text = response.text
    else:
        # Offline fallback so the app works even without an API key configured
        s12 = risk_data["survival_probabilities"]["month_12"] * 100
        s24 = risk_data["survival_probabilities"]["month_24"] * 100
        s60 = risk_data["survival_probabilities"]["month_60"] * 100
        top_feat = risk_data["top_shap_drivers"][0]
        memo_text = (
            f"### Credit Risk Memo: {loan_id} ({ifrs9_stage})\n"
            f"- **Survival Trajectory:** 12-month survival probability is **{s12:.1f}%**, declining to **{s24:.1f}%** at Month 24 and **{s60:.1f}%** at Month 60.\n"
            f"- **Primary SHAP Driver:** `{top_feat['feature']}` ({top_feat['direction']}, SHAP impact: `{top_feat['impact']}`).\n"
            f"- **Policy Recommendation:** Classified under **{ifrs9_stage}** per Section 1 of Credit Policy. Apply quarterly monitoring and review DTI/utilization thresholds.\n"
            f"\n*(Note: Set GEMINI_API_KEY environment variable for full LLM natural-language synthesis.)*"
        )

    if save_to_db:
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            INSERT INTO credit_memos (loan_id, survival_12m, survival_24m, ifrs9_stage, memo_text)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                loan_id,
                risk_data["survival_probabilities"]["month_12"],
                risk_data["survival_probabilities"]["month_24"],
                ifrs9_stage,
                memo_text,
            ),
        )
        conn.commit()
        conn.close()

    return {
        "loan_id": loan_id,
        "ifrs9_stage": ifrs9_stage,
        "risk_data": risk_data,
        "memo_text": memo_text,
    }


if __name__ == "__main__":
    result = generate_credit_memo("LN-100005")
    print(result["memo_text"])
