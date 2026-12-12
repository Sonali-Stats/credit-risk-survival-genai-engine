import os
import sys
import sqlite3
import json
from django.shortcuts import render

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from python_ai.predictor import predict_borrower_risk
from python_ai.genai_analyst import generate_credit_memo

DB_PATH = os.path.join(BASE_DIR, "data", "credit_risk.db")
MODEL_PATH = os.path.join(BASE_DIR, "python_ai", "cox_model.joblib")

def index(request):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    grade_summary = [dict(row) for row in conn.execute("SELECT * FROM vw_grade_risk_summary").fetchall()]
    watchlist = [dict(row) for row in conn.execute("SELECT * FROM vw_high_risk_watchlist LIMIT 25").fetchall()]
    conn.close()

    selected_loan_id = request.GET.get("loan_id") or (watchlist[0]["loan_id"] if watchlist else "LN-100005")
    user_question = request.POST.get("user_question", "").strip() if request.method == "POST" else ""
    generate_memo = request.method == "POST"

    risk_data = predict_borrower_risk(selected_loan_id, db_path=DB_PATH, model_path=MODEL_PATH)
    memo_result = None

    if generate_memo:
        memo_result = generate_credit_memo(
            selected_loan_id,
            user_question=user_question or None,
            save_to_db=True,
            db_path=DB_PATH,
        )

    context = {
        "grade_summary": grade_summary,
        "watchlist": watchlist,
        "selected_loan_id": selected_loan_id,
        "risk_data": risk_data,
        "survival_json": json.dumps(risk_data["survival_probabilities"]),
        "memo_result": memo_result,
        "user_question": user_question,
    }
    return render(request, "dashboard/index.html", context)

