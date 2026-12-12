# Credit Risk Survival & GenAI Engine

An end-to-end **Credit Risk Analytics & Generative AI Platform** that predicts **when** a borrower is likely to default (Time-to-Event Survival Analysis) rather than just *if* they will default, explains borrower-level risk drivers using **SHAP**, and automates **IFRS 9 policy-grounded Credit Risk Memos** inside a full-stack **Django** web dashboard.

---

## Business Problem & Solution
* **Timing Blindness in Traditional Scoring:** Standard binary classifiers output a static default probability without indicating whether a loan fails in Month 3 or Month 48. This engine uses **Cox Proportional Hazards** survival modeling to forecast monthly survival curves S(t) across a 60-month horizon.
* **Black-Box Model Distrust:** Combines **SHAP feature attributions** with **Retrieval-Augmented Generation (RAG)** to translate survival curves into transparent, regulatory-aligned underwriting memos.
* **Slow Manual Reviews:** Automates IFRS 9 staging (Stage 1, 2, or 3) and natural-language analyst "what-if" reviews inside an interactive web interface.

---

## System Architecture

```text
[SQLite & SQL Views] ──▶ [Python Survival Engine] ──▶ [SHAP Explainer] ──▶ [GenAI + Policy RAG] ──▶ [Django Web App]
 (Cohort & Loan Data)     (CoxPH Survival Curves S(t))   (Top Risk Drivers)    (IFRS 9 Risk Memos)     (Interactive UI)
```

* **SQL Analytics (`sql/`):** Pre-aggregated SQL views (`vw_grade_risk_summary`, `vw_early_default_cohorts`, `vw_high_risk_watchlist`) for portfolio cohort default rates and watchlist filtering.
* **Survival & Explainability Engine (`python_ai/predictor.py`):** Cox Proportional Hazards modeling (`lifelines`) with Concordance Index (C-index) evaluation and borrower-level SHAP risk attribution.
* **GenAI & Policy RAG (`python_ai/genai_analyst.py`):** Retrieves internal lending and IFRS 9 staging rules (`data/credit_policy.txt`) and synthesizes structured credit review memos via Google Gemini (with deterministic offline fallback).
* **Full-Stack Web Portal (`credit_portal/`):** Django web dashboard featuring SQL portfolio cohort tables, high-risk borrower selection, interactive SVG survival curves, and on-demand GenAI memo generation.

---

## Tech Stack
* **Languages:** Python, SQL, HTML/CSS/JavaScript
* **Statistical & ML Modeling:** `lifelines` (Cox Proportional Hazards), `shap`, `pandas`, `numpy`, `scikit-learn`
* **Generative AI:** Policy-Grounded RAG, Google Gemini API (`google-genai`)
* **Web Framework & Database:** Django, SQLite
* **Development Environment:** VS Code, Git & GitHub

---

## Quickstart Setup

```bash
# 1. Clone the repository & create a virtual environment
git clone https://github.com
cd credit-risk-survival-genai-engine
python -m venv venv
venv\Scripts\activate  # On Mac/Linux: source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate SQLite database & train survival model
python data/prepare_db.py
python python_ai/predictor.py

# 4. (Optional) Set Gemini API Key for live LLM synthesis
set GEMINI_API_KEY=your_api_key_here

# 5. Launch the Django dashboard
cd credit_portal
python manage.py migrate
python manage.py runserver
```
Open `http://127.0.0` in your browser.
