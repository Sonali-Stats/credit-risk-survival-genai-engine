# Credit Risk Survival & GenAI Engine

An end-to-end **Credit Risk Analytics, Business Intelligence & Generative AI Platform** that predicts **when** a borrower is likely to default (Time-to-Event Survival Analysis) rather than just *if* they will default, validates statistical assumptions in **R**, visualizes portfolio risk in **Power BI**, explains borrower-level risk drivers using **SHAP**, and automates **IFRS 9 policy-grounded Credit Risk Memos** inside a full-stack **Django** web dashboard.

---

## Business Problem & Solution
* **Timing Blindness in Traditional Scoring:** Standard binary classifiers output a static default probability without indicating whether a loan fails in Month 3 or Month 48. This engine uses **Cox Proportional Hazards** survival modeling to forecast monthly survival curves S(t) across a 60-month horizon.
* **Black-Box Model Distrust:** Combines **SHAP feature attributions** with **Retrieval-Augmented Generation (RAG)** to translate survival curves into transparent, regulatory-aligned underwriting memos.
* **Slow Manual Reviews:** Automates IFRS 9 staging (Stage 1, 2, or 3) and natural-language analyst "what-if" reviews inside an interactive web interface.

---

## System Architecture

```text
[SQLite & SQL Views] ──▶ [R Statistical Validation] (Kaplan-Meier, Log-Rank, Schoenfeld)
        │
        ├──▶ [Power BI Executive Dashboard] (Portfolio Cohort & Vintage Risk Analytics)
        │
        └──▶ [Python CoxPH + SHAP Engine] ──▶ [GenAI + Policy RAG] ──▶ [Django Web App]
```

* **SQL Analytics (`sql/`):** Pre-aggregated SQL views (`vw_grade_risk_summary`, `vw_early_default_cohorts`, `vw_high_risk_watchlist`) for cohort default rates and high-risk watchlist filtering.
* **Statistical Validation in R (`r_stats/survival_validation.R`):** Kaplan-Meier survival curves, Log-Rank hypothesis testing, and Schoenfeld residual diagnostics (`survival`).
* **Production Survival & Explainability (`python_ai/predictor.py`):** Cox Proportional Hazards modeling (`lifelines`) evaluated via Concordance Index (C-index) with borrower-level SHAP risk attributions.
* **GenAI & Policy RAG (`python_ai/genai_analyst.py`):** Retrieves internal lending and IFRS 9 staging rules (`data/credit_policy.txt`) to generate audit-ready credit review memos via Google Gemini (with deterministic offline fallback).
* **Executive BI & Web Portal (`powerb/` & `credit_portal/`):** Interactive Power BI portfolio dashboard plus a Django web portal for single-borrower survival curves and on-demand GenAI memo generation.

---

## Visual Outputs

### 1. Power BI Executive Credit Portfolio Dashboard
![Power BI Dashboard](docs/powerbi_dashboard.png)

### 2. Django Survival Analysis & GenAI Credit Analyst Portal
![Django Dashboard](docs/Django_dashboard.png)

### R Kaplan-Meier Survival Validation
![Kaplan-Meier Survival Curve](docs/r_kaplan_meier_curve.png)



---

## Tech Stack
* **Languages:** Python, R, SQL, HTML/CSS/JavaScript
* **Statistical & ML Modeling:** `lifelines` (Cox Proportional Hazards), R `survival`, `shap`, `pandas`, `numpy`, `scikit-learn`
* **Business Intelligence:** Power BI Desktop (DAX measures & interactive portfolio slicing)
* **Generative AI:** Policy-Grounded RAG, Google Gemini API (`google-genai`)
* **Web Framework & Database:** Django, SQLite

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

# 4. Run R statistical validation
Rscript r_stats/survival_validation.R

# 5. (Optional) Set Gemini API Key for live LLM synthesis
set GEMINI_API_KEY=your_api_key_here

# 6. Launch the Django dashboard
cd credit_portal
python manage.py migrate
python manage.py runserver
```


Open `http://127.0.0` in your browser.
