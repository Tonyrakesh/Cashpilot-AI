
CashPilot AI — Conversational Financial Intelligence & Cash Flow Analyst
=========================================================================

Project Overview
----------------

CashPilot AI is an AI-powered conversational financial analyst and cash-flow
investigation assistant built with Python/Pandas, Groq API (openai/gpt-oss-120b),
and Streamlit.

All numerical calculations are executed deterministically in Python/Pandas over
synthetic CSV records (November 2024 – October 2026, currency in INR). The LLM
is strictly used for intent routing, conversational follow-up resolution, and
grounded narrative explanations.

Tech Stack
----------

- Language: Python 3.14
- Data Processing: Pandas, NumPy
- LLM & API: Groq API (openai/gpt-oss-120b), Structured JSON Outputs
- Dashboard UI: Streamlit, Matplotlib
- Environment & Version Control: python-dotenv, Jupyter Notebook, Git, VS Code

Project Structure
-----------------

cashpilot-ai/
├── data/
│   ├── bill_payments.csv                    (246 rows - supplier payment events)
│   ├── bills.csv                            (260 rows - supplier invoices)
│   ├── cash_movements.csv                   (151 rows - payroll, rent, CapEx, loans, tax)
│   ├── customers.csv                        (24 rows  - customer master & risk band)
│   ├── invoice_receipts.csv                 (522 rows - partial/full customer receipts)
│   ├── invoices.csv                         (427 rows - customer invoices)
│   ├── monthly_financial_summary.csv        (reference CSV for validation only)
│   ├── opening_balance.csv                  (1 row    - opening cash on 2024-10-31)
│   ├── receivables_aging_asof_2026-10-31.csv (reference CSV for validation only)
│   └── vendors.csv                          (12 rows  - supplier master & cost type)
├── notebooks/
│   └── 01_cashpilot_walkthrough.ipynb       (EDA, data audit, reconciliation & prototyping)
├── src/
│   ├── finance_engine.py                    (CSV loader, KPI math & 5 approved tools)
│   └── llm_analyst.py                       (Groq intent router, explainer & report generator)
├── tests/
│   └── eval_questions.py                    (router, memory & guardrail evaluation script)
├── app.py                                   (Streamlit dashboard with chat & charts)
├── .env                                     (GROQ_API_KEY - ignored by Git)
├── .gitignore                               (excludes .env, .venv, __pycache__)
├── requirements.txt                         (Python package dependencies)
└── README.md                                (project documentation)

System Architecture (Two-Step Flow)
-----------------------------------

1. Intent Router (src/llm_analyst.py -> plan_analysis)

   - Takes user question + last 3 conversation turns.
   - Uses Groq JSON mode (temperature = 0.0) to map the question to one approved tool.
   - Flags ambiguous, predictive, or unauthorized requests without running any tool.
2. Deterministic Tool Execution (src/finance_engine.py -> FinanceEngine)

   - Executes only pre-approved, read-only Pandas functions:
     * monthly_kpi(month)
     * top_customers(metric, top_n, region)
     * regional_breakdown()
     * receivables_aging(region)
     * cash_bridge(start_month, end_month)
   - Returns a compact JSON object with verified INR figures, period, and source CSVs.
3. Grounded Explainer (src/llm_analyst.py -> answer_question)

   - Receives only the verified JSON tool output (temperature = 0.1).
   - Formats the answer with INR values, reporting period, and source files.
   - Separates verified observations from possible business explanations.

Setup & Run Commands
--------------------

1. Create and activate virtual environment (Windows PowerShell):
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
2. Install dependencies:
   pip install -r requirements.txt
3. Add API key in .env file at project root:
   GROQ_API_KEY=your_groq_api_key_here
4. Run the Streamlit app:
   streamlit run app.py
5. Run the evaluation suite:
   python tests/eval_questions.py

Responsible AI & Limitations
----------------------------

- Uses synthetic B2B services data only; not audited financial statements.
- Operating Profit Proxy is a simplified estimate:
  Invoiced Revenue - Supplier Bills (Direct + Overhead) - Operating Expenses Paid.
- Cannot execute payments, initiate transfers, approve credit, or predict defaults.
- Never executes arbitrary LLM-generated Python code.
