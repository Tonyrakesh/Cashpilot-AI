# CashPilot AI — Evidence-Backed Conversational CFO Assistant

CashPilot AI is a conversational financial analyst built with Python, Pandas, Groq API, and Streamlit for B2B SME cash-flow and receivables analysis (November 2024 – October 2026, currency in INR).

All numerical calculations are executed deterministically in Python/Pandas over raw CSV files. The LLM is strictly used for intent routing, conversational follow-up resolution, and plain-English explanations grounded in verified JSON outputs.

## Key Features
- **Evidence-Backed Architecture:** Separates LLM intent routing from deterministic Pandas math so every figure is traceable to its source CSVs.
- **Single-Answer Refresh UI:** Replaces the previous answer when a new question is selected while maintaining lightweight background memory for follow-ups (e.g., *"What about the previous month?"*).
- **15-Question Demo Dropdown:** Quick-select menu covering monthly KPIs, cash bridges, receivables aging, regional comparisons, and Responsible AI refusal tests.
- **Developer Mode Toggle:** Minimal UI by default; toggle **"Show technical evidence (Developer Mode)"** in the sidebar to reveal CSV row counts, routed tool plans, and raw Pandas JSON.
- **Financial Charts & CFO Report Export:** Interactive charts for revenue vs. collections, closing cash, and aging buckets, plus one-click Markdown report download.
- **Built-In Guardrails:** Safely refuses unauthorized payment requests and unsupported default predictions.

## Tech Stack
- **Language & Data:** Python, Pandas, NumPy
- **LLM & API:** Groq API (`openai/gpt-oss-120b`), Structured JSON Outputs
- **Dashboard:** Streamlit, Matplotlib
- **Config & Testing:** python-dotenv, Jupyter Notebook, Git

## Architecture
1. **Intent Router (`src/llm_analyst.py` -> `plan_analysis`)**  
   Takes the user's question and recent conversation context, then maps it in JSON mode (`temperature = 0.0`) to one approved read-only tool—or returns `None` for ambiguous, predictive, or unauthorized requests.
2. **Deterministic Tool Engine (`src/finance_engine.py` -> `FinanceEngine`)**  
   Executes one of 5 pre-approved Pandas functions and returns verified INR values, reporting period, and source CSV names:
   - `monthly_kpi(month)` — Invoiced revenue, collections, operating-profit proxy, and closing cash.
   - `top_customers(metric, top_n, region)` — Ranks customers by overdue balance, unpaid AR, or total revenue.
   - `regional_breakdown()` — Compares regions by invoiced revenue and overdue AR percentage.
   - `receivables_aging(region)` — Breaks down outstanding receivables across aging buckets (as of `2026-10-31`).
   - `cash_bridge(start_month, end_month)` — Explains cash movement between two months relative to collections, bills, and expenses.
3. **Grounded Explainer (`src/llm_analyst.py` -> `answer_question`)**  
   Receives only the verified JSON tool output (`temperature = 0.1`) and explains the findings with INR figures, reporting periods, and CSV citations.

## Project Structure
```text
cashpilot-ai/
├── data/
│   ├── bill_payments.csv                     # Supplier payment events (246 rows)
│   ├── bills.csv                             # Supplier invoices (260 rows)
│   ├── cash_movements.csv                    # Payroll, rent, CapEx, loans, tax (151 rows)
│   ├── customers.csv                         # Customer master & risk band (24 rows)
│   ├── invoice_receipts.csv                  # Partial/full customer receipts (522 rows)
│   ├── invoices.csv                          # Customer invoices (427 rows)
│   ├── monthly_financial_summary.csv         # Validation reference CSV
│   ├── opening_balance.csv                   # Opening cash on 2024-10-31 (1 row)
│   ├── receivables_aging_asof_2026-10-31.csv # Validation reference CSV
│   └── vendors.csv                           # Supplier master & cost type (12 rows)
├── notebooks/
│   └── 01_cashpilot_walkthrough.ipynb        # EDA, data audit & reconciliation
├── src/
│   ├── finance_engine.py                     # CSV loader, KPI math & 5 approved tools
│   └── llm_analyst.py                        # Groq router, explainer & report generator
├── tests/
│   └── eval_questions.py                     # Router, memory & guardrail evaluation script
├── app.py                                    # Streamlit dashboard
├── .env                                      # GROQ_API_KEY (excluded from Git)
├── .gitignore                                # Excludes .env, .venv, __pycache__
├── requirements.txt                          # Python dependencies
└── README.md                                 # Project documentation
```

## Setup & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/Tonyrakesh/cashpilot-ai.git](https://github.com/Tonyrakesh/cashpilot-ai.git)
   cd cashpilot-ai
   ```
2. Create and activate a virtual environment (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the project root:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
5. Run the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```
6. Run the evaluation suite:
   ```bash
   python tests/eval_questions.py
   ```

## Evaluation
`tests/eval_questions.py` validates single-turn routing, multi-turn follow-up resolution, and Responsible AI guardrails:
- **Result:** `8/8 router checks passed`
- Includes safe refusals (`None`) for future default predictions (`Q7`) and unauthorized vendor payment requests (`Q8`).

## Responsible AI & Limitations
- Uses **synthetic B2B services data only**; figures are not audited financial statements.
- **Operating Profit Proxy** is a simplified estimate: `Invoiced Revenue - Supplier Bills (Direct + Overhead) - Operating Expenses Paid`.
- Cannot execute payments, approve credit, or predict future customer defaults.
- Never executes arbitrary LLM-generated Python code.
