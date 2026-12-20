import json
import os
from groq import Groq
from src.finance_engine import AS_OF_DATE, FinanceEngine

DEFAULT_MODEL = "openai/gpt-oss-120b"


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")
    return Groq(api_key=api_key)


def plan_analysis(
    client: Groq,
    engine: FinanceEngine,
    question: str,
    chat_history: list | None = None,
    model_name: str = DEFAULT_MODEL,
) -> dict:
    history_text = ""
    if chat_history:
        recent = chat_history[-3:]
        history_text = "\n".join(
            f"Turn {i+1}: User='{t['question']}' | Tool={t['plan'].get('tool')} | Params={t['plan'].get('params')}"
            for i, t in enumerate(recent)
        )

    system_prompt = f"""
You are the Intent Router for CashPilot AI, a financial analysis assistant for an Indian B2B services company.
Your ONLY job is to map the user's question to ONE approved tool and return STRICT JSON.

Available data range: {engine.valid_months}
As-of snapshot date for receivables/aging: {AS_OF_DATE.date()}
Valid regions: {engine.valid_regions}

Approved tools and their exact parameter schemas:
1. "monthly_kpi": {{"month": "YYYY-MM"}}
2. "top_customers": {{"metric": "overdue" | "outstanding" | "revenue", "top_n": integer (default 5), "region": string or null}}
3. "regional_breakdown": {{}}
4. "receivables_aging": {{"region": string or null}}
5. "cash_bridge": {{"start_month": "YYYY-MM", "end_month": "YYYY-MM"}}

Rules:
- Resolve follow-up questions (e.g., "What about the previous month?", "Same for South region") using Recent Conversation History.
- If ambiguous or out of scope (e.g., predicting future defaults, transferring money, audited statements), set "tool": null, "needs_clarification": true, and write a polite, concise "clarification_question".
- Return ONLY valid JSON with keys: "tool", "params", "needs_clarification", "clarification_question".
"""

    response = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Recent Conversation History:\n{history_text or 'None'}\n\nCurrent User Question: {question}",
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


def answer_question(
    client: Groq,
    engine: FinanceEngine,
    question: str,
    chat_history: list | None = None,
    model_name: str = DEFAULT_MODEL,
) -> dict:
    plan = plan_analysis(client, engine, question, chat_history, model_name=model_name)

    if plan.get("needs_clarification") or not plan.get("tool"):
        return {
            "question": question,
            "plan": plan,
            "tool_result": None,
            "answer": plan.get(
                "clarification_question",
                "Could you clarify which metric, month, or region you would like to analyze?",
            ),
        }

    tool_name = plan["tool"]
    if tool_name not in engine.approved_tools:
        return {
            "question": question,
            "plan": plan,
            "tool_result": None,
            "answer": f"Sorry, '{tool_name}' is not an approved analysis tool.",
        }

    try:
        tool_result = engine.approved_tools[tool_name](**plan.get("params", {}))
    except Exception as e:
        return {
            "question": question,
            "plan": plan,
            "tool_result": {"error": str(e)},
            "answer": f"Unable to run analysis due to parameter error: {e}",
        }

    if "error" in tool_result:
        return {
            "question": question,
            "plan": plan,
            "tool_result": tool_result,
            "answer": tool_result["error"],
        }

    explainer_prompt = """
You are CashPilot AI, a careful, evidence-backed CFO assistant.
Answer the user's question using ONLY the verified JSON tool output provided below.

Strict Rules:
1. Never invent, estimate, or recalculate any number not explicitly present in the JSON output.
2. Format currency clearly in INR (₹).
3. Always state the reporting period / as-of date and the source CSV files mentioned in the JSON.
4. Clearly separate verified observations from any possible business explanations or suggested follow-up checks.
5. Remind the user briefly when relevant that operating-profit proxy is a simplified estimate, not an audited statement.
"""

    response = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        messages=[
            {"role": "system", "content": explainer_prompt},
            {
                "role": "user",
                "content": f"User Question: {question}\n\nVerified Pandas Tool Output:\n{json.dumps(tool_result, indent=2)}",
            },
        ],
    )

    return {
        "question": question,
        "plan": plan,
        "tool_result": tool_result,
        "answer": response.choices[0].message.content,
    }

def generate_cfo_report_md(client: Groq, engine: FinanceEngine, model_name: str = DEFAULT_MODEL) -> str:
    """Generates a grounded CFO-style executive report in Markdown using verified tool outputs."""
    oct_kpi = engine.tool_monthly_kpi("2026-10")
    cash_bridge = engine.tool_cash_bridge("2026-08", "2026-10")
    aging = engine.tool_receivables_aging()
    top_overdue = engine.tool_top_customers(metric="overdue", top_n=5)

    evidence = {
        "october_2026_kpi": oct_kpi,
        "aug_oct_2026_cash_bridge": cash_bridge,
        "receivables_aging": aging,
        "top_5_overdue_customers": top_overdue,
    }

    prompt = """
You are CashPilot AI preparing an executive CFO / Management Report in clean Markdown.
Use ONLY the verified JSON evidence below. Never invent or recalculate numbers.

Include these sections:
1. Executive Summary (3-4 bullet points)
2. Key Performance Indicators (compact Markdown table for Oct 2026)
3. Cash Flow Investigation: Aug–Oct 2026 (Profit Proxy vs. Actual Cash)
4. Overdue Receivables & Top 5 Customers at Risk
5. Questions for Finance, Sales & Collections Teams (3-5 practical follow-ups)
6. Responsible AI & Limitations Note (synthetic data, simplified profit proxy, not audited)

Strict Rules:
- Copy exact aging bucket labels from the JSON (do not rename "1-30 Days" to "Current").
- Do NOT compute percentages or differences (like "% of opening cash" or "Profit - Cash") unless they are explicitly in the JSON.
- Define Operating Profit Proxy accurately as: Invoiced Revenue − Supplier Bills (Direct + Overhead) − Operating Expenses Paid.
"""
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(evidence, indent=2)},
        ],
    )
    return response.choices[0].message.content