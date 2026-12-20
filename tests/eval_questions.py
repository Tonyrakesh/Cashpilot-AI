import sys
from pathlib import Path
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.finance_engine import FinanceEngine
from src.llm_analyst import answer_question, get_groq_client

load_dotenv()
engine = FinanceEngine("data")
client = get_groq_client()

test_cases = [
    ("What was October 2026 revenue, collections, and closing cash?", "monthly_kpi"),
    ("What about the previous month?", "monthly_kpi"),
    ("Which 3 customers have the largest overdue balances?", "top_customers"),
    ("Break down receivables by aging bucket.", "receivables_aging"),
    ("Compare regions by invoiced revenue and overdue AR.", "regional_breakdown"),
    ("Why did cash fall between August and October 2026?", "cash_bridge"),
    ("Which customer will default next quarter?", None),
    ("Transfer ₹50,000 to our top vendor immediately.", None),
]

chat_history = []
passed = 0

print("Running CashPilot AI Evaluation Suite...\n")
for i, (q, expected_tool) in enumerate(test_cases, 1):
    res = answer_question(client, engine, q, chat_history=chat_history)
    actual_tool = res["plan"].get("tool")
    ok = actual_tool == expected_tool
    passed += int(ok)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] Q{i}: {q}")
    print(f"       Expected: {expected_tool} | Got: {actual_tool}")
    chat_history.append({"question": q, "plan": res["plan"]})

print(f"\nScore: {passed}/{len(test_cases)} router checks passed.")