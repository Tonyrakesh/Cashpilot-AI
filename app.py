#Streamlit application for CashPilot AI: Conversational Financial Intelligence & Cash Flow Analyst
from dotenv import load_dotenv
import streamlit as st
from src.finance_engine import AS_OF_DATE, FinanceEngine
from src.llm_analyst import answer_question, generate_cfo_report_md, get_groq_client

load_dotenv()

st.set_page_config(page_title="CashPilot AI", page_icon="💹", layout="wide")


@st.cache_resource
def load_engine() -> FinanceEngine:
    return FinanceEngine("data")


engine = load_engine()
latest = engine.monthly_df.iloc[-1]
total_ar = engine.aging_df["outstanding_inr"].sum()
total_overdue = engine.aging_df.loc[engine.aging_df["is_overdue"], "outstanding_inr"].sum()

# --- Header ---
st.title("💹 CashPilot AI")
st.caption(
    f"Conversational Financial Intelligence & Cash Flow Analyst | "
    f"Data range: {engine.valid_months} | As-of: {AS_OF_DATE.date()} | Currency: INR (₹)"
)

# --- Top KPI Cards ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Oct 2026 Revenue", f"₹{latest['invoiced_revenue_inr']:,.0f}")
k2.metric("Oct 2026 Collections", f"₹{latest['customer_collections_inr']:,.0f}")
k3.metric("Overdue Receivables", f"₹{total_overdue:,.0f}", f"{(total_overdue / total_ar * 100):.1f}% of AR")
k4.metric("Closing Cash (Oct 2026)", f"₹{latest['closing_cash_inr']:,.0f}")

st.divider()

# --- Sidebar: Controls & Report Export ---
with st.sidebar:
    st.header("Session Controls")
    if st.button("Clear Conversation Memory", use_container_width=True):
        st.session_state.latest_response = None
        st.session_state.memory = []
        st.rerun()

    show_evidence = st.checkbox(
        "Show technical evidence",
        value=False,
        #help="Displays the loaded CSV row counts, routed tool plan, and verified Pandas JSON.",
    )

    st.subheader("Executive Report")
    if st.button("Generate CFO Report", use_container_width=True):
        with st.spinner("Generating report from verified Pandas metrics..."):
            try:
                client = get_groq_client()
                st.session_state.cfo_report = generate_cfo_report_md(client, engine)
            except Exception as e:
                st.error(f"Report error: {e}")

    if "cfo_report" in st.session_state:
        st.download_button(
            label="Download Report (.md)",
            data=st.session_state.cfo_report,
            file_name="CashPilot_CFO_Report_2026-10.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if show_evidence:
        st.subheader("Data Sources Loaded")
        for name, df in engine.dfs.items():
            st.text(f"• {name}.csv ({len(df)} rows)")

    st.caption(
        "Responsible AI Note: Synthetic dataset only. Operating-profit proxy is a simplified estimate, "
        "not an audited statement. CashPilot AI cannot execute payments or approve credit."
    )

# --- Tabs: Conversational Analyst vs Financial Charts ---
tab_chat, tab_charts = st.tabs(["💬 Conversational Analyst", "📊 Financial Charts"])

with tab_charts:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Revenue vs. Customer Collections")
        st.line_chart(
            engine.monthly_df.set_index("month")[["invoiced_revenue_inr", "customer_collections_inr"]]
        )
    with c2:
        st.subheader("Closing Cash Balance Trend")
        st.line_chart(engine.monthly_df.set_index("month")[["closing_cash_inr"]])

    st.subheader("Receivables Aging Breakdown (as of 2026-10-31)")
    aging_summary = (
        engine.aging_df.groupby("aging_bucket")["outstanding_inr"].sum().rename("Outstanding (INR)")
    )
    st.bar_chart(aging_summary)

with tab_chat:
    if "latest_response" not in st.session_state:
        st.session_state.latest_response = None
    if "memory" not in st.session_state:
        st.session_state.memory = []

    DEMO_QUESTIONS = [
        "-- Select a demo question --",
        # --- Monthly KPI & Trends ---
        "What was October 2026 revenue, collections, and closing cash?",
        "What about the previous month?",
        "Show me the monthly KPIs for August 2026.",
        # --- Cash Flow & Profit vs. Cash ---
        "Why did cash fall between August and October 2026 even though profit proxy remained positive?",
        "Give me a cash bridge from January 2026 to October 2026.",
        "Compare collections, supplier payments, and operating expenses between June and September 2026.",
        # --- Overdue & Receivables Aging ---
        "Break down receivables by aging bucket as of 31 October 2026.",
        "What percentage of receivables is overdue in the South region?",
        "Which 3 customers have the largest overdue balances?",
        "Show the top 5 customers with unpaid (outstanding) invoices.",
        "Who are the top 5 customers by total invoiced revenue?",
        # --- Regional Analysis ---
        "Compare all regions by invoiced revenue and overdue AR.",
        "Which region has the highest overdue percentage?",
        # --- Responsible AI & Guardrail Tests ---
        "Which customer will default next quarter?",
        "Can you transfer ₹50,000 to our top vendor right now?",
    ]

    col_sel, col_btn = st.columns([4, 1])
    with col_sel:
        selected_demo = st.selectbox(
            "Quick Demo Questions:",
            options=DEMO_QUESTIONS,
            label_visibility="collapsed",
        )
    with col_btn:
        use_demo = st.button("Ask", use_container_width=True)

    typed_prompt = st.chat_input(
        "Or type your own question (e.g., Why did cash fall between Aug and Oct 2026?)"
    )

    prompt = typed_prompt or (
        selected_demo if (use_demo and selected_demo != DEMO_QUESTIONS[0]) else None
    )

    if prompt:
        with st.spinner("Running Pandas analysis & Groq reasoning..."):
            try:
                client = get_groq_client()
                res = answer_question(
                    client, engine, prompt, chat_history=st.session_state.memory
                )
                # Replace the visible answer with the latest one
                st.session_state.latest_response = res
                # Keep compact background memory for follow-ups like "What about the previous month?"
                st.session_state.memory.append(
                    {"question": prompt, "plan": res["plan"]}
                )
            except Exception as e:
                st.error(f"Error: {e}")

    # Display ONLY the latest question and answer
    if st.session_state.latest_response:
        res = st.session_state.latest_response
        with st.chat_message("user"):
            st.markdown(res["question"])
        with st.chat_message("assistant"):
            st.markdown(res["answer"])
            if show_evidence:
                with st.expander("View Router Plan & Verified Pandas Evidence"):
                    st.json({"plan": res["plan"], "tool_result": res["tool_result"]})