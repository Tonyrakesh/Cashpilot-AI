from pathlib import Path
import numpy as np
import pandas as pd

AS_OF_DATE = pd.Timestamp("2026-10-31")


def load_csv_data(data_dir: Path | str = "data") -> dict[str, pd.DataFrame]:
    data_path = Path(data_dir)
    raw_files = {
        "customers": "customers.csv",
        "invoices": "invoices.csv",
        "invoice_receipts": "invoice_receipts.csv",
        "vendors": "vendors.csv",
        "bills": "bills.csv",
        "bill_payments": "bill_payments.csv",
        "cash_movements": "cash_movements.csv",
        "opening_balance": "opening_balance.csv",
    }

    dfs = {name: pd.read_csv(data_path / filename) for name, filename in raw_files.items()}

    date_columns = {
        "invoices": ["invoice_date", "due_date"],
        "invoice_receipts": ["receipt_date"],
        "bills": ["bill_date", "due_date"],
        "bill_payments": ["payment_date"],
        "cash_movements": ["movement_date"],
        "opening_balance": ["as_of_date"],
    }
    for name, cols in date_columns.items():
        for col in cols:
            dfs[name][col] = pd.to_datetime(dfs[name][col])

    return dfs


def build_receivables_aging(
    invoices_df: pd.DataFrame,
    receipts_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    as_of_date: pd.Timestamp = AS_OF_DATE,
) -> pd.DataFrame:
    valid_receipts = receipts_df[receipts_df["receipt_date"] <= as_of_date]
    received_by_inv = (
        valid_receipts.groupby("invoice_id", as_index=False)["amount_inr"]
        .sum()
        .rename(columns={"amount_inr": "collected_inr"})
    )

    aging = invoices_df[invoices_df["invoice_date"] <= as_of_date].copy()
    aging = aging.merge(received_by_inv, on="invoice_id", how="left")
    aging["collected_inr"] = aging["collected_inr"].fillna(0.0)
    aging = aging.merge(
        customers_df[["customer_id", "customer_name", "region", "payment_terms_days", "risk_band"]],
        on="customer_id",
        how="left",
    )

    aging["outstanding_inr"] = (aging["amount_inr"] - aging["collected_inr"]).round(2)
    aging["days_past_due"] = np.where(
        aging["outstanding_inr"] > 0,
        (as_of_date - aging["due_date"]).dt.days.clip(lower=0),
        0,
    )
    aging["is_overdue"] = (aging["outstanding_inr"] > 0) & (aging["days_past_due"] > 0)

    def assign_bucket(row):
        if row["outstanding_inr"] <= 0:
            return "Paid"
        d = row["days_past_due"]
        if d == 0:
            return "Current"
        elif d <= 30:
            return "1-30 Days"
        elif d <= 60:
            return "31-60 Days"
        elif d <= 90:
            return "61-90 Days"
        return "90+ Days"

    aging["aging_bucket"] = aging.apply(assign_bucket, axis=1)
    return aging


def compute_monthly_metrics(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    def add_month(df, date_col):
        out = df.copy()
        out["month"] = out[date_col].dt.to_period("M").astype(str)
        return out

    inv = add_month(dfs["invoices"], "invoice_date")
    rev_m = inv.groupby("month")["amount_inr"].sum().rename("invoiced_revenue_inr")

    rec = add_month(dfs["invoice_receipts"], "receipt_date")
    col_m = rec.groupby("month")["amount_inr"].sum().rename("customer_collections_inr")

    bills = add_month(dfs["bills"], "bill_date")
    bills_direct = (
        bills[bills["cost_type"].str.lower() == "direct"]
        .groupby("month")["amount_inr"]
        .sum()
        .rename("supplier_bills_direct_inr")
    )
    bills_overhead = (
        bills[bills["cost_type"].str.lower() == "overhead"]
        .groupby("month")["amount_inr"]
        .sum()
        .rename("supplier_bills_overhead_inr")
    )

    pay = add_month(dfs["bill_payments"], "payment_date")
    pay_m = pay.groupby("month")["amount_inr"].sum().rename("supplier_payments_inr")

    cm = add_month(dfs["cash_movements"], "movement_date")
    cm["signed_amount"] = np.where(cm["direction"] == "IN", cm["amount_inr"], -cm["amount_inr"])
    opex_m = (
        cm[cm["profit_treatment"] == "operating_expense"]
        .groupby("month")["amount_inr"]
        .sum()
        .rename("operating_expenses_paid_inr")
    )
    other_cash_net_m = (
        cm[cm["profit_treatment"] != "operating_expense"]
        .groupby("month")["signed_amount"]
        .sum()
        .rename("other_cash_net_inr")
    )

    all_months = sorted(set(rev_m.index) | set(col_m.index) | set(pay_m.index) | set(cm["month"]))
    monthly = pd.DataFrame({"month": all_months}).set_index("month")
    monthly = monthly.join(
        [rev_m, col_m, bills_direct, bills_overhead, pay_m, opex_m, other_cash_net_m]
    ).fillna(0.0)

    monthly["operating_profit_proxy_inr"] = (
        monthly["invoiced_revenue_inr"]
        - monthly["supplier_bills_direct_inr"]
        - monthly["supplier_bills_overhead_inr"]
        - monthly["operating_expenses_paid_inr"]
    ).round(2)

    monthly["net_cash_change_inr"] = (
        monthly["customer_collections_inr"]
        - monthly["supplier_payments_inr"]
        - monthly["operating_expenses_paid_inr"]
        + monthly["other_cash_net_inr"]
    ).round(2)

    opening_cash = float(dfs["opening_balance"]["opening_cash_inr"].iloc[0])
    monthly["closing_cash_inr"] = (opening_cash + monthly["net_cash_change_inr"].cumsum()).round(2)
    return monthly.reset_index()


class FinanceEngine:
    def __init__(self, data_dir: Path | str = "data"):
        self.dfs = load_csv_data(data_dir)
        self.aging_df = build_receivables_aging(
            self.dfs["invoices"], self.dfs["invoice_receipts"], self.dfs["customers"]
        )
        self.monthly_df = compute_monthly_metrics(self.dfs)
        self.valid_months = f"{self.monthly_df['month'].min()} to {self.monthly_df['month'].max()}"
        self.valid_regions = sorted(self.aging_df["region"].unique().tolist())

        self.approved_tools = {
            "monthly_kpi": self.tool_monthly_kpi,
            "top_customers": self.tool_top_customers,
            "regional_breakdown": self.tool_regional_breakdown,
            "receivables_aging": self.tool_receivables_aging,
            "cash_bridge": self.tool_cash_bridge,
        }

    def tool_monthly_kpi(self, month: str):
        row = self.monthly_df[self.monthly_df["month"] == month]
        if row.empty:
            return {"error": f"No data found for month '{month}'. Valid range: {self.valid_months}."}
        return {
            "tool": "monthly_kpi",
            "period": month,
            "currency": "INR",
            "source_files": ["invoices.csv", "invoice_receipts.csv", "bills.csv", "bill_payments.csv", "cash_movements.csv", "opening_balance.csv"],
            "data": row.iloc[0].to_dict(),
        }

    def tool_top_customers(self, metric: str = "overdue", top_n: int = 5, region: str = None):
        df = self.aging_df.copy()
        if region:
            df = df[df["region"].str.lower() == region.lower()]
            if df.empty:
                return {"error": f"No customers found in region '{region}'. Valid regions: {self.valid_regions}"}

        metric = metric.lower()
        if metric == "overdue":
            grouped = (
                df[df["is_overdue"]]
                .groupby(["customer_id", "customer_name", "region", "risk_band"], as_index=False)["outstanding_inr"]
                .sum()
                .sort_values("outstanding_inr", ascending=False)
                .head(top_n)
            )
        elif metric == "outstanding":
            grouped = (
                df[df["outstanding_inr"] > 0]
                .groupby(["customer_id", "customer_name", "region", "risk_band"], as_index=False)["outstanding_inr"]
                .sum()
                .sort_values("outstanding_inr", ascending=False)
                .head(top_n)
            )
        elif metric == "revenue":
            grouped = (
                df.groupby(["customer_id", "customer_name", "region", "risk_band"], as_index=False)["amount_inr"]
                .sum()
                .sort_values("amount_inr", ascending=False)
                .head(top_n)
            )
        else:
            return {"error": f"Unsupported metric '{metric}'. Use 'overdue', 'outstanding', or 'revenue'."}

        return {
            "tool": "top_customers",
            "metric": metric,
            "region_filter": region or "All Regions",
            "as_of_date": str(AS_OF_DATE.date()),
            "currency": "INR",
            "source_files": ["customers.csv", "invoices.csv", "invoice_receipts.csv"],
            "data": grouped.to_dict(orient="records"),
        }

    def tool_regional_breakdown(self):
        summary = (
            self.aging_df.groupby("region", as_index=False)
            .agg(
                invoiced_revenue_inr=("amount_inr", "sum"),
                outstanding_ar_inr=("outstanding_inr", "sum"),
                overdue_ar_inr=("outstanding_inr", lambda s: s[self.aging_df.loc[s.index, "is_overdue"]].sum()),
            )
            .sort_values("invoiced_revenue_inr", ascending=False)
        )
        summary["overdue_pct_of_ar"] = np.where(
            summary["outstanding_ar_inr"] > 0,
            (summary["overdue_ar_inr"] / summary["outstanding_ar_inr"] * 100).round(2),
            0.0,
        )
        return {
            "tool": "regional_breakdown",
            "as_of_date": str(AS_OF_DATE.date()),
            "currency": "INR",
            "source_files": ["customers.csv", "invoices.csv", "invoice_receipts.csv"],
            "data": summary.round(2).to_dict(orient="records"),
        }

    def tool_receivables_aging(self, region: str = None):
        df = self.aging_df.copy()
        if region:
            df = df[df["region"].str.lower() == region.lower()]
            if df.empty:
                return {"error": f"No records found for region '{region}'."}

        buckets = (
            df.groupby("aging_bucket", as_index=False)
            .agg(invoice_count=("invoice_id", "count"), outstanding_inr=("outstanding_inr", "sum"))
        )
        total_ar = df["outstanding_inr"].sum()
        total_overdue = df.loc[df["is_overdue"], "outstanding_inr"].sum()
        return {
            "tool": "receivables_aging",
            "region_filter": region or "All Regions",
            "as_of_date": str(AS_OF_DATE.date()),
            "currency": "INR",
            "source_files": ["invoices.csv", "invoice_receipts.csv", "customers.csv"],
            "summary": {
                "total_outstanding_inr": round(float(total_ar), 2),
                "total_overdue_inr": round(float(total_overdue), 2),
                "overdue_pct": round(float(total_overdue / total_ar * 100), 2) if total_ar > 0 else 0.0,
            },
            "buckets": buckets.round(2).to_dict(orient="records"),
        }

    def tool_cash_bridge(self, start_month: str = "2026-08", end_month: str = "2026-10"):
        sub = self.monthly_df[(self.monthly_df["month"] >= start_month) & (self.monthly_df["month"] <= end_month)]
        if sub.empty:
            return {"error": f"No data for range {start_month} to {end_month}."}

        cm = self.dfs["cash_movements"].copy()
        cm["month"] = cm["movement_date"].dt.to_period("M").astype(str)
        cm_sub = cm[(cm["month"] >= start_month) & (cm["month"] <= end_month) & (cm["profit_treatment"] != "operating_expense")].copy()
        cm_sub["signed_amount"] = np.where(cm_sub["direction"] == "IN", cm_sub["amount_inr"], -cm_sub["amount_inr"])
        non_op_breakdown = cm_sub.groupby(["profit_treatment", "category"])["signed_amount"].sum().round(2).to_dict()
        non_op_clean = {f"{k[0]} | {k[1]}": float(v) for k, v in non_op_breakdown.items()}

        return {
            "tool": "cash_bridge",
            "period": f"{start_month} to {end_month}",
            "currency": "INR",
            "source_files": ["invoice_receipts.csv", "bill_payments.csv", "cash_movements.csv", "invoices.csv", "bills.csv"],
            "summary": {
                "invoiced_revenue_inr": round(float(sub["invoiced_revenue_inr"].sum()), 2),
                "customer_collections_inr": round(float(sub["customer_collections_inr"].sum()), 2),
                "supplier_payments_inr": round(float(sub["supplier_payments_inr"].sum()), 2),
                "operating_expenses_paid_inr": round(float(sub["operating_expenses_paid_inr"].sum()), 2),
                "other_cash_net_inr": round(float(sub["other_cash_net_inr"].sum()), 2),
                "operating_profit_proxy_inr": round(float(sub["operating_profit_proxy_inr"].sum()), 2),
                "net_cash_change_inr": round(float(sub["net_cash_change_inr"].sum()), 2),
                "ending_cash_inr": round(float(sub["closing_cash_inr"].iloc[-1]), 2),
            },
            "non_operating_cash_items": non_op_clean,
        }