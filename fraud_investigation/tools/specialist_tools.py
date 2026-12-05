"""Deterministic evidence tools used by the LangGraph specialist agents.

All data is synthetic. Jurisdiction tiers and the watchlist are demo
fixtures, not official risk classifications or sanctions lists.
"""

import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
HISTORY_CUTOFF = "2026-11-01"

# Synthetic demo tiers - not an official jurisdiction risk classification.
JURISDICTION_RISK_TIER = {
    "IN": "Domestic",
    "SG": "Standard",
    "AE": "Elevated",
}

POTENTIAL_MATCH_THRESHOLD = 0.82
WEAK_MATCH_THRESHOLD = 0.70


def _load_transactions() -> pd.DataFrame:
    return pd.read_csv(
        DATA_DIR / "transactions.csv",
        parse_dates=["timestamp"],
        date_format="%d-%m-%Y %H:%M",
    )


def _load_alert_context(customer_id: str, alert_id: str):
    """Return (alert, history, triggered) or an error dict."""
    alerts = pd.read_csv(DATA_DIR / "alerts.csv")
    alert_rows = alerts[
        (alerts["alert_id"] == alert_id)
        & (alerts["customer_id"] == customer_id)
    ]
    if alert_rows.empty:
        return {"error": "Alert not found for this customer."}

    alert = alert_rows.iloc[0]
    trigger_ids = str(alert["trigger_transaction_ids"]).split("|")

    transactions = _load_transactions()
    customer_txns = transactions[transactions["customer_id"] == customer_id]
    history = customer_txns[customer_txns["timestamp"] < HISTORY_CUTOFF]
    triggered = customer_txns[customer_txns["transaction_id"].isin(trigger_ids)]

    if len(triggered) != len(trigger_ids):
        return {"error": "Some triggering transactions were not found."}

    return alert, alerts, history, triggered


def get_customer_profile(customer_id: str, alert_id: str) -> dict:
    """KYC profile and whether the alert activity fits the customer's history."""
    context = _load_alert_context(customer_id, alert_id)
    if isinstance(context, dict):
        return context
    alert, alerts, history, triggered = context

    customers = pd.read_csv(DATA_DIR / "customers.csv")
    rows = customers[customers["customer_id"] == customer_id]
    if rows.empty:
        return {"error": "Customer not found."}
    customer = rows.iloc[0]

    alert_time = pd.to_datetime(alert["alert_timestamp"], format="%d-%m-%Y %H:%M")
    opened = pd.to_datetime(customer["account_open_date"], format="%d-%m-%Y")

    alert_times = pd.to_datetime(alerts["alert_timestamp"], format="%d-%m-%Y %H:%M")
    prior_alerts = alerts[
        (alerts["customer_id"] == customer_id) & (alert_times < alert_time)
    ]

    hist_max = float(history["amount_inr"].max()) if not history.empty else 0.0
    alert_max = float(triggered["amount_inr"].max())

    return {
        "customer_id": customer_id,
        "customer_type": customer["customer_type"],
        "occupation": customer["occupation"],
        "kyc_risk_rating": customer["kyc_risk_rating"],
        "account_age_years": round((alert_time - opened).days / 365.25, 1),
        "historical_transaction_count": int(len(history)),
        "historical_max_single_transaction": hist_max,
        "alert_max_single_transaction": alert_max,
        "alert_to_historical_max_ratio": (
            round(alert_max / hist_max, 2) if hist_max > 0 else None
        ),
        "historical_countries": sorted(history["country"].dropna().unique().tolist()),
        "historical_channels": sorted(history["channel"].dropna().unique().tolist()),
        "prior_alert_count": int(len(prior_alerts)),
    }


def analyze_counterparties(customer_id: str, alert_id: str) -> dict:
    """Counterparty relationships, geography and fan-out for the alert."""
    context = _load_alert_context(customer_id, alert_id)
    if isinstance(context, dict):
        return context
    _, _, history, triggered = context

    directory = pd.read_csv(DATA_DIR / "counterparties.csv").set_index("counterparty_id")
    known = set(history["counterparty_id"].dropna())

    counterparties = []
    for _, txn in triggered.sort_values("timestamp").iterrows():
        cp_id = txn["counterparty_id"]
        info = directory.loc[cp_id] if cp_id in directory.index else None
        counterparties.append({
            "transaction_id": txn["transaction_id"],
            "counterparty_id": cp_id,
            "counterparty_name": info["counterparty_name"] if info is not None else "Unknown",
            "entity_type": info["entity_type"] if info is not None else "Unknown",
            "country": txn["country"],
            "jurisdiction_tier": JURISDICTION_RISK_TIER.get(txn["country"], "Unclassified"),
            "direction": txn["direction"],
            "amount_inr": float(txn["amount_inr"]),
            "relationship": "existing" if cp_id in known else "new",
        })

    credits = triggered[triggered["direction"] == "credit"]
    debits = triggered[triggered["direction"] == "debit"]
    total_credit = float(credits["amount_inr"].sum())
    total_debit = float(debits["amount_inr"].sum())

    foreign = sorted({c["country"] for c in counterparties if c["country"] != "IN"})

    return {
        "alert_id": alert_id,
        "counterparties": counterparties,
        "new_counterparty_count": len({
            c["counterparty_id"] for c in counterparties if c["relationship"] == "new"
        }),
        "incoming_counterparty_count": int(credits["counterparty_id"].nunique()),
        "outgoing_counterparty_count": int(debits["counterparty_id"].nunique()),
        "pass_through_ratio": (
            round(total_debit / total_credit, 2) if total_credit > 0 else None
        ),
        "foreign_jurisdictions": foreign,
        "elevated_jurisdictions": sorted({
            c["country"] for c in counterparties
            if c["jurisdiction_tier"] == "Elevated"
        }),
        "historical_countries": sorted(history["country"].dropna().unique().tolist()),
    }


def _normalise(name: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(name).lower()))


def screen_counterparties(customer_id: str, alert_id: str) -> dict:
    """Fuzzy-match alert counterparties against a synthetic watchlist."""
    context = _load_alert_context(customer_id, alert_id)
    if isinstance(context, dict):
        return context
    _, _, _, triggered = context

    directory = pd.read_csv(DATA_DIR / "counterparties.csv").set_index("counterparty_id")
    watchlist = pd.read_csv(DATA_DIR / "watchlist.csv")

    results = []
    for cp_id in triggered["counterparty_id"].dropna().unique():
        name = (
            directory.loc[cp_id, "counterparty_name"]
            if cp_id in directory.index else str(cp_id)
        )
        best = None
        for _, entry in watchlist.iterrows():
            score = SequenceMatcher(
                None, _normalise(name), _normalise(entry["entry_name"])
            ).ratio()
            if best is None or score > best["similarity"]:
                best = {
                    "list_entry_id": entry["list_entry_id"],
                    "entry_name": entry["entry_name"],
                    "list_type": entry["list_type"],
                    "similarity": round(score, 3),
                }

        if best and best["similarity"] >= POTENTIAL_MATCH_THRESHOLD:
            status = "POTENTIAL_MATCH"
        elif best and best["similarity"] >= WEAK_MATCH_THRESHOLD:
            status = "WEAK_MATCH"
        else:
            status = "NO_MATCH"

        results.append({
            "counterparty_id": cp_id,
            "counterparty_name": name,
            "status": status,
            "best_match": best if status != "NO_MATCH" else None,
        })

    statuses = {r["status"] for r in results}
    overall = (
        "POTENTIAL_MATCH" if "POTENTIAL_MATCH" in statuses
        else "WEAK_MATCH" if "WEAK_MATCH" in statuses
        else "NO_MATCH"
    )

    return {
        "alert_id": alert_id,
        "screening_status": overall,
        "results": results,
        "note": (
            "Synthetic screening only. Potential matches require human "
            "disposition; the AI cannot clear a match."
        ),
    }
