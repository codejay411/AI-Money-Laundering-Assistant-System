
# Expected tool calls for the LangGraph multi-agent workflow. The supervisor
# chooses specialists dynamically, so tool precision/recall measures whether
# it dispatched the right ones.
ALL_SPECIALIST_TOOLS = [
    "analyze_transactions",
    "get_customer_profile",
    "analyze_counterparties",
    "screen_counterparties",
    "search_aml_policy",
]

GOLDEN_DATASET = [
    {
        # Rapid pass-through to a new UAE beneficiary; potential screening match.
        "alert_id": "AML-001",
        "customer_id": "C101",
        "expected_tools": ALL_SPECIALIST_TOOLS,
        "expected_policy_ids": ["POL-002", "POL-003", "POL-007"],
    },
    {
        # Single high-value payment to a new Singapore supplier.
        "alert_id": "AML-002",
        "customer_id": "C102",
        "expected_tools": ALL_SPECIALIST_TOOLS,
        "expected_policy_ids": ["POL-001", "POL-004"],
    },
    {
        # Domestic credit split across new counterparties; weak screening match.
        "alert_id": "AML-003",
        "customer_id": "C103",
        "expected_tools": ALL_SPECIALIST_TOOLS,
        "expected_policy_ids": ["POL-001", "POL-005"],
    },
]
