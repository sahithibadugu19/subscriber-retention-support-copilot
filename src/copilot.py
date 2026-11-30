
"""Retention copilot: generate subscriber retention briefs."""

import os
import sys
import json
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm


def load_data():
    """Load all required datasets."""

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    subscribers = pd.read_csv(
        os.path.join(base_dir, "data", "raw", "subscribers.csv")
    )
    priority = pd.read_csv(
        os.path.join(base_dir, "outputs", "retention_priority.csv")
    )
    plans = pd.read_csv(
        os.path.join(base_dir, "data", "raw", "plans.csv")
    )
    recharges = pd.read_csv(
        os.path.join(base_dir, "data", "raw", "recharges.csv")
    )

    return subscribers, priority, plans, recharges


def get_subscriber_details(subscriber_id):
    """Get all relevant details for one subscriber."""

    subscribers, priority, plans, _ = load_data()

    subscriber = subscribers[
        subscribers["subscriber_id"] == subscriber_id
    ]
    risk = priority[
        priority["subscriber_id"] == subscriber_id
    ]

    if subscriber.empty or risk.empty:
        return None

    subscriber = subscriber.iloc[0].to_dict()
    risk = risk.iloc[0].to_dict()

    plan = plans[plans["plan_id"] == subscriber["plan_id"]]

    if not plan.empty:
        plan = plan.iloc[0].to_dict()
    else:
        plan = {}

    return {
        "subscriber": subscriber,
        "risk": risk,
        "plan": plan
    }


def get_risk_band(churn_probability):
    """Convert churn probability into a risk category."""

    if churn_probability >= 0.70:
        return "High"
    elif churn_probability >= 0.40:
        return "Medium"
    else:
        return "Low"


def count_failed_recharges(subscriber_id):
    """Count failed recharges in the available six-month period."""

    _, _, _, recharges = load_data()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )
    recharges["status"] = recharges["status"].str.lower()

    end_date = recharges["recharge_date"].max()
    start_date = end_date - pd.DateOffset(months=6)

    subscriber_recharges = recharges[
        (recharges["subscriber_id"] == subscriber_id)
        & (recharges["recharge_date"] >= start_date)
        & (recharges["recharge_date"] <= end_date)
        & (recharges["status"] == "failed")
    ]

    return len(subscriber_recharges)


def load_retention_policy():
    """Load the retention offers policy."""

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    policy_path = os.path.join(
        base_dir, "data", "policies", "retention_offers_policy.txt"
    )

    with open(policy_path, "r", encoding="utf-8") as file:
        return file.read()


def build_retention_prompt(details, failed_count):
    """Build the prompt for generating a retention brief."""

    subscriber = details["subscriber"]
    risk = details["risk"]

    risk_band = get_risk_band(risk["churn_probability"])
    policy_text = load_retention_policy()

    prompt = f"""
subscriber_id: {subscriber["subscriber_id"]}
risk_band: {risk_band}
tenure_months: {subscriber["tenure_months"]}
failed_recharges_6m: {failed_count}

city: {subscriber["city"]}
plan_name: {details["plan"].get("plan_name", "Unknown")}
monthly_price_inr: {details["plan"].get("monthly_price_inr", "Unknown")}
churn_probability: {risk["churn_probability"]:.2%}
revenue_at_risk_inr: {risk["revenue_at_risk_inr"]:.2f}

POLICY CONTEXT:
[retention_offers_policy.txt]
{policy_text}
"""

    return prompt


def generate_retention_brief(subscriber_id):
    """Generate a retention recommendation using the LLM."""

    details = get_subscriber_details(subscriber_id)

    if details is None:
        return "Subscriber not found in retention priority data."

    failed_count = count_failed_recharges(subscriber_id)

    prompt = build_retention_prompt(details, failed_count)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a subscriber retention specialist. "
                "Generate a retention recommendation using the "
                "provided subscriber details and policy context. "
                "Follow the policy strictly. RETENTION BRIEF"
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    response = call_llm(messages)

    eligibility_note = (
        "Previous offer acceptance history is unavailable. "
        "The retention desk must verify the 180-day restriction "
        "and active-offer/coupon restrictions before approval."
    )

    try:
        brief_data = json.loads(response)

        brief_data["eligibility_note"] = eligibility_note

        return json.dumps(brief_data, indent=2)

    except (json.JSONDecodeError, TypeError):
        return (
            response
            + "\n\nEligibility Note: "
            + eligibility_note
        )


if __name__ == "__main__":

    subscriber_id = "TP00798"

    details = get_subscriber_details(subscriber_id)

    if details:
        print("\nSubscriber Details:")
        print("Subscriber ID:", details["subscriber"]["subscriber_id"])
        print("City:", details["subscriber"]["city"])
        print("Tenure:", details["subscriber"]["tenure_months"], "months")

        print("\nRisk Details:")
        print("Churn Probability:", details["risk"]["churn_probability"])
        print("Revenue at Risk:", details["risk"]["revenue_at_risk_inr"])

        print("\nPlan Details:")
        print("Plan Name:", details["plan"]["plan_name"])
        print("Monthly Price:", details["plan"]["monthly_price_inr"])

        risk_band = get_risk_band(
            details["risk"]["churn_probability"]
        )
        print("\nRisk Band:", risk_band)

        failed_count = count_failed_recharges(subscriber_id)
        print("Failed Recharges in Available Six-Month Period:", failed_count)

        print("\nGenerating Retention Brief...")

        brief = generate_retention_brief(subscriber_id)

        print("\nGenerated Retention Brief:")
        print(brief)
        output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs",
         f"retention_brief_{subscriber_id}.json"
        )
        with open(output_path, "w", encoding="utf-8") as file:
            file.write(brief)

        print("\nRetention brief saved to:", output_path)

    else:
        print("Subscriber not found in retention priority data.")
