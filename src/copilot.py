
"""Retention copilot: generate subscriber retention briefs."""

import os
import sys
import json
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, ROOT)
sys.path.insert(0, SRC_DIR)

from features import build_recharge_features
from llm_client import call_llm


OUTPUT_DIR = os.path.join(ROOT, "outputs")


def load_data():
    """Load cleaned datasets and build shared recharge features."""

    subscribers = pd.read_csv(
        os.path.join(ROOT, "data", "clean", "subscribers.csv")
    )

    recharges = pd.read_csv(
        os.path.join(ROOT, "data", "clean", "recharges.csv")
    )

    # Use the exact same feature engineering function as Part B.
    subscribers = build_recharge_features(
        subscribers,
        recharges,
        reference_date="2026-03-31",
    )

    priority = pd.read_csv(
        os.path.join(OUTPUT_DIR, "retention_priority.csv")
    )

    # Keep the existing plan data source unchanged.
    plans = pd.read_csv(
        os.path.join(ROOT, "data", "raw", "plans.csv")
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
    """Get failed recharge count from shared feature engineering."""

    subscribers, _, _, _ = load_data()

    subscriber = subscribers[
        subscribers["subscriber_id"] == subscriber_id
    ]

    if subscriber.empty:
        return 0

    return int(subscriber.iloc[0]["n_failed_6m"])


def load_retention_policy():
    """Load the retention offers policy."""

    policy_path = os.path.join(
        ROOT, "data", "policies", "retention_offers_policy.txt"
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

    failed_count = int(
        details["subscriber"]["n_failed_6m"]
    )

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

        if isinstance(brief_data, dict):
            brief_data["eligibility_note"] = eligibility_note
            return json.dumps(brief_data, indent=2)

        return json.dumps({
            "brief": brief_data,
            "eligibility_note": eligibility_note
        }, indent=2)

    except (json.JSONDecodeError, TypeError):
        return (
            response
            + "\n\nEligibility Note: "
            + eligibility_note
        )


def generate_retention_briefs():
    """Generate and save briefs for the top 15 priority subscribers."""

    _, priority, _, _ = load_data()

    top_subscribers = priority.head(15)

    output_path = os.path.join(
        OUTPUT_DIR, "retention_briefs.jsonl"
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    generated_count = 0

    with open(output_path, "w", encoding="utf-8") as file:
        for _, row in top_subscribers.iterrows():

            subscriber_id = row["subscriber_id"]

            print(
                f"\nGenerating brief for {subscriber_id}..."
            )

            brief = generate_retention_brief(subscriber_id)

            try:
                brief_data = json.loads(brief)

                if isinstance(brief_data, dict):
                    record = brief_data.copy()
                    record["subscriber_id"] = subscriber_id
                else:
                    record = {
                        "subscriber_id": subscriber_id,
                        "brief": brief_data
                    }

            except (json.JSONDecodeError, TypeError):
                record = {
                    "subscriber_id": subscriber_id,
                    "brief": brief
                }

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            generated_count += 1

            print(
                f"Brief generated for {subscriber_id}"
            )

            # Preserve the existing individual brief for TP00798.
            if subscriber_id == "TP00798":
                individual_path = os.path.join(
                    OUTPUT_DIR,
                    f"retention_brief_{subscriber_id}.json"
                )

                with open(
                    individual_path, "w", encoding="utf-8"
                ) as individual_file:
                    individual_file.write(brief)

    print("\n--- Retention Brief Generation Summary ---")
    print("Priority subscribers:", len(top_subscribers))
    print("Briefs generated:", generated_count)
    print("Output saved to:", output_path)


if __name__ == "__main__":
    generate_retention_briefs()
