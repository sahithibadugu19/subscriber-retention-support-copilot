
"""Generate validated retention briefs for the top 15 subscribers."""

import json
import os
import sqlite3
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_client import call_llm
from features import NUMERIC_FEATURES, CATEGORICAL_FEATURES


ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "outputs")
DB_PATH = os.path.join(ROOT, "data", "tataplay.db")
MODEL_PATH = os.path.join(OUTPUT_DIR, "churn_model.joblib")

REFERENCE_DATE = "2026-03-31"
SIX_MONTH_START = "2025-09-30"
ELIGIBILITY_NOTE = (
    "Previous offer acceptance history is unavailable. The retention desk "
    "must verify the 180-day restriction and active-offer/coupon restrictions "
    "before approval."
)


class RetentionBrief(BaseModel):
    """Validate a retention recommendation returned by the LLM."""

    model_config = ConfigDict(extra="forbid")

    subscriber_id: str = Field(min_length=1)
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str = Field(min_length=1)
    policy_source: Literal["retention_offers_policy.txt"]
    eligibility_note: str = ELIGIBILITY_NOTE


def load_data():
    """Load the modelling data, priority list, segments and plans."""

    modelling = pd.read_csv(
        os.path.join(ROOT, "data", "clean", "modelling_table.csv")
    )
    priority = pd.read_csv(
        os.path.join(OUTPUT_DIR, "retention_priority.csv")
    )
    segments = pd.read_csv(
        os.path.join(OUTPUT_DIR, "segments.csv")
    )
    plans = pd.read_csv(
        os.path.join(ROOT, "data", "clean", "plans.csv")
    )

    return modelling, priority, segments, plans


def load_churn_model():
    """Load the saved Part B churn prediction pipeline."""

    return joblib.load(MODEL_PATH)


def get_risk_band(probability):
    """Convert a churn probability into its risk category."""

    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def get_sqlite_features(subscriber_id):
    """Retrieve tenure and six-month failed recharge count from SQLite."""

    connection = sqlite3.connect(DB_PATH)

    try:
        query = """
            SELECT
                s.tenure_months,
                COUNT(
                    CASE WHEN LOWER(r.status) = 'failed'
                    THEN 1 END
                ) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
                AND DATE(r.recharge_date) BETWEEN DATE(?) AND DATE(?)
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
        """

        result = pd.read_sql_query(
            query,
            connection,
            params=(SIX_MONTH_START, REFERENCE_DATE, subscriber_id),
        )
    finally:
        connection.close()

    if result.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in SQLite.")

    return result.iloc[0].to_dict()


def get_subscriber_details(
    subscriber_id, modelling, priority, segments, plans, model
):
    """Combine subscriber details and generate a fresh churn prediction."""

    subscriber_rows = modelling[
        modelling["subscriber_id"] == subscriber_id
    ]
    priority_rows = priority[
        priority["subscriber_id"] == subscriber_id
    ]
    segment_rows = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if subscriber_rows.empty or priority_rows.empty or segment_rows.empty:
        raise ValueError(f"Required data missing for {subscriber_id}.")

    subscriber = subscriber_rows.iloc[0].copy()
    priority_row = priority_rows.iloc[0].to_dict()
    segment = segment_rows.iloc[0].to_dict()

    feature_names = list(model.feature_names_in_)
    missing_features = [
        name for name in feature_names if name not in subscriber.index
    ]

    if missing_features:
        raise ValueError(f"Missing model features: {missing_features}")

    model_input = pd.DataFrame(
        [subscriber[feature_names].to_dict()],
        columns=feature_names,
    )

    probability = float(model.predict_proba(model_input)[0][1])
    risk_band = get_risk_band(probability)

    plan_rows = plans[plans["plan_id"] == subscriber["plan_id"]]
    plan = (
        plan_rows.iloc[0].to_dict()
        if not plan_rows.empty
        else {}
    )

    sql_features = get_sqlite_features(subscriber_id)

    return {
        "subscriber": subscriber.to_dict(),
        "priority": priority_row,
        "segment": segment,
        "plan": plan,
        "tenure_months": sql_features["tenure_months"],
        "n_failed_6m": int(sql_features["n_failed_6m"]),
        "churn_probability": probability,
        "risk_band": risk_band,
    }


def load_retention_policy():
    """Read the retention offers policy document."""

    policy_path = os.path.join(
        ROOT, "data", "policies", "retention_offers_policy.txt"
    )

    with open(policy_path, "r", encoding="utf-8") as file:
        return file.read()


def build_retention_prompt(details):
    """Build a policy-grounded prompt using verified subscriber facts."""

    subscriber = details["subscriber"]
    priority = details["priority"]
    plan = details["plan"]
    segment = details["segment"]

    policy_text = load_retention_policy()

    return f"""subscriber_id: {subscriber["subscriber_id"]}
risk_band: {details["risk_band"]}
churn_probability: {details["churn_probability"]:.4f}
segment_name: {segment["segment_name"]}
tenure_months: {details["tenure_months"]}
failed_recharges_6m: {details["n_failed_6m"]}
city: {subscriber["city"]}
plan_name: {plan.get("plan_name", "Unknown")}
monthly_price_inr: {plan.get("monthly_price_inr", "Unknown")}
predicted_next_recharge_inr: {priority["predicted_next_recharge_inr"]}
revenue_at_risk_inr: {priority["revenue_at_risk_inr"]}

POLICY CONTEXT:
[retention_offers_policy.txt]
{policy_text}

Generate a practical retention recommendation using the supplied facts.
Follow the policy strictly. Do not invent eligibility or offer acceptance history.

Return valid JSON with exactly these four fields:
subscriber_id, risk_band, recommended_action, policy_source

Use "retention_offers_policy.txt" as policy_source.
"""


def generate_validated_brief(subscriber_id, details):
    """Generate a brief and validate it, retrying invalid responses twice."""

    prompt = build_retention_prompt(details)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a subscriber retention specialist. "
                "Use only the supplied subscriber facts and policy context. "
                "Do not invent policy details. Return JSON only. "
                "RETENTION BRIEF"
            ),
        },
        {"role": "user", "content": prompt},
    ]

    last_error = None

    for attempt in range(3):
        response = call_llm(messages, temperature=0.0, max_tokens=300)

        try:
            brief = RetentionBrief.model_validate_json(response)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Generated subscriber_id does not match input.")

            if brief.risk_band != details["risk_band"]:
                raise ValueError("Generated risk_band does not match model prediction.")

            # Keep the eligibility warning grounded in known information.
            brief = brief.model_copy(
                update={"eligibility_note": ELIGIBILITY_NOTE}
            )

            return brief

        except (ValidationError, ValueError, json.JSONDecodeError) as error:
            last_error = str(error)

            if attempt < 2:
                messages.append(
                    {"role": "assistant", "content": response}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous response failed validation. "
                            "Correct the JSON and return only the required "
                            f"four fields. Validation error: {last_error}"
                        ),
                    }
                )

    raise ValueError(
        f"Could not generate a valid brief for {subscriber_id}: {last_error}"
    )


def generate_retention_briefs():
    """Generate and save validated briefs for the top 15 priority subscribers."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    modelling, priority, segments, plans = load_data()
    model = load_churn_model()

    top_subscribers = priority.head(15)
    output_path = os.path.join(OUTPUT_DIR, "retention_briefs.jsonl")

    risk_counts = {"High": 0, "Medium": 0, "Low": 0}
    action_counts = {}

    with open(output_path, "w", encoding="utf-8") as output_file:
        for _, row in top_subscribers.iterrows():
            subscriber_id = row["subscriber_id"]

            print(f"\nGenerating brief for {subscriber_id}...")

            details = get_subscriber_details(
                subscriber_id,
                modelling,
                priority,
                segments,
                plans,
                model,
            )

            brief = generate_validated_brief(subscriber_id, details)

            record = {
                "subscriber_id": subscriber_id,
                "churn_probability": round(
                    details["churn_probability"], 4
                ),
                "risk_band": brief.risk_band,
                "segment_name": details["segment"]["segment_name"],
                "tenure_months": details["tenure_months"],
                "failed_recharges_6m": details["n_failed_6m"],
                "predicted_next_recharge_inr": details["priority"][
                    "predicted_next_recharge_inr"
                ],
                "revenue_at_risk_inr": details["priority"][
                    "revenue_at_risk_inr"
                ],
                **brief.model_dump(),
            }

            output_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            risk_counts[brief.risk_band] += 1
            action_counts[brief.recommended_action] = (
                action_counts.get(brief.recommended_action, 0) + 1
            )

            print(
                f"Validated: {subscriber_id} | "
                f"{brief.risk_band} | "
                f"{details['segment']['segment_name']}"
            )

            if subscriber_id == "TP00798":
                individual_path = os.path.join(
                    OUTPUT_DIR,
                    f"retention_brief_{subscriber_id}.json",
                )

                with open(
                    individual_path, "w", encoding="utf-8"
                ) as individual_file:
                    json.dump(
                        record,
                        individual_file,
                        indent=2,
                        ensure_ascii=False,
                    )

    print("\n========== RETENTION COPILOT SUMMARY ==========")
    print("Priority subscribers:", len(top_subscribers))
    print("Validated briefs:", sum(risk_counts.values()))
    print("Risk band counts:", risk_counts)
    print("Recommended action counts:", action_counts)
    print("Saved to:", output_path)


if __name__ == "__main__":
    generate_retention_briefs()
