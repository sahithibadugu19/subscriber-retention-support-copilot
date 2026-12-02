"""Generate policy-grounded retention briefs for the top 15 subscribers."""

import json
import math
import os
import sqlite3

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing import Literal

from llm_client import call_llm
from features import build_recharge_features
from src.part_d_rag import build_policy_collection, retrieve_policy_chunks


ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "outputs")
DATA_DIR = os.path.join(ROOT, "data")
DB_PATH = os.path.join(DATA_DIR, "tataplay.db")
MODEL_PATH = os.path.join(OUTPUT_DIR, "churn_model.joblib")

REFERENCE_DATE = "2026-03-31"
SIX_MONTH_START = "2025-09-30"
POLICY_FILE = "retention_offers_policy.txt"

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
    """Build subscriber features using the shared Part B feature builder."""

    subscribers = pd.read_csv(
        os.path.join(DATA_DIR, "clean", "subscribers.csv")
    )
    recharges = pd.read_csv(
        os.path.join(DATA_DIR, "clean", "recharges.csv")
    )

    modelling = build_recharge_features(
        subscribers,
        recharges,
        reference_date=REFERENCE_DATE,
    )

    priority = pd.read_csv(
        os.path.join(OUTPUT_DIR, "retention_priority.csv")
    )
    segments = pd.read_csv(
        os.path.join(OUTPUT_DIR, "segments.csv")
    )
    plans = pd.read_csv(
        os.path.join(DATA_DIR, "raw", "plans.csv")
    )

    return modelling, priority, segments, plans


def load_churn_model():
    """Load the saved Part B churn prediction pipeline."""
    return joblib.load(MODEL_PATH)


def get_risk_band(probability):
    """Convert churn probability into a risk category."""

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
    """Combine subscriber data and independently verify the prediction."""

    subscriber_rows = modelling[
        modelling["subscriber_id"] == subscriber_id
    ]
    priority_rows = priority[
        priority["subscriber_id"] == subscriber_id
    ]
    segment_rows = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if (
        subscriber_rows.empty
        or priority_rows.empty
        or segment_rows.empty
    ):
        raise ValueError(f"Required data missing for {subscriber_id}.")

    subscriber = subscriber_rows.iloc[0].copy()
    priority_row = priority_rows.iloc[0].to_dict()
    segment = segment_rows.iloc[0].to_dict()

    feature_names = list(model.feature_names_in_)
    missing_features = [
        name for name in feature_names
        if name not in subscriber.index
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features for {subscriber_id}: {missing_features}"
        )

    model_input = pd.DataFrame(
        [subscriber[feature_names].to_dict()],
        columns=feature_names,
    )

    probability = float(model.predict_proba(model_input)[0][1])

    saved_probability = float(priority_row["churn_probability"])

    if not math.isclose(
        probability,
        saved_probability,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise ValueError(
            f"Churn probability mismatch for {subscriber_id}: "
            f"recalculated={probability:.8f}, "
            f"saved={saved_probability:.8f}"
        )

    risk_band = get_risk_band(probability)

    plan_rows = plans[
        plans["plan_id"].astype(str) == str(subscriber["plan_id"])
    ]
    plan = plan_rows.iloc[0].to_dict() if not plan_rows.empty else {}

    sql_features = get_sqlite_features(subscriber_id)

    builder_failed = int(subscriber["n_failed_6m"])
    sqlite_failed = int(sql_features["n_failed_6m"])

    if builder_failed != sqlite_failed:
        raise ValueError(
            f"Failed recharge count mismatch for {subscriber_id}: "
            f"builder={builder_failed}, SQLite={sqlite_failed}"
        )

    if int(subscriber["tenure_months"]) != int(sql_features["tenure_months"]):
        raise ValueError(
            f"Tenure mismatch for {subscriber_id}."
        )

    return {
        "subscriber": subscriber.to_dict(),
        "priority": priority_row,
        "segment": segment,
        "plan": plan,
        "tenure_months": int(sql_features["tenure_months"]),
        "n_failed_6m": sqlite_failed,
        "churn_probability": probability,
        "risk_band": risk_band,
    }


def retrieve_retention_context(collection):
    """Retrieve the three best matching chunks from the retention policy."""

    question = (
        "Retention offers for High risk subscribers, including loyalty "
        "discounts, free add-on packs, auto-renew setup calls, failed "
        "recharges and seven day grace extensions."
    )

    # Retrieve the complete small collection, then retain the best
    # matching chunks belonging to the retention offers policy.
    retrieved = retrieve_policy_chunks(
        collection,
        question,
        k=collection.count(),
    )

    retention_chunks = [
        chunk for chunk in retrieved
        if chunk["source"] == POLICY_FILE
    ][:3]

    if not retention_chunks:
        raise ValueError(
            "No retention policy chunks were retrieved from ChromaDB."
        )

    context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in retention_chunks
    )

    print(
        "Retention policy chunks retrieved:",
        len(retention_chunks),
    )

    return context


def build_retention_prompt(details, policy_context):
    """Build a prompt using verified facts and retrieved policy context."""

    subscriber = details["subscriber"]
    priority = details["priority"]
    plan = details["plan"]
    segment = details["segment"]

    return f"""FACTS:
subscriber_id: {subscriber["subscriber_id"]}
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
{policy_context}

Generate a practical retention recommendation using the supplied facts.
Follow the retrieved policy strictly. Do not invent eligibility,
offer acceptance history or policy rules.

Return valid JSON with exactly these four fields:
subscriber_id, risk_band, recommended_action, policy_source

Use "retention_offers_policy.txt" as policy_source.
"""


def generate_validated_brief(
    subscriber_id, details, policy_context
):
    """Generate a brief and validate it, retrying invalid responses twice."""

    prompt = build_retention_prompt(details, policy_context)

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. You are a subscriber retention specialist. "
                "Use only the supplied subscriber facts and retrieved policy "
                "context. Do not invent policy details or eligibility. "
                "Return valid JSON only."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    last_error = None

    for attempt in range(3):
        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300,
        )

        try:
            brief = RetentionBrief.model_validate_json(response)

            if brief.subscriber_id != subscriber_id:
                raise ValueError(
                    "Generated subscriber_id does not match input."
                )

            if brief.risk_band != details["risk_band"]:
                raise ValueError(
                    "Generated risk_band does not match model prediction."
                )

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
                            prompt
                            + "\n\nVALIDATION ERROR: "
                            + last_error
                            + "\nCorrect the response. Return only valid "
                            "JSON with the four required fields."
                        ),
                    }
                )

    raise ValueError(
        f"Could not generate a valid brief for "
        f"{subscriber_id}: {last_error}"
    )


def generate_retention_briefs():
    """Generate and save validated briefs for the top 15 subscribers."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    modelling, priority, segments, plans = load_data()
    model = load_churn_model()

    top_subscribers = priority.head(15)

    if len(top_subscribers) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(top_subscribers)}."
        )

    if top_subscribers["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate subscriber IDs in priority list.")

    print("Building policy collection...")
    collection = build_policy_collection()

    policy_context = retrieve_retention_context(collection)

    output_path = os.path.join(
        OUTPUT_DIR,
        "retention_briefs.jsonl",
    )

    risk_counts = {"High": 0, "Medium": 0, "Low": 0}
    action_counts = {}

    individual_path = os.path.join(
        OUTPUT_DIR,
        "retention_brief_TP00798.json",
    )
    tp00798_saved = False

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

            brief = generate_validated_brief(
                subscriber_id,
                details,
                policy_context,
            )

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
            output_file.flush()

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
                with open(
                    individual_path,
                    "w",
                    encoding="utf-8",
                ) as individual_file:
                    json.dump(
                        record,
                        individual_file,
                        indent=2,
                        ensure_ascii=False,
                    )

                tp00798_saved = True

    if not tp00798_saved:
        raise ValueError(
            "TP00798 was not found in the top 15 priority subscribers."
        )

    print("\n========== RETENTION COPILOT SUMMARY ==========")
    print("Priority subscribers:", len(top_subscribers))
    print("Validated briefs:", sum(risk_counts.values()))
    print("Risk band counts:", risk_counts)
    print("Recommended action counts:", action_counts)
    print("Saved to:", output_path)
    print("Individual brief:", individual_path)


if __name__ == "__main__":
    generate_retention_briefs()
