"""Ticket classification using zero-shot and few-shot prompting."""

import os
import sys
import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Import the Part D LLM client.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_client

# Project paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TICKETS_PATH = os.path.join(ROOT, "data", "raw", "tickets.csv")
FEW_SHOT_PATH = os.path.join(ROOT, "data", "raw", "few_shot_examples.csv")
OUTPUT_PATH = os.path.join(ROOT, "outputs", "ticket_classification.csv")

CATEGORIES = ["billing", "signal", "plan_change", "cancellation"]


def llm_function(prompt_value):
    """Convert LangChain messages and send them to the LLM client."""

    messages = []

    for message in prompt_value.to_messages():
        role = message.type

        if role == "human":
            role = "user"
        elif role == "ai":
            role = "assistant"

        messages.append({
            "role": role,
            "content": message.content
        })

    return llm_client.call_llm(
        messages,
        temperature=0,
        max_tokens=100
    )


def build_few_shot_examples(examples):
    """Format labelled examples for the few-shot prompt."""

    formatted_examples = []

    for _, example in examples.iterrows():
        formatted_examples.append(
            f"Ticket: {example['text']}\n"
            f"Label: {example['label']}"
        )

    return "\n\n".join(formatted_examples)


# Weak zero-shot prompt
weak_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET CLASSIFIER. Classify the ticket."),
    ("human", "Ticket: {ticket}")
])


# Strong zero-shot prompt
strong_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER.

You classify Tata Play customer support tickets.

Choose exactly one of these labels:
- billing: Payment failures, recharge issues, incorrect charges or refunds.
- signal: No signal, picture problems, freezing, pixelation or set-top box errors.
- plan_change: Upgrading, downgrading, adding or removing packs.
- cancellation: Closing, stopping or disconnecting a subscription.

Identify the customer's main intention.
Do not create new labels.
Reply with only the label in lowercase.
Do not include explanations or additional text."""
    ),
    ("human", "Ticket: {ticket}")
])


# Few-shot prompt
few_shot_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER.

Use these labelled examples to understand the categories:

{examples}

Classify the new Tata Play support ticket into exactly one of:
billing, signal, plan_change, cancellation.

Do not create new labels.
Reply with only the label in lowercase.
Do not include explanations or additional text."""
    ),
    ("human", "Ticket: {ticket}")
])


# Create LangChain LCEL pipelines
weak_chain = weak_prompt | llm_function | StrOutputParser()
strong_chain = strong_prompt | llm_function | StrOutputParser()
few_shot_chain = few_shot_prompt | llm_function | StrOutputParser()


def clean_prediction(response):
    """Accept only an exact valid category label."""

    prediction = str(response).strip().lower()

    if prediction in CATEGORIES:
        return prediction

    return "invalid"


def calculate_accuracy(results):
    """Calculate valid predictions, correct predictions and accuracy."""

    valid_results = results[
        results["prediction"].isin(CATEGORIES)
    ]

    correct = (
        valid_results["prediction"] == valid_results["true_category"]
    ).sum()

    total = len(results)
    accuracy = (correct / total) * 100 if total else 0

    return len(valid_results), correct, accuracy


def evaluate_predictions(method_name, predictions, tickets):
    """Display evaluation and recovered rate limits for one experiment."""

    evaluation = pd.DataFrame({
        "prediction": predictions,
        "true_category": tickets["true_category"].values
    })

    valid, correct, accuracy = calculate_accuracy(evaluation)

    print(f"\n{method_name}")
    print("Valid predictions:", valid)
    print("Correct predictions:", correct)
    print(f"Accuracy: {accuracy:.2f}%")
    print(
        "Recovered 429 responses:",
        llm_client.recovered_429_count
    )


def reset_experiment(mock_llm):
    """Reset mock request count and rate-limit counter."""

    mock_llm.reset()
    llm_client.reset_recovered_429_count()


def run_classification():
    """Run weak zero-shot, strong zero-shot and few-shot classification."""

    import mock_llm

    tickets = pd.read_csv(TICKETS_PATH)
    examples = pd.read_csv(FEW_SHOT_PATH)

    # Remove unreadable tickets
    tickets = tickets.dropna(subset=["text"]).copy()
    tickets["text"] = tickets["text"].astype(str).str.strip()
    tickets = tickets[tickets["text"] != "..."].copy()

    print("Readable tickets:", len(tickets))

    example_text = build_few_shot_examples(examples)

    # Weak zero-shot
    print("\nRunning weak zero-shot classification...")
    reset_experiment(mock_llm)

    weak_predictions = []

    for ticket in tickets["text"]:
        response = weak_chain.invoke({"ticket": ticket})
        weak_predictions.append(clean_prediction(response))

    evaluate_predictions(
        "Weak zero-shot",
        weak_predictions,
        tickets
    )

    # Strong zero-shot
    print("\nRunning strong zero-shot classification...")
    reset_experiment(mock_llm)

    zero_shot_predictions = []

    for ticket in tickets["text"]:
        response = strong_chain.invoke({"ticket": ticket})
        zero_shot_predictions.append(clean_prediction(response))

    evaluate_predictions(
        "Strong zero-shot",
        zero_shot_predictions,
        tickets
    )

    # Few-shot
    print("\nRunning few-shot classification...")
    reset_experiment(mock_llm)

    few_shot_predictions = []

    for ticket in tickets["text"]:
        response = few_shot_chain.invoke({
            "ticket": ticket,
            "examples": example_text
        })
        few_shot_predictions.append(clean_prediction(response))

    evaluate_predictions(
        "Few-shot",
        few_shot_predictions,
        tickets
    )

    # Save exactly the required output columns
    output = tickets[["ticket_id", "true_category"]].copy()
    output["zero_shot"] = zero_shot_predictions
    output["few_shot"] = few_shot_predictions

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    print("\nResults saved to:", OUTPUT_PATH)
    print("Output rows:", len(output))
    print("Output columns:", list(output.columns))


if __name__ == "__main__":
    run_classification()
