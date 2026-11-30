
"""Ticket classification using zero-shot and few-shot prompting."""

import os
import sys
import re
import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Allow importing llm_client.py from the src folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm

# Project paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TICKETS_PATH = os.path.join(ROOT, "data", "raw", "tickets.csv")
FEW_SHOT_PATH = os.path.join(ROOT, "data", "raw", "few_shot_examples.csv")
OUTPUT_PATH = os.path.join(ROOT, "outputs", "ticket_classification.csv")

CATEGORIES = ["billing", "signal", "plan_change", "cancellation"]


def llm_function(prompt_value):
    """Convert LangChain messages and send them to the LLM client."""   

    langchain_messages = prompt_value.to_messages()
    messages = []

    for message in langchain_messages:
        role = "assistant" if message.type == "ai" else message.type

        if role == "human":
            role = "user"

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages, temperature=0, max_tokens=100)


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
    ("system", "Classify the customer support ticket. Return only one category."),
    ("human", "Ticket: {ticket}")
])


# Strong zero-shot prompt
strong_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a TICKET CLASSIFIER for Tata Play customer support.

Classify each ticket into exactly one of these categories:

- billing: Payment failures, recharge issues, incorrect charges, refunds.
- signal: No signal, picture problems, freezing, pixelation or set-top box errors.
- plan_change: Upgrading, downgrading, adding or removing packs.
- cancellation: Closing, stopping or disconnecting the subscription.

Read the customer's main intention carefully.
Return only the label in lowercase.
Do not include explanations or additional text."""
    ),
    ("human", "Ticket: {ticket}")
])

# Few-shot prompt
few_shot_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a TICKET CLASSIFIER for Tata Play customer support.

Use the following labelled examples to understand the categories:

{examples}

Classify the new ticket into exactly one category:
billing, signal, plan_change, or cancellation.

Return only the label in lowercase."""
    ),
    ("human", "Ticket: {ticket}")
])


# Create LangChain pipelines
weak_chain = weak_prompt | llm_function | StrOutputParser()

strong_chain = strong_prompt | llm_function | StrOutputParser()

few_shot_chain = few_shot_prompt | llm_function | StrOutputParser()


def clean_prediction(response):
    """Extract and validate a category from the LLM response."""

    prediction = response.strip().lower()
    prediction = prediction.replace("`", "")
    prediction = prediction.replace('"', "")
    prediction = prediction.replace("'", "")

    match = re.search(
        r"\b(billing|signal|plan_change|cancellation)\b",
        prediction
    )

    if match:
        return match.group(1)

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
def run_classification():
    """Run weak zero-shot, strong zero-shot and few-shot classification."""

    import mock_llm

    # Load datasets
    tickets = pd.read_csv(TICKETS_PATH)
    examples = pd.read_csv(FEW_SHOT_PATH)

    # Remove unreadable tickets
    tickets = tickets.dropna(subset=["text"]).copy()
    tickets["text"] = tickets["text"].astype(str).str.strip()
    tickets = tickets[tickets["text"] != "..."].copy()

    print("Readable tickets:", len(tickets))

    # Format few-shot examples
    example_text = build_few_shot_examples(examples)

    # Run weak zero-shot classification
    print("\nRunning weak zero-shot classification...")
    mock_llm.reset()

    weak_predictions = []

    for ticket in tickets["text"]:
        response = weak_chain.invoke({"ticket": ticket})
        weak_predictions.append(clean_prediction(response))

    # Run strong zero-shot classification
    print("Running strong zero-shot classification...")
    mock_llm.reset()

    strong_predictions = []

    for ticket in tickets["text"]:
        response = strong_chain.invoke({"ticket": ticket})
        strong_predictions.append(clean_prediction(response))

    # Run few-shot classification
    print("Running few-shot classification...")
    mock_llm.reset()

    few_shot_predictions = []

    for ticket in tickets["text"]:
        response = few_shot_chain.invoke({
            "ticket": ticket,
            "examples": example_text
        })
        few_shot_predictions.append(clean_prediction(response))

    # Store predictions
    tickets["weak_prediction"] = weak_predictions
    tickets["strong_prediction"] = strong_predictions
    tickets["few_shot_prediction"] = few_shot_predictions

    # Create output directory
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    # Save results
    tickets.to_csv(OUTPUT_PATH, index=False)

    # Display evaluation results
    for method in [
        "weak_prediction",
        "strong_prediction",
        "few_shot_prediction"
    ]:
        evaluation = tickets.rename(
            columns={method: "prediction"}
        )

        valid, correct, accuracy = calculate_accuracy(evaluation)

        print(f"\n{method}")
        print("Valid predictions:", valid)
        print("Correct predictions:", correct)
        print(f"Accuracy: {accuracy:.2f}%")

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    run_classification()