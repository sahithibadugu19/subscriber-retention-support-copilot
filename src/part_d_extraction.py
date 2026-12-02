"""Structured ticket information extraction using Pydantic."""

import os
import sys
import json
import pandas as pd

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import llm_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TICKETS_PATH = os.path.join(ROOT, "data", "raw", "tickets.csv")
OUTPUT_PATH = os.path.join(ROOT, "outputs", "ticket_extractions.jsonl")


class TicketRecord(BaseModel):
    """Validate structured information extracted from a ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def test_pydantic_validation():
    """Demonstrate Pydantic validation and type coercion."""

    print("\n--- Pydantic Validation Tests ---")

    record = TicketRecord(
        subscriber_id="TP01253",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print("Valid record:", record)
    print("Converted urgency type:", type(record.urgency))

    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="billing",
            urgency=9,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nInvalid urgency rejected:")
        print(error)

    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="refund",
            urgency=3,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nInvalid category rejected:")
        print(error)


parser = PydanticOutputParser(pydantic_object=TicketRecord)


extraction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET EXTRACTOR

Extract structured information from the customer support ticket.

Follow these rules:
- subscriber_id: Extract the subscriber ID if available, otherwise null.
- category: Choose billing, signal, plan_change, cancellation, or other.
- urgency: Choose an integer from 1 to 5.
- wants_refund: Return true if the customer wants a refund, otherwise false.

Return valid JSON only.
{format_instructions}"""
    ),
    ("human", "{ticket}")
]).partial(
    format_instructions=parser.get_format_instructions()
)


def llm_function(prompt_value):
    """Convert LangChain messages and call the LLM client."""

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
        max_tokens=300
    )


extraction_chain = extraction_prompt | llm_function | parser


def extract_ticket_with_retry(ticket_text):
    """Try extraction initially and retry validation failures twice."""

    prompt_value = extraction_prompt.invoke({"ticket": ticket_text})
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

    for attempt in range(1, 4):
        response = llm_client.call_llm(
            messages,
            temperature=0,
            max_tokens=300
        )

        try:
            record = parser.parse(response)
            return record, attempt

        except (OutputParserException, ValidationError) as error:
            if attempt == 3:
                return None, attempt

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {error}"
            })

    return None, 3


def run_extraction():
    """Extract all tickets, retry failures and save nested JSONL results."""

    import mock_llm

    mock_llm.reset()
    llm_client.reset_recovered_429_count()

    tickets = pd.read_csv(TICKETS_PATH)

    results = []
    first_attempt_success = 0
    retry_success = 0
    manual_review = 0

    print("\nStarting extraction...")
    print("Total tickets:", len(tickets))

    for _, ticket in tickets.iterrows():

        ticket_id = ticket["ticket_id"]

        if pd.isna(ticket["text"]):
            ticket_text = ""
        else:
            ticket_text = str(ticket["text"]).strip()

        print(f"Processing {ticket_id}...")

        # Even unreadable tickets are sent through all retry attempts.
        record, attempts = extract_ticket_with_retry(ticket_text)

        if record is None:
            status = "manual_review"
            record_data = None
            manual_review += 1

        else:
            status = "success"
            record_data = record.model_dump()

            if attempts == 1:
                first_attempt_success += 1
            else:
                retry_success += 1

        results.append({
            "ticket_id": ticket_id,
            "status": status,
            "attempts": attempts,
            "record": record_data
        })

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\n--- Extraction Summary ---")
    print("Total tickets:", len(tickets))
    print("Successful on first attempt:", first_attempt_success)
    print("Successful after retry:", retry_success)
    print("Manual review:", manual_review)
    print("Total valid records:", first_attempt_success + retry_success)
    print(
        "Recovered 429 responses:",
        llm_client.recovered_429_count
    )
    print("Total HTTP requests:", mock_llm._state["calls"])
    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    test_pydantic_validation()
    run_extraction()
