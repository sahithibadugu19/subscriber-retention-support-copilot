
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

# Allow importing llm_client.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm

# Project paths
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
    """Test valid data and demonstrate Pydantic validation errors."""

    print("\n--- Pydantic Validation Tests ---")

    record = TicketRecord(
        subscriber_id="TP01253",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print("\nValid record:")
    print(record)
    print("\nConverted urgency type:", type(record.urgency))

    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="billing",
            urgency=9,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nInvalid urgency error:")
        print(error)

    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="refund",
            urgency=3,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nInvalid category error:")
        print(error)


# Create Pydantic output parser
parser = PydanticOutputParser(pydantic_object=TicketRecord)


# Create extraction prompt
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

    return call_llm(messages, temperature=0, max_tokens=300)


# Create extraction pipeline
extraction_chain = extraction_prompt | llm_function | parser

def extract_ticket_with_retry(ticket_text):
    """Extract ticket information and retry validation failures twice."""

    prompt_value = extraction_prompt.invoke({"ticket": ticket_text})

    messages = []

    for message in prompt_value.to_messages():
        role = "assistant" if message.type == "ai" else message.type

        if role == "human":
            role = "user"

        messages.append({
            "role": role,
            "content": message.content
        })

    for attempt in range(3):
        response = call_llm(
            messages,
            temperature=0,
            max_tokens=300
        )

        try:
            record = parser.parse(response)
            return record, attempt

        except (OutputParserException, ValidationError) as error:
            if attempt == 2:
                print("Extraction failed after 3 attempts.")
                return None, attempt

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {error}"
            })

    return None, 2


def run_extraction():
    """Extract all tickets, retry failures and save JSONL results."""

    import mock_llm

    # Reset mock before the independent extraction run
    mock_llm.reset()

    tickets = pd.read_csv(TICKETS_PATH)

    results = []
    first_attempt_success = 0
    retry_success = 0
    manual_review = 0

    print("\nStarting extraction for all tickets...")
    print("Total tickets:", len(tickets))

    for _, ticket in tickets.iterrows():

        ticket_id = ticket["ticket_id"]
        ticket_text = str(ticket["text"]).strip()

        print(f"Processing {ticket_id}...")

        # Handle unreadable tickets
        if ticket_text == "..." or ticket_text.lower() == "nan":
            results.append({
                "ticket_id": ticket_id,
                "subscriber_id": None,
                "category": None,
                "urgency": None,
                "wants_refund": None,
                "status": "manual_review"
            })

            manual_review += 1
            continue

        # Extract and validate
        record, attempt = extract_ticket_with_retry(ticket_text)

        if record is None:
            results.append({
                "ticket_id": ticket_id,
                "subscriber_id": None,
                "category": None,
                "urgency": None,
                "wants_refund": None,
                "status": "manual_review"
            })

            manual_review += 1
            continue

        if attempt == 0:
            first_attempt_success += 1
        else:
            retry_success += 1

        result = record.model_dump()
        result["ticket_id"] = ticket_id
        result["status"] = "success"

        results.append(result)

    # Save JSONL output
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    # Display summary
    print("\n--- Extraction Summary ---")
    print("Total tickets:", len(tickets))
    print("Successful on first attempt:", first_attempt_success)
    print("Successful after retry:", retry_success)
    print("Manual review:", manual_review)
    print("Total valid records:", first_attempt_success + retry_success)

    print("\nResults saved to:", OUTPUT_PATH)




    mock_llm.reset()

    sample_ticket = (
        "Subscriber ID TP01253. "
        "My last recharge went through fine, now I want to move to the Premium plan."
    )

    print("\n--- Single Ticket Extraction Test ---")

    result = extraction_chain.invoke({
        "ticket": sample_ticket
    })

    print(result)
    print("\nExtracted as dictionary:")
    print(result.model_dump())
if __name__ == "__main__":
    test_pydantic_validation()
    run_extraction()