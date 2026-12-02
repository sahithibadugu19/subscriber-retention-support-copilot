
"""RAG policy assistant: load, chunk, retrieve, and evaluate policy documents."""

import os
import glob
import chromadb
import pandas as pd
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm
import mock_llm
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POLICY_DIR = os.path.join(ROOT, "data", "policies")


def chunk_text(text, chunk_size=400, overlap=60):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    step = chunk_size - overlap

    while start + overlap < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += step

    return chunks


def load_policy_chunks(chunk_size=400, overlap=60):
    """Load policy text files and split them into chunks."""
    all_chunks = []
    all_metadata = []
    all_ids = []

    files = glob.glob(os.path.join(POLICY_DIR, "*.txt"))

    for file_path in sorted(files):
        filename = os.path.basename(file_path)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(text, chunk_size, overlap)

        for chunk_index, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadata.append({
                "source": filename,
                "chunk": chunk_index
            })
            all_ids.append(f"{filename}_chunk_{chunk_index}")

    print("Policy documents loaded:", len(files))
    print("Total chunks created:", len(all_chunks))

    return all_chunks, all_metadata, all_ids



def build_policy_collection(chunk_size=400, overlap=60, collection_name="tata_play_policies"):
    """Create an in-memory ChromaDB collection for policy chunks."""
    chunks, metadata, ids = load_policy_chunks(chunk_size, overlap)

    client = chromadb.Client()
    embedding_function = DefaultEmbeddingFunction()

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    collection.add(
        documents=chunks,
        metadatas=metadata,
        ids=ids
    )

    print("Policy chunks added to ChromaDB:", collection.count())

    return collection

def retrieve_policy_chunks(collection, question, k=3):
    """Retrieve the most relevant policy chunks for a question."""
    results = collection.query(
        query_texts=[question],
        n_results=k
    )

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):
        distance = results["distances"][0][i]
        similarity = 1 - distance

        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "chunk": results["metadatas"][0][i]["chunk"],
            "similarity": similarity
        })

    return retrieved_chunks


def answer_policy_question(collection, question):
    """Answer a policy question using retrieved policy information."""

    retrieved_chunks = retrieve_policy_chunks(
        collection, question, k=3
    )

    if not retrieved_chunks or max(
        chunk["similarity"] for chunk in retrieved_chunks
    ) < 0.32:
        return "I don't have enough information to answer that."

    print("\nRetrieved Policy Chunks:")

    for chunk in retrieved_chunks:
        print(
            "Source:", chunk["source"],
            "| Similarity:", round(chunk["similarity"], 3)
        )

    context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}" for chunk in retrieved_chunks
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT: You are a Tata Play customer support assistant. "
                "Answer questions using only the provided policy context. "
                "Do not invent policy details. "
                "If the answer is not available in the context, "
                "say that the information is not available in the provided policies. "
                "Give clear and simple answers."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}"
            )
        }
    ]

    answer = call_llm(messages)

    return answer


def keyword_search(question, chunks, metadata, k=3):
    """Retrieve chunks using simple keyword matching."""
    question_words = set(question.lower().split())

    scores = []

    for chunk, meta in zip(chunks, metadata):
        chunk_words = set(chunk.lower().split())
        score = len(question_words.intersection(chunk_words))

        scores.append({
            "text": chunk,
            "source": meta["source"],
            "score": score
        })

    scores.sort(key=lambda item: item["score"], reverse=True)

    return scores[:k]



def evaluate_retrieval(collection):
    """Evaluate policy retrieval and save question-level results."""

    eval_path = os.path.join(ROOT, "data", "raw", "policy_eval.csv")
    output_path = os.path.join(ROOT, "outputs", "rag_eval.csv")

    evaluation = pd.read_csv(eval_path)
    chunks, metadata, _ = load_policy_chunks()

    top1_correct = 0
    top3_correct = 0
    keyword_top3_correct = 0
    answerable_count = 0
    unanswerable_count = 0
    evaluation_results = []

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        results = retrieve_policy_chunks(collection, question, k=3)
        keyword_results = keyword_search(question, chunks, metadata, k=3)
        is_answerable = pd.notna(expected_file)

        retrieved_top1 = results[0]["source"] if results else None
        retrieved_top3 = "; ".join(result["source"] for result in results)
        keyword_top3 = "; ".join(result["source"] for result in keyword_results)

        if is_answerable:
            answerable_count += 1
            top1_match = retrieved_top1 == expected_file
            top3_match = any(result["source"] == expected_file for result in results)
            keyword_match = any(result["source"] == expected_file for result in keyword_results)

            top1_correct += int(top1_match)
            top3_correct += int(top3_match)
            keyword_top3_correct += int(keyword_match)
        else:
            unanswerable_count += 1
            top1_match = None
            top3_match = None
            keyword_match = None

        evaluation_results.append({
            "question": question,
            "expected_file": expected_file if is_answerable else None,
            "answerable": is_answerable,
            "retrieved_top1": retrieved_top1,
            "retrieved_top3": retrieved_top3,
            "keyword_top3": keyword_top3,
            "top1_correct": top1_match,
            "top3_correct": top3_match,
            "keyword_top3_correct": keyword_match
        })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(evaluation_results).to_csv(output_path, index=False)

    print("\n--- Retrieval Evaluation ---")
    print("Total questions:", len(evaluation))
    print("Answerable questions:", answerable_count)
    print("Unanswerable questions:", unanswerable_count)
    print(f"Top-1 accuracy: {top1_correct}/{answerable_count} ({top1_correct / answerable_count * 100:.2f}%)")
    print(f"Top-3 accuracy: {top3_correct}/{answerable_count} ({top3_correct / answerable_count * 100:.2f}%)")
    print(f"Keyword Search Top-3 accuracy: {keyword_top3_correct}/{answerable_count} ({keyword_top3_correct / answerable_count * 100:.2f}%)")
    print("Evaluation results saved to:", output_path)

def evaluate_grounding(collection):
    """Compare grounded and ungrounded policy answers against expected facts."""

    eval_path = os.path.join(ROOT, "data", "raw", "policy_eval.csv")
    output_path = os.path.join(ROOT, "outputs", "rag_grounding_eval.csv")

    evaluation = pd.read_csv(eval_path)
    grounded_correct = 0
    ungrounded_correct = 0
    fallback_correct = 0
    answerable_count = 0
    unanswerable_count = 0
    rows = []

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_fact = row["expected_fact"]
        answerable = pd.notna(row["expected_file"])

        # Grounded answer: retrieve context and apply the confidence threshold.
        mock_llm.reset()
        grounded_answer = answer_policy_question(collection, question)

        # Ungrounded answer: deliberately omit policy context and grounding rules.
        mock_llm.reset()
        ungrounded_answer = call_llm([
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {
                "role": "user",
                "content": question
            }
        ])

        if answerable:
            answerable_count += 1
            grounded_match = str(expected_fact).lower() in grounded_answer.lower()
            ungrounded_match = str(expected_fact).lower() in ungrounded_answer.lower()

            grounded_correct += int(grounded_match)
            ungrounded_correct += int(ungrounded_match)
            fallback_match = None
        else:
            unanswerable_count += 1
            grounded_match = False
            ungrounded_match = False
            fallback_match = (
                grounded_answer
                == "I don't have enough information to answer that."
            )
            fallback_correct += int(fallback_match)

        rows.append({
            "question": question,
            "expected_fact": expected_fact,
            "answerable": answerable,
            "grounded_answer": grounded_answer,
            "grounded_fact_correct": grounded_match,
            "ungrounded_answer": ungrounded_answer,
            "ungrounded_fact_correct": ungrounded_match,
            "fallback_correct": fallback_match
        })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)

    print("\n--- Grounded vs Ungrounded Evaluation ---")
    print(
        f"Grounded factual accuracy: "
        f"{grounded_correct}/{answerable_count}"
    )
    print(
        f"Ungrounded factual accuracy: "
        f"{ungrounded_correct}/{answerable_count}"
    )
    print(
        f"Correct unanswerable fallbacks: "
        f"{fallback_correct}/{unanswerable_count}"
    )
    print("Detailed results saved to:", output_path)



def evaluate_smaller_chunks():
    """Evaluate retrieval and factual answers with 200/30 chunks."""

    collection = build_policy_collection(
    chunk_size=200,
    overlap=30,
    collection_name="tata_play_policies_small"
)

    evaluation = pd.read_csv(
        os.path.join(ROOT, "data", "raw", "policy_eval.csv")
    )

    chunks, _, _ = load_policy_chunks(200, 30)

    answerable = evaluation[evaluation["expected_file"].notna()]
    top3_correct = 0
    fact_correct = 0
    rows = []

    for _, row in answerable.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = str(row["expected_fact"])

        retrieved = retrieve_policy_chunks(
            collection, question, k=3
        )

        top3_match = any(
            item["source"] == expected_file
            for item in retrieved
        )

        mock_llm.reset()
        answer = answer_policy_question(collection, question)
        fact_match = expected_fact.lower() in answer.lower()

        top3_correct += int(top3_match)
        fact_correct += int(fact_match)

        rows.append({
            "question": question,
            "expected_fact": expected_fact,
            "retrieved_top3": "; ".join(
                item["source"] for item in retrieved
            ),
            "top3_correct": top3_match,
            "grounded_answer": answer,
            "fact_correct": fact_match
        })

    output_path = os.path.join(
        ROOT, "outputs", "rag_chunk_comparison.csv"
    )

    pd.DataFrame(rows).to_csv(output_path, index=False)

    print("\n--- Smaller Chunk Evaluation (200/30) ---")
    print("Total chunks:", len(chunks))
    print(f"Top-3 retrieval: {top3_correct}/{len(answerable)}")
    print(f"Grounded factual accuracy: {fact_correct}/{len(answerable)}")
    print("Detailed results saved to:", output_path)

if __name__ == "__main__":
    collection = build_policy_collection()

    evaluate_retrieval(collection)
    evaluate_grounding(collection)
    evaluate_smaller_chunks()

    print("\n--- Policy Question Answering ---")

    question = (
        "What happens if my recharge amount is deducted "
        "but the recharge fails?"
    )

    answer = answer_policy_question(collection, question)

    print("\nCustomer Question:", question)
    print("Assistant Answer:", answer)

    question2 = "Does Tata Play provide a student discount?"

    answer2 = answer_policy_question(collection, question2)

    print("\nUnanswerable Question:", question2)
    print("Assistant Answer:", answer2)



