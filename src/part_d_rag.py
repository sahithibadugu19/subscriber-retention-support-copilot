
"""RAG policy assistant: load and chunk policy documents."""

import os
import glob
import chromadb
import pandas as pd
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm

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

def load_policy_chunks():
    """Load policy text files and split them into chunks."""
    all_chunks = []
    all_metadata = []
    all_ids = []

    files = glob.glob(os.path.join(POLICY_DIR, "*.txt"))

    for file_path in sorted(files):
        filename = os.path.basename(file_path)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(text)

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

def build_policy_collection():
    """Create an in-memory ChromaDB collection for policy chunks."""
    chunks, metadata, ids = load_policy_chunks()

    client = chromadb.Client()

    embedding_function = DefaultEmbeddingFunction()

    collection = client.create_collection(
        name="tata_play_policies",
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

    # Retrieve the three most relevant policy chunks
    retrieved_chunks = retrieve_policy_chunks(collection, question, k=3)
        # Check whether retrieved information is relevant enough
    if not retrieved_chunks or max(
        chunk["similarity"] for chunk in retrieved_chunks
    ) < 0.35:
        return "I couldn't find this information in the available policies."
    print("\nRetrieved Policy Chunks:")

    for chunk in retrieved_chunks:
        print(
            "Source:", chunk["source"],
            "| Similarity:", round(chunk["similarity"], 3)
        )

    # Combine retrieved policy information into one context
    context = "\n\n".join(
        chunk["text"] for chunk in retrieved_chunks
    )

    # Prepare the prompt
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
                f"CONTEXT:\n{context}\n"
                f"QUESTION:\n{question}"
                
            )
        }
    ]

    # Generate the answer using the LLM
    answer = call_llm(messages)

    return answer
def evaluate_retrieval(collection):
    """Evaluate policy retrieval using the 16 evaluation questions."""
    eval_path = os.path.join(ROOT, "data", "raw", "policy_eval.csv")
    evaluation = pd.read_csv(eval_path)

    top1_correct = 0
    top3_correct = 0
        # Load policy chunks for keyword search
    chunks, metadata, _ = load_policy_chunks()

    keyword_top3_correct = 0
    answerable_count = 0
    unanswerable_count = 0

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        results = retrieve_policy_chunks(collection, question, k=3)

        keyword_results = keyword_search(question, chunks, metadata, k=3)
        if pd.isna(expected_file):
            unanswerable_count += 1
            continue

        answerable_count += 1

        if results[0]["source"] == expected_file:
            top1_correct += 1

        if any(result["source"] == expected_file for result in results):
            top3_correct += 1
        if any(result["source"] == expected_file for result in keyword_results):
            keyword_top3_correct += 1  

    print("\n--- Retrieval Evaluation ---")
    print("Total questions:", len(evaluation))
    print("Answerable questions:", answerable_count)
    print("Unanswerable questions:", unanswerable_count)

    print(
        f"Top-1 accuracy: {top1_correct}/{answerable_count} "
        f"({top1_correct / answerable_count * 100:.2f}%)"
    )

    print(
        f"Top-3 accuracy: {top3_correct}/{answerable_count} "
        f"({top3_correct / answerable_count * 100:.2f}%)"
    )
    print(
        f"Keyword Search Top-3 accuracy: "
        f"{keyword_top3_correct}/{answerable_count} "
        f"({keyword_top3_correct / answerable_count * 100:.2f}%)"
    )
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

if __name__ == "__main__":
    collection = build_policy_collection()

    evaluate_retrieval(collection)

    print("\n--- Policy Question Answering ---")

    question = "What happens if my recharge amount is deducted but the recharge fails?"

    answer = answer_policy_question(collection, question)

    print("\nCustomer Question:", question)
    print("Assistant Answer:", answer)
    question2 = "Does Tata Play provide a student discount?"

    answer2 = answer_policy_question(collection, question2)

    print("\nUnanswerable Question:", question2)
    print("Assistant Answer:", answer2)