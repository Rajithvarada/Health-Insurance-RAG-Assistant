from pathlib import Path
import chromadb
import requests

DB_PATH = str(Path(__file__).resolve().parent.parent / "data" / "chroma_db")
COLLECTION_NAME = "insurance_policies"
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"

DISTANCE_THRESHOLD = 0.70
TOP_K = 5


def load_database():
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_collection(COLLECTION_NAME)


def retrieve_documents(collection, question):
    results = collection.query(
        query_texts=[question],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "distances", "metadatas"]
    )

    relevant_documents = []

    for document, distance, metadata in zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0]
    ):
        if distance <= DISTANCE_THRESHOLD:
            relevant_documents.append({
                "text": document,
                "distance": distance,
                "metadata": metadata
            })

    return relevant_documents


def generate_answer(question, documents):
    context = "\n\n".join(doc["text"] for doc in documents)

    prompt = f"""
You are a factual health insurance assistant.

Answer the question using ONLY the supplied context.

Rules:
1. Use only facts explicitly present in the context.
2. Do not combine unrelated policy statements.
3. Do not make assumptions about policy coverage.
4. Preserve important conditions and exceptions.
5. If the context does not answer the question, say so.
6. Keep the answer clear and concise.

Context:
{context}

Question:
{question}

Answer:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=180
    )

    response.raise_for_status()
    return response.json()["response"].strip()


def answer_question(collection, question):
    if not question.strip():
        print("Please enter a valid question.")
        return

    print("\nSearching relevant documents...")

    documents = retrieve_documents(collection, question)

    if not documents:
        print("\nNo relevant information found in the available documents.")
        return

    print(f"Relevant documents found: {len(documents)}")

    for index, document in enumerate(documents, 1):
        print(f"\nDocument {index}: {document['text'][:400]}")
        print(f"Distance: {document['distance']:.4f}")
        print("Source:", document["metadata"])

    print("\nGenerating answer using Qwen2.5 3B...")

    try:
        answer = generate_answer(question, documents)
        print("\nRAG ANSWER:")
        print(answer)

    except requests.exceptions.ConnectionError:
        print("Error: Ollama is not running.")

    except requests.exceptions.RequestException as error:
        print("Ollama request failed:", error)


def main():
    print("=" * 55)
    print("US HEALTH INSURANCE - RAG QUESTION ANSWERING SYSTEM")
    print("=" * 55)

    try:
        collection = load_database()
        print("Database connected. Documents:", collection.count())

    except Exception as error:
        print("Database error:", error)
        return

    print("\nEnter 'exit' to stop.")

    while True:
        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":
            print("RAG application stopped.")
            break

        answer_question(collection, question)


if __name__ == "__main__":
    main()



