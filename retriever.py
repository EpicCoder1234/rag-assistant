import os
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# New SDK: create a Client instead of calling genai.configure()
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Connect to the same persistent ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="knowledge",
    metadata={"hnsw:space": "cosine"},
)

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "provided context excerpts. If the context doesn't contain enough information "
    "to answer, say so honestly. Do not make things up."
)


def get_query_embedding(text):
    """Embed a user query for retrieval."""
    response = gemini.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    # New SDK: embeddings is a list of ContentEmbedding objects
    return response.embeddings[0].values


def retrieve_context(query, top_k=5):
    """Find the top-k most semantically similar chunks to the query."""
    if collection.count() == 0:
        return []

    query_embedding = get_query_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "score": 1 - dist,  # cosine similarity (higher = more relevant)
        })
    return chunks


def build_prompt(query, chunks):
    """Combine retrieved chunks and the user question into a grounded prompt."""
    if not chunks:
        return f"No relevant context found in documents.\n\nUser question: {query}"

    context_block = "\n\n---\n\n".join(
        f"[Source: {c['source']} | Relevance: {c['score']:.2f}]\n{c['text']}"
        for c in chunks
    )
    return (
        f"Context from your documents:\n\n{context_block}\n\n"
        f"---\n\nUser question: {query}"
    )


def ask(query, chat):
    """Run a single RAG query using the provided chat session."""
    chunks = retrieve_context(query)
    prompt = build_prompt(query, chunks)
    response = chat.send_message(prompt)
    return response.text, chunks


def main():
    """Interactive CLI loop."""
    print("=" * 60)
    print("  RAG Assistant (powered by Gemini)")
    print("  Type 'quit' to exit, 'sources' to see last sources")
    print("=" * 60)

    if collection.count() == 0:
        print("\n[WARNING] No documents indexed yet.")
        print("Run: python indexer.py  — then restart this assistant.\n")

    # Create a single chat session for multi-turn conversation
    # New SDK: client.chats.create() with config for system instruction
    chat = gemini.chats.create(
        model="gemini-2.0-flash",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )

    last_chunks = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input.lower() == "sources":
            if last_chunks:
                print("\nSources used in last answer:")
                for c in last_chunks:
                    print(f"  • {c['source']}  (relevance: {c['score']:.2f})")
            else:
                print("No sources from last query yet.")
            continue

        answer, last_chunks = ask(user_input, chat)
        print(f"\nAssistant: {answer}")


if __name__ == "__main__":
    main()
