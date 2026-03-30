import os
import chromadb
from google import genai
from dotenv import load_dotenv

load_dotenv()

# New SDK: create a Client instead of calling genai.configure()
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ChromaDB persistent client
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="knowledge",
    metadata={"hnsw:space": "cosine"},
)


def load_documents(folder="documents"):
    """Read all .txt and .pdf files in the folder.
    Returns a list of (filename, text) tuples."""
    docs = []
    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)
        if filename.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8") as f:
                docs.append((filename, f.read()))
        elif filename.endswith(".pdf"):
            try:
                import pypdf
                reader = pypdf.PdfReader(filepath)
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
                docs.append((filename, text))
            except Exception as e:
                print(f"  [!] Could not read PDF '{filename}': {e}")
    return docs


def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks of ~chunk_size characters.
    Overlap helps preserve context across chunk boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def get_embedding(text):
    """Get a text embedding vector from Gemini using the new SDK."""
    response = gemini.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    # New SDK returns an EmbedContentResponse with an embeddings list
    return response.embeddings[0].values


def index_documents(folder="documents"):
    """Full pipeline: load → chunk → embed → store in ChromaDB."""
    print(f"Loading documents from '{folder}'...")
    documents = load_documents(folder)

    if not documents:
        print("No documents found. Add .txt or .pdf files to the documents/ folder.")
        return

    # Clear and recreate the collection so re-indexing is idempotent
    try:
        existing = collection.count()
    except Exception:
        existing = 0

    if existing > 0:
        print(f"  Clearing {existing} existing chunks from the collection...")
        chroma_client.delete_collection("knowledge")

    # Always get a fresh reference (either newly created or just recreated)
    col = chroma_client.get_or_create_collection(
        name="knowledge",
        metadata={"hnsw:space": "cosine"},
    )

    total_chunks = 0
    for filename, text in documents:
        print(f"  Indexing '{filename}'...")
        chunks = chunk_text(text)
        print(f"    → {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            chunk = chunk.strip()
            if not chunk:
                continue

            embedding = get_embedding(chunk)
            chunk_id = f"{filename}::chunk_{i}"

            col.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"source": filename, "chunk_index": i}],
            )
            total_chunks += 1

    print(f"\nDone! Indexed {len(documents)} document(s) → {total_chunks} total chunks.")


if __name__ == "__main__":
    index_documents()