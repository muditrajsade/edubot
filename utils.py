import os
from PyPDF2 import PdfReader
from openai import OpenAI
from pinecone import Pinecone
from pinecone.exceptions import NotFoundException

# --- Setup ---
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pinecone_api_key = os.getenv("PINECONE_API_KEY")

# Initialize Pinecone client
pc = Pinecone(api_key=pinecone_api_key)
INDEX_NAME = "pdf-rag-chat"
index = pc.Index(INDEX_NAME)


# --- 🧹 Clear Pinecone Index ---
def clear_pinecone(namespace="default"):
    """Safely clear all vectors in the given namespace."""
    try:
        print(f"🧹 Clearing Pinecone namespace: {namespace}")
        index.delete(delete_all=True, namespace=namespace)
    except NotFoundException:
        print(f"⚠️ Namespace '{namespace}' not found — skipping delete.")
    except Exception as e:
        print(f"⚠️ Error clearing index: {e}")


# --- Extract text from PDFs ---
def extract_text_from_pdfs(uploaded_files):
    text = ""
    for file in uploaded_files:
        pdf = PdfReader(file)
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


# --- Chunking ---
def chunk_text(text, chunk_size=1000, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


# --- Embedding using OpenAI ---
def embed_texts(chunks):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=chunks
    )
    return [d.embedding for d in response.data]


# --- Store in Pinecone ---
def store_in_pinecone(chunks, embeddings, namespace="default"):
    vectors = [
        {
            "id": f"{namespace}-{i}",
            "values": emb,
            "metadata": {"text": chunk}
        }
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]
    index.upsert(vectors=vectors, namespace=namespace)


# --- Retrieve relevant context ---
def retrieve_context(query, top_k=3, namespace="default", threshold=0.35):
    """
    Retrieve top-k most relevant chunks from Pinecone based on cosine similarity.
    Returns None if no chunk is similar enough.
    """

    # Create embedding for the user's query
    query_emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding

    # Query Pinecone index for top_k similar chunks
    results = index.query(
        vector=query_emb,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace
    )

    matches = results.get("matches", [])
    if not matches:
        print("⚠️ No matches found in Pinecone.")
        return None

    # Log scores to understand retrieval behavior
    print("\n🔍 Pinecone match scores:")
    for m in matches:
        print(f" - {m['metadata'].get('source', 'unknown')[:30]}... | Score: {m['score']:.3f}")

    # If all scores below threshold, treat as irrelevant
    if all(m["score"] < threshold for m in matches):
        print("❌ All matches below similarity threshold. Ignoring context.")
        return None

    # Collect the most relevant chunks
    contexts = [m["metadata"]["text"] for m in matches]
    return "\n".join(contexts)



# --- Generate Answer from OpenAI ---
def generate_answer(query, context):
    prompt = f"""You are a helpful assistant that answers questions based on the given PDF context.
Use the context faithfully to answer.

Context:
{context}

Question: {query}
Answer:"""

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )
    return completion.choices[0].message.content.strip()
