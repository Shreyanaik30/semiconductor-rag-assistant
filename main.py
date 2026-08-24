"""
RAG-Based Semiconductor Knowledge Assistant — Starter Code
=============================================================
Pipeline: documents -> chunk -> embed (HuggingFace) -> index (FAISS)
          -> query -> retrieve top-k chunks -> LLM generates grounded answer

SETUP (run once):
    pip install sentence-transformers faiss-cpu langchain-openai openai

You need a Groq API key for the generation step (free tier, embeddings run
locally so no API needed for those). Get one at https://console.groq.com/keys
    export GROQ_API_KEY="your-key-here"

HOW TO USE:
    1. Put a few .txt files with semiconductor content in ./docs/
       (I've included 3 sample docs below that get auto-created if the folder
       is empty — datasheet-style facts about MOSFETs, diodes, etc.)
    2. Run: python rag_semiconductor_assistant.py
    3. Ask questions interactively — it'll retrieve relevant chunks and
       answer using only those chunks (source-grounded).
"""

import os
import glob
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI

DOCS_DIR = "docs"
CHUNK_SIZE = 300      # characters per chunk (keep small for a quick demo)
CHUNK_OVERLAP = 50
TOP_K = 3             # how many chunks to retrieve per query

# Using Groq's free tier (OpenAI-SDK-compatible) instead of OpenAI directly.
# Get a free API key at https://console.groq.com/keys
client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
#GEN_MODEL = "llama-3.1-8b-instant"  # fast, free-tier Groq model
GEN_MODEL = "openai/gpt-oss-20b"


# ---------------------------------------------------------------------------
# 1. Sample docs (auto-created if docs/ is empty, so you can run immediately)
# ---------------------------------------------------------------------------
SAMPLE_DOCS = {
    "mosfet.txt": """A MOSFET (Metal-Oxide-Semiconductor Field-Effect Transistor) is a type of
transistor used for switching and amplifying electronic signals. It has three
terminals: gate, source, and drain. The gate voltage controls current flow
between source and drain. N-channel MOSFETs conduct when gate voltage is
positive relative to the source. Power MOSFETs are commonly used in switching
power supplies due to their fast switching speed and low on-resistance (RDS-on).
Key failure modes include gate oxide breakdown from electrostatic discharge (ESD)
and thermal runaway from excessive power dissipation.""",

    "diode.txt": """A diode is a two-terminal semiconductor device that allows current to flow
in only one direction, from anode to cathode. The forward voltage drop for a
standard silicon diode is typically 0.6-0.7V. Zener diodes are designed to
operate in reverse breakdown to provide voltage regulation. Schottky diodes
have a lower forward voltage drop (0.2-0.3V) and faster switching speed than
standard silicon diodes, making them useful in high-frequency rectification
and power efficiency applications. Diodes can fail as either a short circuit
(most common failure mode) or an open circuit.""",

    "pcb_inspection.txt": """Automated optical inspection (AOI) is used in PCB manufacturing to detect
defects such as solder bridges, missing components, misaligned components,
and insufficient solder. Common defect categories include: tombstoning (a
component lifting on one end during reflow soldering), solder bridging
(unwanted solder connection between adjacent pads), and cold solder joints
(dull, cracked appearance indicating a weak mechanical/electrical connection).
Vision-based inspection systems typically flag anomalies by comparing captured
images against a golden reference board or using trained defect-detection
models.""",
}


def setup_sample_docs():
    os.makedirs(DOCS_DIR, exist_ok=True)
    existing = glob.glob(os.path.join(DOCS_DIR, "*.txt"))
    if existing:
        print(f"[setup] Found {len(existing)} existing doc(s) in {DOCS_DIR}/, using those.")
        return
    for filename, content in SAMPLE_DOCS.items():
        with open(os.path.join(DOCS_DIR, filename), "w") as f:
            f.write(content)
    print(f"[setup] Created {len(SAMPLE_DOCS)} sample docs in {DOCS_DIR}/")


# ---------------------------------------------------------------------------
# 2. Chunking
# ---------------------------------------------------------------------------
def load_and_chunk_docs():
    chunks = []
    metadata = []  # tracks which source file each chunk came from

    for filepath in glob.glob(os.path.join(DOCS_DIR, "*.txt")):
        with open(filepath, "r") as f:
            text = f.read()

        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
                metadata.append(os.path.basename(filepath))
            start += CHUNK_SIZE - CHUNK_OVERLAP

    print(f"[chunking] Created {len(chunks)} chunks from {len(set(metadata))} document(s)")
    return chunks, metadata


# ---------------------------------------------------------------------------
# 3. Embedding + FAISS index
# ---------------------------------------------------------------------------
def build_index(chunks):
    print("[embedding] Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast, runs on CPU

    print(f"[embedding] Encoding {len(chunks)} chunks...")
    embeddings = model.encode(chunks, convert_to_numpy=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)  # simple exact search, fine for small demos
    index.add(embeddings)

    print(f"[index] FAISS index built with {index.ntotal} vectors (dim={dimension})")
    return model, index


# ---------------------------------------------------------------------------
# 4. Retrieval
# ---------------------------------------------------------------------------
def retrieve(query, model, index, chunks, metadata, top_k=TOP_K):
    query_vec = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vec, top_k)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        results.append({
            "chunk": chunks[idx],
            "source": metadata[idx],
            "distance": float(dist),
        })
    return results


# ---------------------------------------------------------------------------
# 5. Generation (grounded on retrieved chunks)
# ---------------------------------------------------------------------------
def generate_answer(query, retrieved_chunks):
    context = "\n\n".join(
        f"[Source: {r['source']}]\n{r['chunk']}" for r in retrieved_chunks
    )

    prompt = f"""Answer the question using ONLY the context below. If the context
doesn't contain enough information to answer, say so explicitly — do not use
outside knowledge.

Context:
{context}

Question: {query}

Answer:"""

    response = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# 6. Interactive loop
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    setup_sample_docs()
    chunks, metadata = load_and_chunk_docs()
    model, index = build_index(chunks)

    print("\n" + "=" * 60)
    print("RAG Semiconductor Assistant ready. Ask a question (or 'quit').")
    print("Try: 'What causes tombstoning?' or 'What's the forward voltage of a Schottky diode?'")
    print("=" * 60 + "\n")

    while True:
        query = input("Q: ").strip()
        if query.lower() in ("quit", "exit", ""):
            break

        retrieved = retrieve(query, model, index, chunks, metadata)

        print("\n[Retrieved chunks:]")
        for r in retrieved:
            print(f"  - ({r['source']}, dist={r['distance']:.3f}) {r['chunk'][:80]}...")

        answer = generate_answer(query, retrieved)
        print(f"\nA: {answer}\n")
        print("-" * 60 + "\n")