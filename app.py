"""
RAG Semiconductor Knowledge Assistant — Streamlit App
========================================================
Same pipeline as rag_semiconductor_assistant.py (chunk -> embed -> FAISS ->
retrieve -> generate), wrapped in a chat-style Streamlit UI.

SETUP:
    pip install streamlit sentence-transformers faiss-cpu openai

    export GROQ_API_KEY="your-groq-key-here"

RUN:
    streamlit run app.py
"""

import os
import glob
import time
import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DOCS_DIR = "docs"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 3
GEN_MODEL = "openai/gpt-oss-20b"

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


# ---------------------------------------------------------------------------
# Pipeline functions (cached so they don't rerun on every Streamlit interaction)
# ---------------------------------------------------------------------------
def setup_sample_docs():
    os.makedirs(DOCS_DIR, exist_ok=True)
    if not glob.glob(os.path.join(DOCS_DIR, "*.txt")):
        for filename, content in SAMPLE_DOCS.items():
            with open(os.path.join(DOCS_DIR, filename), "w") as f:
                f.write(content)


def load_and_chunk_docs():
    chunks, metadata = [], []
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
    return chunks, metadata


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def build_index(_chunks_tuple):
    """_chunks_tuple is a tuple (hashable) so st.cache_resource can key on it."""
    chunks = list(_chunks_tuple)
    model = load_embedding_model()
    embeddings = model.encode(chunks, convert_to_numpy=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def retrieve(query, model, index, chunks, metadata, top_k=TOP_K):
    query_vec = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vec, top_k)
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        results.append({"chunk": chunks[idx], "source": metadata[idx], "distance": float(dist)})
    return results


def generate_answer(client, query, retrieved_chunks):
    context = "\n\n".join(f"[Source: {r['source']}]\n{r['chunk']}" for r in retrieved_chunks)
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
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Semiconductor RAG Assistant", page_icon="🔬", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; }
    .source-chip {
        display: inline-block;
        background-color: #1f2937;
        color: #93c5fd;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.75rem;
        margin-right: 6px;
        margin-top: 4px;
        border: 1px solid #374151;
    }
    .retrieved-box {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 10px 14px;
        margin-top: 6px;
        font-size: 0.85rem;
        color: #c9d1d9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔬 Semiconductor Knowledge Assistant")
st.caption("RAG pipeline · HuggingFace embeddings (all-MiniLM-L6-v2) · FAISS retrieval · source-grounded answers")

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Pipeline Info")
    st.markdown(
        """
        **How it works:**
        1. Docs are chunked (300 chars, 50 overlap)
        2. Chunks embedded via HuggingFace `sentence-transformers`
        3. Indexed with FAISS (`IndexFlatL2`)
        4. Your question is embedded and matched against chunks
        5. Top-3 chunks passed to the LLM as grounding context
        """
    )
    st.divider()
    api_key = st.text_input("GROQ_API_KEY", value=os.environ.get("GROQ_API_KEY", ""), type="password")
    top_k = st.slider("Chunks to retrieve (top-k)", min_value=1, max_value=5, value=TOP_K)
    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

if not api_key:
    st.warning("Enter your GROQ_API_KEY in the sidebar to start (get one free at console.groq.com/keys).")
    st.stop()

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

# --- Load pipeline (cached, runs once) ---
setup_sample_docs()
chunks, metadata = load_and_chunk_docs()
embed_model = load_embedding_model()
index = build_index(tuple(chunks))

# --- Chat state ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Render chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            chips = "".join(f'<span class="source-chip">📄 {s}</span>' for s in msg["sources"])
            st.markdown(chips, unsafe_allow_html=True)
            with st.expander("View retrieved chunks"):
                for r in msg["retrieved"]:
                    st.markdown(
                        f'<div class="retrieved-box"><b>{r["source"]}</b> (distance: {r["distance"]:.3f})<br>{r["chunk"]}</div>',
                        unsafe_allow_html=True,
                    )

# --- Chat input ---
query = st.chat_input("Ask about MOSFETs, diodes, or PCB inspection...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant chunks..."):
            retrieved = retrieve(query, embed_model, index, chunks, metadata, top_k=top_k)
            time.sleep(0.3)  # tiny pause so the retrieval step feels visible, not required

        with st.spinner("Generating grounded answer..."):
            answer = generate_answer(client, query, retrieved)

        st.markdown(answer)

        sources = sorted(set(r["source"] for r in retrieved))
        chips = "".join(f'<span class="source-chip">📄 {s}</span>' for s in sources)
        st.markdown(chips, unsafe_allow_html=True)

        with st.expander("View retrieved chunks"):
            for r in retrieved:
                st.markdown(
                    f'<div class="retrieved-box"><b>{r["source"]}</b> (distance: {r["distance"]:.3f})<br>{r["chunk"]}</div>',
                    unsafe_allow_html=True,
                )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "retrieved": retrieved}
    )

# --- Empty state hint ---
if not st.session_state.messages:
    st.info(
        "💡 Try: *'What does solder bridging mean?'*, *'What's the forward voltage of a Schottky diode?'*, "
        "or *'What's the false-positive rate of AOI?'* (out-of-scope — watch it refuse to guess)."
    )
