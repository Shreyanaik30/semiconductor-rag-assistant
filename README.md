# Semiconductor Knowledge Assistant (RAG)

A Retrieval-Augmented Generation (RAG) pipeline that answers technical questions about semiconductor components (MOSFETs, diodes, PCB inspection) using source-grounded retrieval — the model only answers from retrieved document context, and explicitly says so when it doesn't have enough information.

## How it works

1. **Chunking** — source documents are split into overlapping text chunks
2. **Embedding** — each chunk is embedded using a HuggingFace `sentence-transformers` model (`all-MiniLM-L6-v2`), running locally
3. **Indexing** — embeddings are stored in a FAISS vector index for fast similarity search
4. **Retrieval** — a user's question is embedded and matched against the index to find the most relevant chunks
5. **Generation** — the top chunks are passed to an LLM (via Groq) as context, with an explicit instruction to answer *only* from that context

## Project structure

```
├── main.py          # CLI version — interactive Q&A in the terminal
├── app.py           # Streamlit UI version — chat-style interface
├── docs/             # Source documents (auto-created with sample docs on first run)
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Get a free Groq API key at [console.groq.com/keys](https://console.groq.com/keys), then set it in either file:

```python
GROQ_API_KEY = "your-key-here"
```

## Run

**CLI version:**
```bash
python main.py
```

**Streamlit UI:**
```bash
streamlit run app.py
```

## Example

```
Q: What does solder bridging mean?
A: Solder bridging means an unwanted solder connection between adjacent pads.
```

Ask something outside the knowledge base (e.g. "What's the price of a MOSFET?") and it will correctly respond that the context doesn't contain that information, rather than guessing — demonstrating source-grounded, hallucination-resistant behavior.

## Known limitations

- Naive fixed-length chunking (no semantic/paragraph-aware splitting)
- No re-ranking step after retrieval — raw FAISS similarity only
- No formal evaluation harness for retrieval precision/recall
- Small demo knowledge base (3 sample documents) — not tested at scale

## Tech stack

`Python` · `sentence-transformers` (HuggingFace) · `FAISS` · `Groq API` (LLM generation) · `Streamlit`
