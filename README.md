## RAG Assistant Template

This repo contains a Retrieval-Augmented Generation (RAG) assistant that answers questions with supporting context from the documents stored in `data/`. You can swap in your own files, rebuild the vector store, and immediately chat with an LLM that grounds its answers on those documents.

---

### What’s Included
- Document loader that reads every `.txt` file in `data/`, capturing both content and metadata.
- ChromaDB vector store with `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- Configurable chunking via `RecursiveCharacterTextSplitter`.
- LLM router that automatically picks the first available API provider (OpenAI → Groq → Google).
- CLI loop to ingest documents and answer arbitrary questions.

---

### Project Tree
```
rt-aaidc-project1-template/
├── data/               # Place your text docs here
├── src/
│   ├── app.py          # Document loading + RAG pipeline
│   └── vectordb.py     # Chunking, embeddings, similarity search
├── requirements.txt    # Python dependencies
└── README.md
```

---

### Setup
1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables** (create `.env` in the repo root):
   ```
   # Pick at least one provider
   OPENAI_API_KEY=...
   GROQ_API_KEY=...
   GOOGLE_API_KEY=...

   # Optional tuning
   CHUNK_SIZE=800
   CHUNK_OVERLAP=120
   CHROMA_COLLECTION_NAME=rag_documents
   OPENAI_MODEL=gpt-4o-mini
   GROQ_MODEL=llama-3.1-8b-instant
   GOOGLE_MODEL=gemini-2.0-flash
   ```

   The runtime checks for OpenAI first, then Groq, then Google.

3. **Prepare documents**
   - Drop plain-text files into `data/`.
   - Keep filenames descriptive so citations make sense.
   - Re-run the app whenever data changes to rebuild the vector store.

---

### Running the Assistant
```bash
python src/app.py
```

What happens:
1. Embedding model and vector store initialize (stored under `./chroma_db`).
2. Every `.txt` document is chunked and ingested.
3. You get an interactive prompt:
   - Ask any question.
   - View the retrieved chunks + metadata in the printed result.
   - Type `quit` to exit.

---

### How It Works
- **Chunking**: `vectordb.py` uses `RecursiveCharacterTextSplitter` with configurable sizes/overlap to preserve context while keeping chunks manageable.
- **Embeddings + Storage**: Each chunk gets an embedding via `SentenceTransformer`, then stored in a persistent ChromaDB collection along with metadata (`source`, `chunk_index`, etc.).
- **Similarity Search**: Queries are embedded and matched against Chroma; top chunks are stitched into the LLM context window.
- **Prompting**: `app.py` builds a prompt instructing the model to rely solely on provided context, cite document names, and gracefully handle missing info.

---

### Customization Ideas
- Swap in your own embedding model by setting `EMBEDDING_MODEL` or editing `VectorDB`.
- Plug in other text splitters or chunk sizes to suit longer/shorter documents.
- Replace Chroma with FAISS, Pinecone, or Qdrant by updating `VectorDB`.
- Add source highlighting or HTML output in `app.py` before printing answers.
- Build a REST or Streamlit front end on top of the existing `RAGAssistant`.

---

### Troubleshooting
- **“No valid API key found”**: ensure `.env` has one of `OPENAI_API_KEY`, `GROQ_API_KEY`, or `GOOGLE_API_KEY`.
- **`ModuleNotFoundError: python_dotenv`**: run `pip install python-dotenv` (already listed in `requirements.txt`).
- **No search results**: confirm documents aren’t empty and that the CLI run finished ingestion (`Documents added to vector database...`).
- **Need to reset the DB**: delete the `chroma_db/` directory and rerun the script.

Enjoy experimenting with the RAG pipeline!

