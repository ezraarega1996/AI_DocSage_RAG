import os
import uuid
from typing import List, Dict, Any, Optional

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


class VectorDB:
    """
    A simple vector database wrapper using ChromaDB with HuggingFace embeddings.
    """

    def __init__(self, collection_name: str = None, embedding_model: str = None):
        """
        Initialize the vector database.

        Args:
            collection_name: Name of the ChromaDB collection
            embedding_model: HuggingFace model name for embeddings
        """
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME", "rag_documents"
        )
        self.embedding_model_name = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path="./chroma_db")

        # Load embedding model once for reuse
        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        # Prepare a default text splitter configuration
        self.default_chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
        self.default_chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "120"))
        self.separators = ["\n\n", "\n", ". ", " "]
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.default_chunk_size,
            chunk_overlap=self.default_chunk_overlap,
            separators=self.separators,
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "RAG document collection"},
        )

        print(f"Vector database initialized with collection: {self.collection_name}")

    def chunk_text(
        self, text: str, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None
    ) -> List[str]:
        """
        Split incoming text into overlapping chunks using a RecursiveCharacterTextSplitter.

        Args:
            text: Input text to chunk
            chunk_size: Approximate number of characters per chunk (defaults to env / splitter)
            chunk_overlap: Overlap size between chunks

        Returns:
            List of text chunks
        """
        if not text:
            return []

        effective_chunk_size = chunk_size or self.default_chunk_size
        effective_chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else self.default_chunk_overlap
        )

        if (
            effective_chunk_size == self.default_chunk_size
            and effective_chunk_overlap == self.default_chunk_overlap
        ):
            splitter = self.text_splitter
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=effective_chunk_size,
                chunk_overlap=effective_chunk_overlap,
                separators=self.separators,
            )

        return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]

    def add_documents(self, documents: List) -> None:
        """
        Add documents to the vector database.

        Args:
            documents: List of documents
        """
        if not documents:
            print("No documents provided to add.")
            return

        print(f"Processing {len(documents)} documents...")

        all_chunks: List[str] = []
        all_metadatas: List[Dict[str, Any]] = []
        ids: List[str] = []

        for doc_index, doc in enumerate(documents):
            content = (doc.get("content") or "").strip()
            metadata = doc.get("metadata", {}) or {}
            if not content:
                continue

            chunks = self.chunk_text(
                content,
                chunk_size=self.default_chunk_size,
                chunk_overlap=self.default_chunk_overlap,
            )
            if not chunks:
                continue

            for chunk_index, chunk in enumerate(chunks):
                chunk_id = f"doc_{doc_index}_chunk_{chunk_index}_{uuid.uuid4().hex[:8]}"
                chunk_metadata = {
                    **metadata,
                    "chunk_index": chunk_index,
                }
                all_chunks.append(chunk)
                all_metadatas.append(chunk_metadata)
                ids.append(chunk_id)

        if not all_chunks:
            print("No chunks generated from the provided documents.")
            return

        embeddings = self.embedding_model.encode(all_chunks, convert_to_numpy=True).tolist()

        self.collection.add(
            ids=ids,
            documents=all_chunks,
            metadatas=all_metadatas,
            embeddings=embeddings,
        )

        print(f"Documents added to vector database: {len(all_chunks)} chunks stored.")

    def search(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Search for similar documents in the vector database.

        Args:
            query: Search query
            n_results: Number of results to return

        Returns:
            Dictionary containing search results with keys: 'documents', 'metadatas', 'distances', 'ids'
        """
        if not query:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

        if getattr(self.collection, "count", None) and self.collection.count() == 0:
            print("Vector store is empty. Please add documents before searching.")
            return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

        query_embedding = (
            self.embedding_model.encode([query], convert_to_numpy=True)[0].tolist()
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )

        # Ensure the expected keys exist
        for key in ["documents", "metadatas", "distances", "ids"]:
            results.setdefault(key, [[]])

        return results

