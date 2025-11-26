import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from vectordb import VectorDB
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from pathlib import Path
import json
from textwrap import dedent

# Load environment variables
load_dotenv()


def load_documents() -> List[Dict[str, Any]]:
    """
    Load documents for demonstration.

    Returns:
        List of sample documents
    """
    documents: List[Dict[str, Any]] = []
    data_dir = Path(__file__).resolve().parent.parent / "data"

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found at {data_dir}")

    supported_ext = {".txt"}

    for file_path in sorted(data_dir.iterdir()):
        if file_path.suffix.lower() not in supported_ext or not file_path.is_file():
            continue

        try:
            content = file_path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="utf-8", errors="ignore").strip()

        if not content:
            continue

        documents.append(
            {
                "content": content,
                "metadata": {
                    "source": file_path.name,
                    "path": str(file_path),
                },
            }
        )

    return documents


class RAGAssistant:
    """
    A simple RAG-based AI assistant using ChromaDB and multiple LLM providers.
    Supports OpenAI, Groq, and Google Gemini APIs.
    """

    def __init__(self):
        """Initialize the RAG assistant."""
        # Initialize LLM - check for available API keys in order of preference
        self.llm = self._initialize_llm()
        if not self.llm:
            raise ValueError(
                "No valid API key found. Please set one of: "
                "OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in your .env file"
            )

        # Initialize vector database
        self.vector_db = VectorDB()

        template = dedent(
            """
            You are an AI research assistant tasked with answering questions using the context that follows.
            Only rely on the provided context. If the answer is not explicitly contained in the context, reply
            that the information is unavailable. Cite document names when helpful.

            Context:
            {context}

            Question: {question}
            Helpful answer:
            """
        ).strip()

        self.prompt_template = ChatPromptTemplate.from_template(template)

        # Create the chain
        self.chain = self.prompt_template | self.llm | StrOutputParser()

        print("RAG Assistant initialized successfully")

    def _initialize_llm(self):
        """
        Initialize the LLM by checking for available API keys.
        Tries OpenAI, Groq, and Google Gemini in that order.
        """
        # Check for OpenAI API key
        if os.getenv("OPENAI_API_KEY"):
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            print(f"Using OpenAI model: {model_name}")
            return ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"), model=model_name, temperature=0.0
            )

        elif os.getenv("GROQ_API_KEY"):
            model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            print(f"Using Groq model: {model_name}")
            return ChatGroq(
                api_key=os.getenv("GROQ_API_KEY"), model=model_name, temperature=0.0
            )

        elif os.getenv("GOOGLE_API_KEY"):
            model_name = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")
            print(f"Using Google Gemini model: {model_name}")
            return ChatGoogleGenerativeAI(
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                model=model_name,
                temperature=0.0,
            )

        else:
            raise ValueError(
                "No valid API key found. Please set one of: OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in your .env file"
            )

    def add_documents(self, documents: List) -> None:
        """
        Add documents to the knowledge base.

        Args:
            documents: List of documents
        """
        self.vector_db.add_documents(documents)

    def _build_context(self, search_results: Dict[str, Any]) -> str:
        """Create a context string from vector search results."""
        documents = search_results.get("documents", [[]])
        metadatas = search_results.get("metadatas", [[]])

        if not documents or not documents[0]:
            return ""

        context_chunks = []
        for chunk, metadata in zip(documents[0], metadatas[0]):
            source = metadata.get("source") if isinstance(metadata, dict) else None
            header = f"[Source: {source}]" if source else ""
            context_chunks.append(f"{header}\n{chunk}".strip())

        return "\n\n".join(context_chunks)

    def query(self, question: str, n_results: int = 3) -> Dict[str, Any]:
        """
        Query the RAG assistant and return structured results.
        """
        search_results = self.vector_db.search(question, n_results=n_results)
        context = self._build_context(search_results)

        if not context:
            answer = (
                "I could not find any relevant context in the knowledge base for that question."
            )
        else:
            answer = self.chain.invoke({"context": context, "question": question})

        return {
            "answer": answer,
            "context": context,
            "source_documents": search_results.get("documents", [[]])[0],
            "metadatas": search_results.get("metadatas", [[]])[0],
        }

    def invoke(self, input: str, n_results: int = 3) -> str:
        """
        Query the RAG assistant.

        Args:
            input: User's input
            n_results: Number of relevant chunks to retrieve

        Returns:
            Dictionary containing the answer and retrieved context
        """
        return self.query(input, n_results=n_results)["answer"]

def main():
    """Main function to demonstrate the RAG assistant."""
    try:
        # Initialize the RAG assistant
        print("Initializing RAG Assistant...")
        assistant = RAGAssistant()

        # Load sample documents
        print("\nLoading documents...")
        sample_docs = load_documents()
        print(f"Loaded {len(sample_docs)} sample documents")

        assistant.add_documents(sample_docs)

        done = False

        while not done:
            question = input("Enter a question or 'quit' to exit: ")
            if question.lower() == "quit":
                done = True
            else:
                result = assistant.query(question)
                print(result)

    except Exception as e:
        print(f"Error running RAG assistant: {e}")
        print("Make sure you have set up your .env file with at least one API key:")
        print("- OPENAI_API_KEY (OpenAI GPT models)")
        print("- GROQ_API_KEY (Groq Llama models)")
        print("- GOOGLE_API_KEY (Google Gemini models)")


if __name__ == "__main__":
    main()
