import os
from typing import List, Optional
from src.rag.document_store import Document

try:
    from langchain_community.embeddings import OpenAIEmbeddings
    from langchain_community.vectorstores import Chroma
    from openai import OpenAI
except ImportError:
    # Fallbacks for import errors if dependencies aren't installed yet
    OpenAIEmbeddings = None
    Chroma = None
    OpenAI = None

class RAGPipeline:
    """
    Orchestrates the Retrieval-Augmented Generation (RAG) flow:
    1. Embeds documents into a vector store.
    2. Retrieves relevant context for a query.
    3. Generates an answer using an LLM.
    """

    def __init__(self, embedding_model_name: str = "text-embedding-3-small") -> None:
        """
        Initialize the RAG pipeline with embeddings and vector store.
        
        Args:
            embedding_model_name: Name of the OpenAI embedding model to use.
        """
        if OpenAIEmbeddings is None:
            raise ImportError("LangChain or OpenAI dependencies missing.")

        # Ensure API key is set
        if not os.getenv("OPENAI_API_KEY"):
            print("Warning: OPENAI_API_KEY not found in environment variables.")

        self.embedding_model_name = embedding_model_name
        self.embeddings = OpenAIEmbeddings(model=embedding_model_name)
        self.vector_store: Optional[Chroma] = None
        self.client = OpenAI() # Uses env var OPENAI_API_KEY by default

        # TODO: Support other embedding backends (e.g., HuggingFace) in the future.

    def build_vector_store(self, documents: List[Document]) -> None:
        """
        Ingest documents into the Chroma vector store.

        Args:
            documents: List of chunked Document objects.
        """
        if not documents:
            print("No documents provided to build vector store.")
            return

        texts = [doc.text for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        # In-memory vector store for Phase 1. 
        # Chroma.from_texts handles batching automatically when using OpenAIEmbeddings
        # but the chunk limit in UI ensures we don't overload regardless.
        # TODO: Persist to disk for production usage.
        self.vector_store = Chroma.from_texts(
            texts=texts, 
            embedding=self.embeddings, 
            metadatas=metadatas
        )
        print(f"Vector store built with {len(documents)} chunks.")

    def answer_question(
        self, 
        question: str, 
        ticker: Optional[str] = None,
        k: int = 4
    ) -> str:
        """
        Answer a user question using RAG, optionally focusing on a specific ticker.

        Args:
            question: The user's query.
            ticker: Optional ticker symbol to prioritize (e.g., "AAPL").
            k: Number of context chunks to retrieve.

        Returns:
            Generated answer string.
        """
        if not self.vector_store:
            return "No documents have been indexed yet. Please index documents before asking questions."

        try:
            # 1. Retrieve a slightly larger pool of docs, then filter in Python
            #    to avoid Chroma/metadata filter edge cases.
            pool_size = k * 3
            raw_docs = self.vector_store.similarity_search(question, k=pool_size)

            docs = raw_docs
            ticker_upper = None
            if ticker:
                ticker_upper = ticker.upper()
                filtered = [
                    d for d in raw_docs
                    if str(d.metadata.get("ticker", "")).upper() == ticker_upper
                ]
                if filtered:
                    docs = filtered[:k]
                else:
                    # No docs matched the ticker – keep a helpful message but still answer
                    # using the generic context rather than returning nothing.
                    # You can also early-return here if you prefer.
                    warning = (
                        f"No documents found specifically for ticker '{ticker_upper}'. "
                        "Answering using all available documents.\n\n"
                    )
                # If filtered is empty, docs stays as raw_docs

            # If ticker was provided and absolutely NOTHING was retrieved at all
            if not raw_docs:
                return (
                    f"No documents found in the vector store for your query. "
                    f"Please ensure reports are indexed correctly."
                )

            # Limit to top-k docs for the final context
            docs = docs[:k]

            # 2. Format context
            context_chunks = []
            for i, d in enumerate(docs):
                meta_ticker = d.metadata.get("ticker", "UNKNOWN")
                meta_year = d.metadata.get("year", "UNKNOWN")
                context_chunks.append(
                    f"[Chunk {i+1} | {meta_ticker} {meta_year}]:\n{d.page_content}"
                )
            context_text = "\n\n".join(context_chunks)

            # Optional warning prefix if ticker filter missed
            prefix = ""
            if ticker and ticker_upper and any(
                str(d.metadata.get("ticker", "")).upper() != ticker_upper for d in docs
            ):
                prefix = (
                    f"Note: No chunks matched ticker '{ticker_upper}' exactly; "
                    "using the closest available context.\n\n"
                )

            print("=== RETRIEVED CONTEXT SAMPLE ===")
            print(context_text[:2000])

            # 3. Construct prompt
            prompt = (
                "You are a helpful financial analysis assistant.\n"
                "Use ONLY the provided context from official company filings to answer the question.\n"
                "If the answer is not clearly present in the context, say \"I don't know\" "
                "and DO NOT make up numbers.\n\n"
                f"{prefix}"
                "CONTEXT:\n"
                f"{context_text}\n\n"
                "QUESTION:\n"
                f"{question}\n\n"
                "ANSWER:"
            )

            # 4. Call LLM
            response = self.client.chat.completions.create(
                model="gpt-4o",  # or gpt-4o-mini
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            return f"Error generating answer: {str(e)}"


    # TODO: Add multi-turn conversation support (Memory).
    # TODO: Integration with quantitative evaluation datasets (Phase 2).
    # TODO: Better numeric consistency / hallucination checks.
