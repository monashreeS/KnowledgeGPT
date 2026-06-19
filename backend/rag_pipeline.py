"""
rag_pipeline.py
RAG pipeline — handles document ingestion and question answering.

"""

import os
import shutil
from pathlib import Path
from dotenv import load_dotenv

import chromadb
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

load_dotenv()

# ── Configuration from .env ────────────────────────────────────
OLLAMA_MODEL  = os.getenv("OLLAMA_MODEL",      "llama3.1")
OLLAMA_URL    = os.getenv("OLLAMA_BASE_URL",   "http://localhost:11434")
OLLAMA_TIMEOUT= float(os.getenv("OLLAMA_TIMEOUT", "120.0"))
EMBED_MODEL   = os.getenv("EMBED_MODEL",       "BAAI/bge-small-en-v1.5")
CHROMA_PATH   = os.getenv("CHROMA_PATH",       "./chroma_db")
COLLECTION    = os.getenv("CHROMA_COLLECTION", "college_docs")
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",    "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K         = int(os.getenv("TOP_K",         "3"))
UPLOAD_DIR    = "./uploads"
# ───────────────────────────────────────────────────────────────


class RAGPipeline:

    def __init__(self):
        print("Initialising RAG Pipeline...")

        # ── FIX 1: Correct embedding model name ───────────────
        print(f"  Loading embedding model: {EMBED_MODEL}")
        self.embed_model = HuggingFaceEmbedding(
            model_name=EMBED_MODEL      # was "sentence-transformers/all-MiniLM-L6-v2"
        )

        # ── FIX 2: Correct Ollama model name ──────────────────
        print(f"  Connecting to Ollama: {OLLAMA_MODEL}")
        self.llm = Ollama(
            model=OLLAMA_MODEL,         # was "llama3" — does not exist
            base_url=OLLAMA_URL,
            request_timeout=OLLAMA_TIMEOUT,
            context_window=8192,
        )

        # Wire into LlamaIndex global settings
        Settings.embed_model = self.embed_model
        Settings.llm         = self.llm
        Settings.text_splitter = SentenceSplitter(   #  explicit chunking
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        # ── ChromaDB — persistent client (data survives restarts)
        print(f"  Connecting to ChromaDB at: {CHROMA_PATH}")
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection    = self.chroma_client.get_or_create_collection(
            name=COLLECTION
        )
        self.vector_store  = ChromaVectorStore(
            chroma_collection=self.collection
        )
        self.storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store
        )

        # Load existing index if ChromaDB already has documents
        self.index = self._load_existing_index()
        print("  RAG Pipeline ready.")

    # ── Load existing index from ChromaDB ─────────────────────
    def _load_existing_index(self):
        if self.collection.count() > 0:
            print(f"  Found {self.collection.count()} existing chunks in ChromaDB.")
            return VectorStoreIndex.from_vector_store(
                self.vector_store,
                embed_model=self.embed_model,
            )
        return None

    # ── Ingest a single PDF ────────────────────────────────────
    def ingest_pdf(self, file_path: str) -> int:
        """
        Ingests a PDF into ChromaDB.
        Returns the number of chunks created.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        print(f"  Ingesting: {file_path.name}")

        # FIX 3: Never delete temp_dir — just load the single file directly
        documents = SimpleDirectoryReader(
            input_files=[str(file_path)]
        ).load_data()

        # Add source metadata to every document
        for doc in documents:
            doc.metadata["file_name"]  = file_path.name
            doc.metadata["source"]     = str(file_path)

        # Chunk the documents
        splitter = SentenceSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        nodes = splitter.get_nodes_from_documents(documents)
        print(f"  Created {len(nodes)} chunks from {file_path.name}")

        # FIX 4: Insert into existing index instead of overwriting
        if self.index is None:
            self.index = VectorStoreIndex(
                nodes,
                storage_context=self.storage_context,
                embed_model=self.embed_model,
            )
        else:
            for node in nodes:
                self.index.insert(node)

        print(f"  Stored {len(nodes)} chunks in ChromaDB.")
        return len(nodes)

    # ── Query the indexed documents ────────────────────────────
    def query(self, question: str) -> dict:
        """
        Retrieves relevant chunks and generates an answer using LLaMA 3.1.
        Returns answer text and source file names.
        """
        if self.index is None:
            return {
                "answer" : "No documents have been uploaded yet. Please upload a PDF first.",
                "sources": [],
            }

        query_engine = self.index.as_query_engine(
            llm=self.llm,
            similarity_top_k=TOP_K,
            streaming=False,
        )

        response = query_engine.query(question)

        # Extract unique source file names from retrieved chunks
        sources = list({
            node.metadata.get("file_name", "Unknown")
            for node in response.source_nodes
        })

        return {
            "answer" : str(response),
            "sources": sources,
        }

    # ── Stats ──────────────────────────────────────────────────
    def get_stats(self) -> dict:
        return {
            "total_chunks": self.collection.count(),
            "collection"  : COLLECTION,
            "chroma_path" : CHROMA_PATH,
            "ollama_model": OLLAMA_MODEL,
            "embed_model" : EMBED_MODEL,
        }

    # ── Reset (clear all indexed documents) ───────────────────
    def reset(self):
        self.chroma_client.delete_collection(COLLECTION)
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION
        )
        self.vector_store = ChromaVectorStore(
            chroma_collection=self.collection
        )
        self.storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store
        )
        self.index = None
        print("  ChromaDB index cleared.")
