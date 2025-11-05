"""
Configuration for local Hybrid Agentic-RAG system.
- LM Studio (OpenAI-compatible API) for chat and embeddings
- Neo4j Desktop (local)
- ChromaDB (persistent local)
"""
import os
from typing import Optional

from langchain_openai import ChatOpenAI  # keep Chat for agent
from neo4j import GraphDatabase
from openai import OpenAI  # new: direct client for embeddings

# LLM / Embeddings (LM Studio)
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_API_KEY = os.getenv("LMSTUDIO_API_KEY", "lm-studio")

# Models
LLM_MODEL = os.getenv("LLM_MODEL", "gemma-3-27b-instruct")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding-8b")

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j")  # set via env for safety

# ChromaDB
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", os.path.abspath("./chroma_db"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "books")

class LMStudioEmbeddings:
    """
    Minimal adapter providing embed_documents and embed_query using LM Studio's
    OpenAI-compatible embeddings endpoint. Sends one request per text with
    input as a single string to avoid array handling issues.
    """
    def __init__(self, base_url: str, api_key: str, model: str, max_chars: int = 8000):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.max_chars = max_chars

    def _coerce(self, value) -> str:
        try:
            if isinstance(value, str):
                return value
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="ignore")
            return str(value)
        except Exception:
            return ""

    def _sanitize(self, text: str) -> str:
        try:
            t = text.replace("\x00", " ")
            t = " ".join(t.split())
            if len(t) > self.max_chars:
                t = t[:self.max_chars]
            return t
        except Exception:
            return ""

    def embed_documents(self, texts):
        vectors = []
        for t in texts:
            s = self._sanitize(self._coerce(t))
            if not s.strip():
                # Return a zero vector placeholder to maintain alignment
                # LM Studio typically returns 1536 dims for OpenAI-like models; we try/except on real call.
                # If empty, we attempt a tiny placeholder by embedding a space.
                s = " "
            resp = self.client.embeddings.create(model=self.model, input=s)
            vectors.append(resp.data[0].embedding)
        return vectors

    def embed_query(self, text: str):
        s = self._sanitize(self._coerce(text))
        if not s.strip():
            s = " "
        resp = self.client.embeddings.create(model=self.model, input=s)
        return resp.data[0].embedding

def get_chat_model(temperature: float = 0.2) -> ChatOpenAI:
    """
    Returns a LangChain ChatOpenAI client that points to LM Studio locally.
    """
    return ChatOpenAI(
        base_url=LMSTUDIO_BASE_URL,
        api_key=LMSTUDIO_API_KEY,
        model=LLM_MODEL,
        temperature=temperature,
    )

def get_embedding_model():
    """
    Returns an embeddings adapter configured for LM Studio.
    Uses per-text requests with string 'input' to maximize compatibility.
    """
    return LMStudioEmbeddings(
        base_url=LMSTUDIO_BASE_URL,
        api_key=LMSTUDIO_API_KEY,
        model=EMBED_MODEL,
    )

def get_neo4j_driver():
    """
    Returns a Neo4j driver connected to the local desktop instance.
    """
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def get_paths():
    """
    Useful paths used by the project.
    """
    return {
        "chroma_dir": CHROMA_PERSIST_DIR,
        "collection_name": CHROMA_COLLECTION_NAME,
    }