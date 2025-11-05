# Top-level imports and VectorBuilder methods
from typing import List, Dict, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document
from config import get_embedding_model, get_paths
from utils import get_logger, ensure_dir

logger = get_logger("vector_builder")

class VectorBuilder:
    def __init__(self, persist_dir: Optional[str] = None, collection_name: Optional[str] = None):
        paths = get_paths()
        self.persist_dir = persist_dir or paths["chroma_dir"]
        self.collection_name = collection_name or paths["collection_name"]
        ensure_dir(self.persist_dir)
        self.embeddings = get_embedding_model()
        self.store: Optional[Chroma] = None

    def get_or_create_store(self) -> Chroma:
        logger.info(f"Opening ChromaDB at {self.persist_dir}, collection={self.collection_name}")
        if self.store is None:
            self.store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_dir,
            )
        return self.store

    def _coerce_to_str(self, value) -> str:
        try:
            if isinstance(value, str):
                return value
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="ignore")
            return str(value)
        except Exception:
            return ""

    def _sanitize_text(self, text: str, max_chars: int = 8000) -> str:
        try:
            t = text.replace("\x00", " ")
            t = " ".join(t.split())
            if len(t) > max_chars:
                t = t[:max_chars]
            return t
        except Exception:
            return ""

    def _batch(self, seq, size: int = 64):
        for i in range(0, len(seq), size):
            yield seq[i : i + size]

    def add_chunks(self, chunks: List[Dict]):
        store = self.get_or_create_store()
        docs: List[str] = []
        metadatas: List[Dict] = []
        ids: List[str] = []
        skipped = 0

        for ch in chunks:
            text = self._coerce_to_str(ch.get("text", ""))
            if not text:
                skipped += 1
                continue
            sanitized = self._sanitize_text(text)
            if not sanitized.strip():
                skipped += 1
                continue
            docs.append(sanitized)
            metadatas.append(ch.get("metadata", {}))
            ids.append(ch.get("id"))

        logger.info(f"Adding {len(docs)} documents to ChromaDB (skipped {skipped})")
        BATCH = 64
        for b_docs, b_metas, b_ids in zip(self._batch(docs, BATCH), self._batch(metadatas, BATCH), self._batch(ids, BATCH)):
            try:
                store.add_texts(texts=b_docs, metadatas=b_metas, ids=b_ids)
            except Exception as e:
                logger.error(f"Batch add_texts failed: {e}. Retrying per-item.")
                for d, m, i in zip(b_docs, b_metas, b_ids):
                    try:
                        if not isinstance(d, str):
                            d = self._coerce_to_str(d)
                        if not d.strip():
                            continue
                        store.add_texts(texts=[d], metadatas=[m], ids=[i])
                    except Exception as e2:
                        logger.error(f"Failed to add id={i}: {e2}; type={type(d)}, len={len(d)}")
        # Chroma 0.4+ auto-persists; no manual persist call needed.

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        store = self.get_or_create_store()
        return store.similarity_search(query, k=k)