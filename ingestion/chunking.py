from typing import Dict, List
from utils import approximate_token_count

try:
    # Hypothetical semchunk interface
    from semchunk import SemanticChunker
except Exception:
    SemanticChunker = None

DEFAULT_MAX_TOKENS = 800  # rough upper bound per chunk

class Chunker:
    def __init__(self, target_max_tokens: int = DEFAULT_MAX_TOKENS):
        self.target_max_tokens = target_max_tokens
        self._chunker = None
        if SemanticChunker is not None:
            try:
                self._chunker = SemanticChunker(target_chunk_size=self.target_max_tokens)
            except Exception:
                self._chunker = None

    def chunk(self, pages_or_docs: List[Dict]) -> List[Dict]:
        """
        Input: list of dicts {text, metadata}
        Output: list of chunks [{id, text, metadata}]
        """
        chunks: List[Dict] = []
        for entry in pages_or_docs:
            text = entry["text"]
            metadata = entry.get("metadata", {})
            if self._chunker:
                try:
                    segmented = self._chunker.segment(text)
                    for i, seg in enumerate(segmented):
                        ch = {
                            "id": f'{metadata.get("source","unknown")}::{metadata.get("page", metadata.get("chapter","0"))}::{i}',
                            "text": seg,
                            "metadata": {
                                **metadata,
                                "chunk_index": i,
                                "tokens": approximate_token_count(seg),
                            },
                        }
                        chunks.append(ch)
                    continue
                except Exception:
                    pass  # fallback below

            # Fallback: greedy split by sentences/length
            chunks.extend(self._greedy_chunk(text, metadata))
        return chunks

    def _greedy_chunk(self, text: str, metadata: Dict) -> List[Dict]:
        sentences = [s.strip() for s in text.split(". ") if s.strip()]
        current = []
        current_tokens = 0
        output = []
        chunk_idx = 0
        for s in sentences:
            tks = approximate_token_count(s)
            if current_tokens + tks > self.target_max_tokens and current:
                chunk_text = ". ".join(current)
                output.append({
                    "id": f'{metadata.get("source","unknown")}::{metadata.get("page", metadata.get("chapter","0"))}::{chunk_idx}',
                    "text": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_index": chunk_idx,
                        "tokens": approximate_token_count(chunk_text),
                    },
                })
                current = [s]
                current_tokens = tks
                chunk_idx += 1
            else:
                current.append(s)
                current_tokens += tks
        if current:
            chunk_text = ". ".join(current)
            output.append({
                "id": f'{metadata.get("source","unknown")}::{metadata.get("page", metadata.get("chapter","0"))}::{chunk_idx}',
                "text": chunk_text,
                "metadata": {
                    **metadata,
                    "chunk_index": chunk_idx,
                    "tokens": approximate_token_count(chunk_text),
                },
            })
        return output