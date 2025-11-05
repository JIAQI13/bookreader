from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field

class AgentState(BaseModel):
    user_query: str = Field(default="")
    plan: Optional[Dict[str, Any]] = None  # e.g., {"use_vector": True, "use_graph": True, "entities": [...]}
    vector_docs: List[Dict] = Field(default_factory=list)  # [{page_text, metadata}]
    graph_context: List[Dict] = Field(default_factory=list)  # neighborhood or simple results
    final_answer: Optional[str] = None
    # NEW: retrieval mode ("auto", "both", "vector-only", "graph-only")
    retrieval_mode: str = Field(default="auto")

    def merge(self, other: "AgentState") -> "AgentState":
        """
        Shallow merge for LangGraph updates.
        """
        data = self.dict()
        data.update({k: v for k, v in other.dict().items() if v is not None})
        return AgentState(**data)