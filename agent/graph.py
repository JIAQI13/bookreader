from typing import Dict, Any, List
from langgraph.graph import StateGraph, END, START
from agent.state import AgentState
from config import get_chat_model
from pipelines.vector_builder import VectorBuilder
from pipelines.graph_builder import GraphBuilder
from utils import get_logger
from utils import approximate_token_count  # local import to avoid top-level changes

logger = get_logger("agent_graph")

def _llm_plan(query: str) -> Dict[str, Any]:
    """
    Ask the LLM for a lightweight plan on whether to use vector search, graph search, and extract entities.
    """
    llm = get_chat_model(temperature=0.0)
    prompt = (
        "You are an analysis planner. Given a literary analysis query, decide:\n"
        "- Should we use semantic vector retrieval? (true/false)\n"
        "- Should we use graph neighborhood of entities? (true/false)\n"
        "- Extract entities/themes/characters as a JSON list of strings.\n"
        f"Query: {query}\n"
        "Respond strictly as JSON with keys: use_vector, use_graph, entities."
    )
    resp = llm.invoke(prompt)
    import json
    try:
        plan = json.loads(resp.content)
    except Exception:
        plan = {"use_vector": True, "use_graph": True, "entities": []}
    return plan

def node_plan(state: AgentState) -> AgentState:
    plan = _llm_plan(state.user_query)
    logger.info(f"Plan: {plan}")
    # Respect user-selected mode: override plan unless "auto"
    mode = (state.retrieval_mode or "auto").lower()
    if mode != "auto":
        override = {
            "vector-only": {"use_vector": True, "use_graph": False},
            "graph-only": {"use_vector": False, "use_graph": True},
            "both": {"use_vector": True, "use_graph": True},
        }.get(mode)
        if override:
            plan.update(override)
            logger.info(f"Mode override applied: {mode} -> {override}")
        else:
            logger.warning(f"Unknown retrieval_mode='{state.retrieval_mode}', falling back to auto.")
    # Decision logging
    logger.info(
        f"Decision - use_vector={bool(plan.get('use_vector'))}, "
        f"use_graph={bool(plan.get('use_graph'))}, "
        f"entities_count={len(plan.get('entities', []))}"
    )
    return {"plan": plan}

def node_retrieve_vector(state: AgentState) -> AgentState:
    plan = state.plan or {"use_vector": True}
    vb = VectorBuilder()
    docs = []
    if plan.get("use_vector", True):
        logger.info("Vector Retrieval: enabled")
        results = vb.similarity_search(state.user_query, k=5)
        for d in results:
            docs.append({"text": d.page_content, "metadata": d.metadata})
        logger.info(f"Vector Retrieval: retrieved {len(docs)} documents")
    else:
        logger.info("Vector Retrieval: disabled by plan")
    return {"vector_docs": docs}

def node_retrieve_graph(state: AgentState) -> AgentState:
    plan = state.plan or {"use_graph": True}
    entities = plan.get("entities", [])
    gb = GraphBuilder()
    ctx = []
    if plan.get("use_graph", True) and entities:
        logger.info(f"Graph Retrieval: enabled with entities={entities[:5]} (total {len(entities)})")
        try:
            gb.init_constraints()
        except Exception:
            pass
        ctx = gb.neighborhood_for_entities(entities, depth=1)
        logger.info(f"Graph Retrieval: returned {len(ctx)} records")
    else:
        if not plan.get("use_graph", True):
            logger.info("Graph Retrieval: disabled by plan")
        elif not entities:
            logger.info("Graph Retrieval: skipped (no entities provided)")
    try:
        gb.close()
    except Exception:
        pass
    return {"graph_context": ctx}

def node_synthesize(state: AgentState) -> AgentState:
    llm = get_chat_model(temperature=0.2)

    def _truncate(text: str, max_chars: int = 2000) -> str:
        try:
            t = text.replace("\x00", " ")
            return t[:max_chars]
        except Exception:
            return text[:max_chars]

    # Global token budget for context to avoid exceeding model window
    MAX_CONTEXT_TOKENS = 3500  # leave ~500+ tokens for instructions and answer
    context_parts = []
    used_tokens = 0

    # Add vector context under budget
    if state.vector_docs:
        header = "Vector Retrieval Context:"
        header_toks = approximate_token_count(header)
        if used_tokens + header_toks <= MAX_CONTEXT_TOKENS:
            context_parts.append(header)
            used_tokens += header_toks

            for d in state.vector_docs:
                snippet = _truncate(d.get("text", ""), 2000)
                entry = snippet
                entry_toks = approximate_token_count(entry)
                if used_tokens + entry_toks > MAX_CONTEXT_TOKENS:
                    break
                context_parts.append(entry)
                used_tokens += entry_toks

    # Add graph context under budget (compact)
    if state.graph_context:
        graph_str = _truncate(str(state.graph_context[:3]), 2000)  # cap items and length
        graph_header = "Graph Context:"
        gh_toks = approximate_token_count(graph_header)
        gs_toks = approximate_token_count(graph_str)
        if used_tokens + gh_toks + gs_toks <= MAX_CONTEXT_TOKENS:
            context_parts.append(graph_header)
            context_parts.append(graph_str)
            used_tokens += gh_toks + gs_toks

    context = "\n\n".join(context_parts) if context_parts else "No auxiliary context."

    prompt = (
        "You are a literary analysis expert agent.\n"
        "You will answer the user's query using the provided context and your reasoning.\n"
        f"Query: {state.user_query}\n\n"
        f"Context:\n{context}\n\n"
        "Provide a rigorous analytical answer, citing passages or nodes by metadata when relevant."
    )
    resp = llm.invoke(prompt)
    return {"final_answer": resp.content}

def build_agent_graph() -> StateGraph:
    g = StateGraph(AgentState)
    g.add_node("plan", node_plan)
    g.add_node("retrieve_vector", node_retrieve_vector)
    g.add_node("retrieve_graph", node_retrieve_graph)
    g.add_node("synthesize", node_synthesize)

    # Entry point: START -> plan
    g.add_edge(START, "plan")
    g.add_edge("plan", "retrieve_vector")
    g.add_edge("plan", "retrieve_graph")
    g.add_edge("retrieve_vector", "synthesize")
    g.add_edge("retrieve_graph", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()