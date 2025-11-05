import argparse
from typing import List, Dict
from utils import get_logger
from ingestion.parsers import parse_book
from ingestion.chunking import Chunker
from pipelines.vector_builder import VectorBuilder
from pipelines.graph_builder import GraphBuilder
from agent.state import AgentState
from agent.graph import build_agent_graph
from ingestion.entities import EntityExtractor


logger = get_logger("main")

def ingest_file(file_path: str):
    logger.info(f"Parsing book: {file_path}")
    docs = parse_book(file_path)
    logger.info(f"Parsed {len(docs)} page/chapter items")

    chunker = Chunker()
    chunks = chunker.chunk(docs)
    logger.info(f"Produced {len(chunks)} semantic chunks")

    # Vector DB
    vb = VectorBuilder()
    vb.add_chunks(chunks)

    # Graph DB
    gb = GraphBuilder()
    gb.init_constraints()
    source = chunks[0]["metadata"]["source"] if chunks else file_path
    gb.add_book_and_chunks(source, chunks)

    # General entity extraction and MENTIONS edges
    extractor = EntityExtractor(max_per_chunk=8)
    mentions_total = 0
    chunks_with_mentions = 0
    for ch in chunks:
        ents = extractor.extract(ch.get("text", ""))
        if ents:
            gb.add_entities_mentions(ch["id"], ents)
            mentions_total += len(ents)
            chunks_with_mentions += 1

    gb.close()
    logger.info(f"Ingestion completed. Added {mentions_total} entity mentions across {chunks_with_mentions} chunks.")

# NEW: split ingestion functions
def ingest_vector(file_path: str):
    logger.info(f"[Vector Ingestion] Parsing: {file_path}")
    docs = parse_book(file_path)
    logger.info(f"[Vector Ingestion] Parsed {len(docs)} items")
    chunker = Chunker()
    chunks = chunker.chunk(docs)
    logger.info(f"[Vector Ingestion] Produced {len(chunks)} chunks")
    vb = VectorBuilder()
    vb.add_chunks(chunks)
    logger.info("[Vector Ingestion] Completed.")

def ingest_graph(file_path: str, enable_entities: bool = True):
    logger.info(f"[Graph Ingestion] Parsing: {file_path}")
    docs = parse_book(file_path)
    logger.info(f"[Graph Ingestion] Parsed {len(docs)} items")
    chunker = Chunker()
    chunks = chunker.chunk(docs)
    logger.info(f"[Graph Ingestion] Produced {len(chunks)} chunks")
    gb = GraphBuilder()
    gb.init_constraints()
    source = chunks[0]["metadata"]["source"] if chunks else file_path
    gb.add_book_and_chunks(source, chunks)
    if enable_entities:
        logger.info("[Graph Ingestion] Extracting entities and creating MENTIONS edges.")
        extractor = EntityExtractor(max_per_chunk=8)
        mentions_total = 0
        chunks_with_mentions = 0
        for ch in chunks:
            ents = extractor.extract(ch.get("text", ""))
            if ents:
                gb.add_entities_mentions(ch["id"], ents)
                mentions_total += len(ents)
                chunks_with_mentions += 1
        logger.info(f"[Graph Ingestion] Added {mentions_total} entity mentions across {chunks_with_mentions} chunks.")
    else:
        logger.info("[Graph Ingestion] Skipped entity extraction.")
    gb.close()
    logger.info("[Graph Ingestion] Completed.")

def run_agent_interactive(mode: str = "auto"):
    graph = build_agent_graph()
    logger.info("Agent ready. Type your query (Ctrl+C to exit).")
    logger.info(f"Retrieval mode: {mode}")
    try:
        while True:
            query = input("\nQuery> ").strip()
            if not query:
                continue
            state = AgentState(user_query=query, retrieval_mode=mode)
            result = graph.invoke(state)

            # Handle both dict and AgentState
            answer = None
            if isinstance(result, dict):
                answer = result.get("final_answer")
            else:
                answer = getattr(result, "final_answer", None)

            print("\n--- Answer ---\n")
            print(answer or "No answer produced.")
    except KeyboardInterrupt:
        print("\nExiting.")

def main():
    parser = argparse.ArgumentParser(description="Hybrid Agentic-RAG System")
    # Existing both-ingestion
    parser.add_argument("--ingest", type=str, help="Path to a book file (PDF/EPUB). Ingests BOTH vector+graph.")
    # NEW: separate ingestion options
    parser.add_argument("--ingest-vector", type=str, help="Path to file (PDF/EPUB). Ingest into vector DB only.")
    parser.add_argument("--ingest-graph", type=str, help="Path to file (PDF/EPUB). Ingest into graph DB only.")
    parser.add_argument("--skip-entities", action="store_true", help="Skip entity extraction during graph ingestion.")
    # Agent options
    parser.add_argument("--agent", action="store_true", help="Run interactive agent")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "both", "vector-only", "graph-only"],
        default="auto",
        help="Retrieval mode for the agent."
    )
    args = parser.parse_args()

    if args.ingest:
        ingest_file(args.ingest)
    if args.ingest_vector:
        ingest_vector(args.ingest_vector)
    if args.ingest_graph:
        ingest_graph(args.ingest_graph, enable_entities=not args.skip_entities)
    if args.agent:
        run_agent_interactive(mode=args.mode)
    if not (args.ingest or args.ingest_vector or args.ingest_graph or args.agent):
        parser.print_help()

if __name__ == "__main__":
    main()