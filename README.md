How to use:

- Install dependencies:
```
pip install -r requirements.txt
```
- Ensure LM Studio is running and serving the desired models:
  - Chat model: gemma-3-27b-instruct.gguf served via /v1/chat/completions
  - Embeddings: qwen3 embedding 8b served via /v1/embeddings
  - If your local server uses a different base URL or API key, set LMSTUDIO_BASE_URL and LMSTUDIO_API_KEY accordingly.
- Ensure Neo4j Desktop is running, and set NEO4J_PASSWORD if your local instance requires it:
```
export NEO4J_PASSWORD="your_password"
```
- Ingest a book:
```
python main.py --ingest /absolute/path/to/
book.epub
```
- Run the agent REPL:
```
python main.py --agent
```
Next steps you may want:

- Improve entity extraction: add GLiNER-based extraction during ingestion and store MENTIONS relationships automatically.
- Enhance graph queries: create dedicated Cypher answering functions (e.g., character co-occurrence across chapters).
- Expand chunking quality: tune SemanticChunker or switch to sliding-window token-aware chunking around paragraph boundaries.
- Add unit tests and small CLI helpers for indexing multiple files in batch.

Sample queries to try

- Compare the moral ambiguity in the actions of Gollum across different chapters and its impact on Frodo’s resolve.
- Analyze the evolution of the theme of friendship between Frodo and Sam, citing specific passages.
- How does the depiction of power shift between the Fellowship members after the breaking at Amon Hen?