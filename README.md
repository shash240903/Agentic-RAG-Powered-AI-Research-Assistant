# Agentic RAG‑Powered AI Research Assistant

A lightweight, local‑first research assistant that:
1) Understands a research query, 2) retrieves relevant context via FAISS,
3) uses a **chain of agents** (Planner → Searcher → Synthesizer) to produce a
clean, cited report — powered by **Ollama** + **LangChain** + **FAISS**.

---

## Features
- **Query Understanding Agent (Planner):** breaks the user query into sub‑questions & a plan.
- **RAG Pipeline:** FAISS vector store with Sentence‑Transformers embeddings (default).
  *Optional:* switch to Ollama embeddings.
- **Agentic Framework:** simple orchestrator passes artifacts between agents.
- **Prompt/Context Engineering:** clean prompts with explicit JSON outputs (Pydantic‑validated).
- **Final Output:** well‑structured Markdown report with inline citations.

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install & run Ollama** (https://ollama.com)
   - Pull at least one chat model (e.g., `llama3.1`, `mistral`, `qwen2`):
     ```bash
     ollama pull llama3.1
     ```

3. **Add your documents**
   Put files into `./data/`. Markdown, text work out of the box.

4. **Ingest your corpus**
   ```bash
   python app.py ingest --data_dir ./data
   ```

5. **Ask a question**
   ```bash
   python app.py query "latest trends in AI safety"
   ```

6. **Optional switches**
   ```bash
   # pick a different ollama model
   python app.py query "..." --model qwen2

   # control chunking & top_k
   python app.py query "..." --chunk_size 800 --chunk_overlap 120 --top_k 6
   ```

## Project Layout
```text
agentic_rag_assistant/
├── app.py                  # CLI entrypoint (ingest / query)
├── config.yaml             # knobs for model names, chunking, etc.
├── requirements.txt
├── README.md
├── data/                   # put your source docs here
├── store/                  # FAISS index & metadata (auto-created)
└── src/
    ├── llm.py              # thin wrapper over Ollama (JSON-friendly)
    ├── vectordb.py         # FAISS + Sentence-Transformers embeddings
    ├── prompts.py          # all agent prompts
    ├── rag.py              # RAG helper (retrieve + format citations)
    └── agents/
        ├── planner.py      # QueryUnderstandingAgent
        ├── searcher.py     # RetrievalAgent (uses RAG)
        └── synthesizer.py  # SynthesizerAgent (final report)
```

## How it Works (Agent Chain)
1. **Planner** → produces JSON: sub_questions, entities, keywords, plan.
2. **Searcher** → uses FAISS retriever to gather top‑k chunks per sub_question.
3. **Synthesizer** → writes a consolidated report with inline citations (e.g., [S1], [S2]).

## Citations
Each retrieved chunk carries `source_id` and `source_path` metadata.
The final report includes a References section with these IDs and file paths.

## Swap Embeddings / Models
- Default embeddings: `sentence-transformers/all-MiniLM-L6-v2`.
- To try Ollama embeddings (e.g., `nomic-embed-text`), see comments in `vectordb.py`.
- Change chat model in `config.yaml` or CLI `--model`.

## Troubleshooting
- **ImportError with langchain_community embeddings**: we purposely use Sentence‑Transformers
  to avoid breaking changes. You can switch to Ollama embeddings if you prefer.
- **No results**: increase `--top_k` or reduce chunk size; add more docs.
- **Ollama model missing**: run `ollama pull <model_name>`.

## License
MIT
