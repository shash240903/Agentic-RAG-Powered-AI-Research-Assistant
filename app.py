import argparse, yaml, os, sys
from rich import print
from src.llm import OllamaLLM
from src.vectordb import VectorStore
from src.agents.planner import plan_query
from src.agents.searcher import search_corpus
from src.agents.synthesizer import synthesize_report

def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def cmd_ingest(args):
    cfg = load_config()
    vs = VectorStore(model_name=cfg["embeddings_model"])
    vs.ingest_dir(args.data_dir, chunk_size=args.chunk_size or cfg["chunk_size"], chunk_overlap=args.chunk_overlap or cfg["chunk_overlap"])
    print("[green]Ingestion complete.[/green] Store at ./store")

def cmd_query(args):
    cfg = load_config()
    llm = OllamaLLM(model=args.model or cfg["model"], max_tokens=cfg["max_tokens"])
    vs = VectorStore(model_name=cfg["embeddings_model"])
    vs.load()

    print("[bold cyan]1) Planning...[/bold cyan]")
    plan = plan_query(args.query, llm)
    print(plan)

    print("[bold cyan]2) Retrieving...[/bold cyan]")
    evidence = search_corpus(plan, vs, llm, top_k=args.top_k or cfg["top_k"])
    print(f"Collected {len(evidence)} evidence chunks.")

    print("[bold cyan]3) Synthesizing...[/bold cyan]")
    report = synthesize_report(args.query, evidence, llm)
    print("\n[bold]Final Report[/bold]\n")
    print(report)

    if args.save:
        out_path = args.save
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"[green]Saved report to {out_path}[/green]")

def main():
    parser = argparse.ArgumentParser(description="Agentic RAG Research Assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest documents into FAISS")
    p_ing.add_argument("--data_dir", default="./data", help="Directory with source docs")
    p_ing.add_argument("--chunk_size", type=int, default=None)
    p_ing.add_argument("--chunk_overlap", type=int, default=None)
    p_ing.set_defaults(func=cmd_ingest)

    p_q = sub.add_parser("query", help="Ask a research question")
    p_q.add_argument("query", help="Your research question in quotes")
    p_q.add_argument("--model", default=None, help="Ollama model name (default from config.yaml)")
    p_q.add_argument("--top_k", type=int, default=None, help="Retriever top-k (default from config.yaml)")
    p_q.add_argument("--save", default=None, help="Path to save the final report (e.g., out.md)")
    p_q.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
