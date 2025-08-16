from typing import List, Dict, Any
import json
from pathlib import Path

from .vectordb import VectorStore
from .prompts import SEARCHER_SYSTEM, SEARCHER_USER_TMPL

def format_candidates(texts: List[Dict[str, Any]], corpus_lookup: Dict[str, str]) -> str:
    rows = []
    for t in texts:
        sid = t["id"]
        path = t["source_path"]
        excerpt = corpus_lookup.get(sid, "")[:500].replace("\n", " ")
        rows.append(f"- {sid}: {excerpt}")
    return "\n".join(rows)

def gather_evidence(vs: VectorStore, query: str, top_k: int, sub_question: str, corpus_lookup: Dict[str, str], llm) -> List[Dict[str, Any]]:
    hits = vs.search(sub_question, top_k=top_k)
    candidates_str = format_candidates(hits, corpus_lookup)
    user = SEARCHER_USER_TMPL.format(sub_question=sub_question, candidates=candidates_str)
    json_schema = {
        "type": "object",
        "properties": {
            "chosen_ids": {"type": "array", "items": {"type": "string"}},
            "rationale": {"type": "string"}
        },
        "required": ["chosen_ids", "rationale"]
    }
    rsp = llm.generate(prompt=user, system=SEARCHER_SYSTEM, json_schema=json_schema)
    try:
        data = json.loads(rsp)
    except Exception:
        data = {"chosen_ids": [h["id"] for h in hits], "rationale": "fallback: took all hits"}
    chosen = []
    for h in hits:
        if h["id"] in data.get("chosen_ids", []):
            chosen.append({
                "id": h["id"],
                "source_path": h["source_path"],
                "excerpt": corpus_lookup.get(h["id"], "")[:1000]
            })
    # Fallback to top-3 if empty
    if not chosen:
        for h in hits[:3]:
            chosen.append({
                "id": h["id"],
                "source_path": h["source_path"],
                "excerpt": corpus_lookup.get(h["id"], "")[:1000]
            })
    return chosen

def load_corpus_lookup() -> Dict[str, str]:
    """
    Quick utility to map source_id -> full chunk text for citation excerpts.
    """
    import json, os
    from .vectordb import META_PATH
    lookup = {}
    if not os.path.exists(META_PATH):
        return lookup
    metas = [json.loads(l) for l in open(META_PATH, "r", encoding="utf-8")]
    # naive: reload file and split into chunks again would be costly;
    # we instead just read full file and rely on excerpts for context.
    for m in metas:
        try:
            text = Path(m["source_path"]).read_text(encoding="utf-8", errors="ignore")
            lookup[m["id"]] = text
        except Exception:
            lookup[m["id"]] = ""
    return lookup
