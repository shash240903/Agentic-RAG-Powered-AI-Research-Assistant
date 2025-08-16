from typing import Dict, Any, List
from ..rag import gather_evidence, load_corpus_lookup
from ..vectordb import VectorStore

def search_corpus(query_plan: Dict[str, Any], vs: VectorStore, llm, top_k: int) -> List[Dict[str, Any]]:
    corpus_lookup = load_corpus_lookup()
    all_evidence = []
    for sq in query_plan.get("sub_questions", []):
        ev = gather_evidence(vs, query="", top_k=top_k, sub_question=sq, corpus_lookup=corpus_lookup, llm=llm)
        all_evidence.extend(ev)
    # Deduplicate by id
    seen = set()
    uniq = []
    for e in all_evidence:
        if e["id"] not in seen:
            seen.add(e["id"])
            uniq.append(e)
    return uniq
