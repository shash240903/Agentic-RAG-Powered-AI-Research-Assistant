from typing import Dict, Any, List
import json
from ..prompts import PLANNER_SYSTEM, PLANNER_USER_TMPL

def plan_query(query: str, llm) -> Dict[str, Any]:
    json_schema = {
        "type": "object",
        "properties": {
            "sub_questions": {"type": "array", "items": {"type": "string"}},
            "entities": {"type": "array", "items": {"type": "string"}},
            "keywords": {"type": "array", "items": {"type": "string"}},
            "plan": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["sub_questions", "entities", "keywords", "plan"]
    }
    user = PLANNER_USER_TMPL.format(query=query)
    rsp = llm.generate(prompt=user, system=PLANNER_SYSTEM, json_schema=json_schema)
    try:
        data = json.loads(rsp)
    except Exception:
        data = {
            "sub_questions": [query],
            "entities": [],
            "keywords": [],
            "plan": ["Search the corpus.", "Select relevant chunks.", "Summarize findings."]
        }
    return data
