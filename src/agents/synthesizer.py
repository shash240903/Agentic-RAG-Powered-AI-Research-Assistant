# src/agents/synthesizer.py

import json

SYNTH_SYSTEM_TMPL = """You are a research assistant.
Your job is to synthesize a clear, structured, well-cited report from the provided evidence.
- Organize the report with sections and subheadings.
- Highlight key insights and emerging trends.
- Keep explanations concise but thorough.
- Cite evidence inline using (Source N) where N refers to the evidence item number.
"""

SYNTH_USER_TMPL = """Research Query:
{query}

Retrieved Evidence (JSON):
{evidence_json}

Task:
Write a structured report answering the query using the evidence.
- Summarize main points.
- Organize logically.
- If evidence is insufficient, clearly state gaps.
- End with a short conclusion.
"""

def synthesize_report(query, evidence, llm):
    """
    Generate a structured research report given the query and retrieved evidence.
    
    Args:
        query (str): The user research query.
        evidence (list or dict): Evidence collected by retriever (any structure).
        llm: The LLM interface (must implement .chat()).
    
    Returns:
        str: Generated report text.
    """
    # Dump evidence as JSON string (safe fallback if empty)
    try:
        evidence_json = json.dumps(evidence, indent=2)
    except Exception:
        evidence_json = str(evidence)

    user = SYNTH_USER_TMPL.format(
        query=query,
        evidence_json=evidence_json
    )

    messages = [
        {"role": "system", "content": SYNTH_SYSTEM_TMPL},
        {"role": "user", "content": user}
    ]

    return llm.chat(messages)
