"""
rag.py
------
RAG (Retrieval Augmented Generation) pipeline for AutoStream.

Instead of vector embeddings (which need heavy libraries + API calls),
we use keyword-based retrieval on our small, structured knowledge base.
This is perfectly valid for a scoped domain like product pricing/FAQs
and is much simpler to run locally without any extra cost.

For a larger knowledge base, you would swap retrieve() to use:
- FAISS + sentence-transformers (local embeddings)
- ChromaDB (persistent vector store)
- Pinecone / Weaviate (cloud vector store)
"""

import json
import os


# ── Load the knowledge base once at import time ──────────────────────────────

KB_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")

with open(KB_PATH, "r") as f:
    KNOWLEDGE_BASE = json.load(f)


# ── Retrieval function ────────────────────────────────────────────────────────

def retrieve(query: str) -> str:
    """
    Retrieves the most relevant knowledge base content for a given query.
    
    Strategy:
    - Always include full plan details (they're small and always relevant)
    - Include policies if query mentions refund / support / cancel / trial
    - Include matching FAQs based on keyword overlap
    
    Returns a formatted string that gets injected into the LLM prompt.
    """
    query_lower = query.lower()
    sections = []

    # ── Plans: always include ─────────────────────────────────────────────────
    plans_text = f"""
=== AutoStream Plans ===

📦 {KNOWLEDGE_BASE['plans']['basic']['name']} — {KNOWLEDGE_BASE['plans']['basic']['price']}
Features:
{chr(10).join(f"  • {f}" for f in KNOWLEDGE_BASE['plans']['basic']['features'])}
Best for: {KNOWLEDGE_BASE['plans']['basic']['best_for']}

🚀 {KNOWLEDGE_BASE['plans']['pro']['name']} — {KNOWLEDGE_BASE['plans']['pro']['price']}
Features:
{chr(10).join(f"  • {f}" for f in KNOWLEDGE_BASE['plans']['pro']['features'])}
Best for: {KNOWLEDGE_BASE['plans']['pro']['best_for']}
"""
    sections.append(plans_text)

    # ── Policies: include on relevant keywords ────────────────────────────────
    policy_keywords = ["refund", "support", "cancel", "trial", "upgrade", "policy", "money", "return"]
    if any(kw in query_lower for kw in policy_keywords):
        policies = KNOWLEDGE_BASE["policies"]
        policy_text = "\n=== AutoStream Policies ===\n"
        for key, value in policies.items():
            policy_text += f"  • {key.capitalize()}: {value}\n"
        sections.append(policy_text)

    # ── FAQs: include matching ones ───────────────────────────────────────────
    matched_faqs = []
    for faq in KNOWLEDGE_BASE.get("faqs", []):
        faq_keywords = faq["question"].lower().split()
        if any(kw in query_lower for kw in faq_keywords if len(kw) > 3):
            matched_faqs.append(f"Q: {faq['question']}\nA: {faq['answer']}")

    if matched_faqs:
        sections.append("\n=== Relevant FAQs ===\n" + "\n\n".join(matched_faqs))

    return "\n".join(sections)


def get_full_knowledge_base() -> str:
    """Returns the entire knowledge base as a formatted string. Used in system prompt."""
    return retrieve("pricing plans policies features")
