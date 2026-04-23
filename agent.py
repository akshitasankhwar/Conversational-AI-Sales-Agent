"""
agent.py
--------
AutoStream Conversational AI Agent — LangGraph + Google Gemini.

Uses google-genai SDK directly. Tries models in order until one works.
"""

import os
import time
from typing import Literal
from dotenv import load_dotenv

import google.genai as genai
from google.genai import types as genai_types

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, Annotated

from rag import retrieve
from tools import mock_lead_capture

# ── Load env ──────────────────────────────────────────────────────────────────
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "\n❌ GOOGLE_API_KEY not found!\n"
        "Create a .env file with: GOOGLE_API_KEY=your_key_here\n"
        "Get a FREE key at: https://aistudio.google.com/app/apikey\n"
    )

# ── Gemini client ─────────────────────────────────────────────────────────────
_client = genai.Client(api_key=GOOGLE_API_KEY)

# Models tried in order — first available/non-overloaded one wins
MODELS = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-latest",
]


def _call_llm(system_prompt: str, conversation: list) -> str:
    """
    Calls Gemini with automatic model fallback.
    If the primary model is overloaded (503) or missing (404), tries the next one.
    """
    # Build contents from LangChain message objects
    contents = []
    for msg in conversation:
        if isinstance(msg, HumanMessage):
            contents.append(genai_types.Content(
                role="user",
                parts=[genai_types.Part(text=msg.content)],
            ))
        elif isinstance(msg, AIMessage):
            contents.append(genai_types.Content(
                role="model",
                parts=[genai_types.Part(text=msg.content)],
            ))

    config = genai_types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.3,
        max_output_tokens=512,
    )

    last_error = None
    for model in MODELS:
        try:
            response = _client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            return response.text
        except Exception as e:
            err = str(e)
            if "503" in err or "UNAVAILABLE" in err or "429" in err or "RESOURCE_EXHAUSTED" in err:
                # Overloaded or quota hit — try next model
                last_error = e
                continue
            elif "404" in err or "NOT_FOUND" in err:
                # Model doesn't exist on this key — try next
                last_error = e
                continue
            else:
                # Real error (bad key, network, etc) — raise immediately
                raise

    raise Exception(
        f"All models failed. Last error: {last_error}\n"
        "Please wait a minute and try again."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    messages:           Annotated[list, add_messages]
    intent:             str
    collected_name:     str
    collected_email:    str
    collected_platform: str
    lead_captured:      bool
    awaiting_field:     str


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 1 — INTENT CLASSIFIER  (keyword-based, zero LLM cost)
# ═══════════════════════════════════════════════════════════════════════════════

_GREETINGS = [
    "hi", "hello", "hey", "good morning", "good evening", "good afternoon",
    "howdy", "what's up", "sup", "greetings", "hiya", "yo", "namaste",
]

_HIGH_INTENT = [
    "sign up", "signup", "subscribe", "want to try", "want to buy",
    "get started", "ready to", "i'd like to", "i would like",
    "purchase", "enroll", "register", "start my", "start a",
    "sounds good", "looks good", "i'm in", "let me join",
    "how do i join", "want the pro", "want the basic",
    "take the pro", "take the basic", "let's go", "lets go",
]


def classify_intent(state: AgentState) -> AgentState:
    if state.get("awaiting_field") and not state.get("lead_captured"):
        return {**state, "intent": "high_intent"}

    last = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last = msg.content
            break

    m = last.lower().strip()

    if any(m == kw or m.startswith(kw + " ") for kw in _GREETINGS):
        intent = "greeting"
    elif any(kw in m for kw in _HIGH_INTENT):
        intent = "high_intent"
    else:
        intent = "inquiry"

    return {**state, "intent": intent}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 2 — GREETING HANDLER
# ═══════════════════════════════════════════════════════════════════════════════

def handle_greeting(state: AgentState) -> AgentState:
    system = (
        "You are Alex, a friendly sales assistant for AutoStream — an AI-powered "
        "video editing SaaS for content creators.\n"
        "When greeting users:\n"
        "- Be warm but brief (2-3 sentences max)\n"
        "- One sentence on what AutoStream does\n"
        "- Invite them to ask about pricing or features"
    )
    reply = _call_llm(system, state["messages"])
    return {**state, "messages": [AIMessage(content=reply)]}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 3 — INQUIRY HANDLER  (RAG)
# ═══════════════════════════════════════════════════════════════════════════════

def handle_inquiry(state: AgentState) -> AgentState:
    last = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last = msg.content
            break

    context = retrieve(last)
    system = (
        "You are Alex, a helpful sales assistant for AutoStream — an AI-powered video editing SaaS.\n\n"
        "Answer ONLY using the knowledge base below. Do NOT invent features or prices.\n\n"
        "KNOWLEDGE BASE:\n"
        + context +
        "\n\nGuidelines:\n"
        "- Conversational and friendly tone\n"
        "- Use bullet points for pricing comparisons\n"
        "- Keep responses under 150 words\n"
        "- Add a soft call-to-action when suitable"
    )
    reply = _call_llm(system, state["messages"])
    return {**state, "messages": [AIMessage(content=reply)]}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 4 — LEAD INFO COLLECTOR
# ═══════════════════════════════════════════════════════════════════════════════

def collect_lead_info(state: AgentState) -> AgentState:
    last = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last = msg.content
            break

    name     = state.get("collected_name", "")
    email    = state.get("collected_email", "")
    platform = state.get("collected_platform", "")
    awaiting = state.get("awaiting_field", "")

    if awaiting == "name" and not name:
        name = last.strip()
    elif awaiting == "email" and not email:
        email = last.strip()
    elif awaiting == "platform" and not platform:
        platform = last.strip()

    # All three collected → capture
    if name and email and platform:
        return {
            **state,
            "collected_name":     name,
            "collected_email":    email,
            "collected_platform": platform,
            "awaiting_field":     "",
            "intent":             "capture",
        }

    if not name:
        reply      = "Awesome! I'd love to get you set up. Could you share your **full name**?"
        next_field = "name"
    elif not email:
        first = name.split()[0]
        reply      = f"Great to meet you, {first}! 😊 What's your **email address**?"
        next_field = "email"
    else:
        reply      = "Almost there! Which **creator platform** do you mainly use? (YouTube, Instagram, TikTok...)"
        next_field = "platform"

    return {
        **state,
        "messages":           [AIMessage(content=reply)],
        "collected_name":     name,
        "collected_email":    email,
        "collected_platform": platform,
        "awaiting_field":     next_field,
        "intent":             "high_intent",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 5 — LEAD CAPTURE
# ═══════════════════════════════════════════════════════════════════════════════

def capture_lead(state: AgentState) -> AgentState:
    name     = state.get("collected_name", "")
    email    = state.get("collected_email", "")
    platform = state.get("collected_platform", "")

    if not all([name, email, platform]):
        return {**state, "messages": [AIMessage(
            content="I'm missing some details. Could you share your name, email, and platform?"
        )]}

    result = mock_lead_capture(name=name, email=email, platform=platform)

    if result["status"] == "success":
        first = name.split()[0]
        reply = (
            f"You're all set, **{first}**! 🎉\n\n"
            f"I've registered your interest in the **AutoStream Pro Plan**. "
            f"Our team will reach out to **{email}** within 24 hours.\n\n"
            f"Excited to help you grow your {platform} channel! 🚀\n\n"
            f"*(Reference: {result['lead_id']})*"
        )
    else:
        reply = f"Something went wrong: {result['message']}\nPlease double-check your email."

    return {
        **state,
        "messages":       [AIMessage(content=reply)],
        "lead_captured":  result["status"] == "success",
        "awaiting_field": "",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTING
# ═══════════════════════════════════════════════════════════════════════════════

def route_after_classify(state: AgentState) -> Literal["handle_greeting", "handle_inquiry", "collect_lead_info"]:
    intent = state.get("intent", "inquiry")
    if intent == "greeting":   return "handle_greeting"
    if intent == "high_intent": return "collect_lead_info"
    return "handle_inquiry"


def route_after_collect(state: AgentState) -> Literal["capture_lead", "__end__"]:
    return "capture_lead" if state.get("intent") == "capture" else "__end__"


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD GRAPH
# ═══════════════════════════════════════════════════════════════════════════════

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("classify_intent",   classify_intent)
    g.add_node("handle_greeting",   handle_greeting)
    g.add_node("handle_inquiry",    handle_inquiry)
    g.add_node("collect_lead_info", collect_lead_info)
    g.add_node("capture_lead",      capture_lead)

    g.set_entry_point("classify_intent")
    g.add_conditional_edges("classify_intent", route_after_classify, {
        "handle_greeting":   "handle_greeting",
        "handle_inquiry":    "handle_inquiry",
        "collect_lead_info": "collect_lead_info",
    })
    g.add_conditional_edges("collect_lead_info", route_after_collect, {
        "capture_lead": "capture_lead",
        "__end__": END,
    })
    g.add_edge("handle_greeting",  END)
    g.add_edge("handle_inquiry",   END)
    g.add_edge("capture_lead",     END)
    return g.compile()


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC AGENT CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class AutoStreamAgent:
    def __init__(self):
        self.graph  = build_graph()
        self._state: AgentState = {
            "messages": [], "intent": "",
            "collected_name": "", "collected_email": "", "collected_platform": "",
            "lead_captured": False, "awaiting_field": "",
        }

    def chat(self, user_input: str) -> str:
        self._state["messages"] = self._state["messages"] + [HumanMessage(content=user_input)]
        result = self.graph.invoke(self._state)
        self._state = result
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage):
                return msg.content
        return "Sorry, I didn't catch that. Could you rephrase?"

    def reset(self):
        self._state = {
            "messages": [], "intent": "",
            "collected_name": "", "collected_email": "", "collected_platform": "",
            "lead_captured": False, "awaiting_field": "",
        }
