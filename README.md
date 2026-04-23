# 🎬 AutoStream AI Sales Agent

> A production-grade Conversational AI Agent for AutoStream — a fictional SaaS company offering automated video editing tools for content creators.
>
> Built with **LangGraph** + **Gemini 2.0 Flash** | Python 3.9+ | RAG Pipeline | Lead Capture Tool

---

## 📋 Table of Contents

- [Features](#-features)
- [Project Structure](#-project-structure)
- [How to Run Locally](#-how-to-run-locally)
- [Example Conversation](#-example-conversation)
- [Architecture Explanation](#-architecture-explanation)
- [WhatsApp Deployment via Webhooks](#-whatsapp-deployment-via-webhooks)
- [Tech Stack](#-tech-stack)

---

## ✅ Features

| Capability | Description |
|---|---|
| 🧠 Intent Detection | Classifies every message as greeting / inquiry / high-intent |
| 📚 RAG Pipeline | Answers pricing & feature questions from a local knowledge base |
| 🎯 Lead Qualification | Detects high-intent users and progressively collects their details |
| 🛠️ Tool Execution | Calls `mock_lead_capture()` only after all 3 fields are collected |
| 💾 State Memory | Retains full conversation history across 5–6 turns via LangGraph state |
| 🔄 Multi-turn | Handles context switches mid-conversation without losing history |

---

## 📁 Project Structure

```
autostream-agent/
│
├── agent.py              # Core LangGraph agent — nodes, graph, routing logic
├── rag.py                # RAG pipeline — knowledge base retrieval
├── tools.py              # Tool definitions — mock_lead_capture()
├── main.py               # CLI entry point — run this to start chatting
│
├── knowledge_base.json   # Local knowledge base — pricing, features, policies
│
├── requirements.txt      # Python dependencies
├── .env.example          # Template for your API key
├── .env                  # ← YOU create this (not committed to git)
└── .gitignore
```

---

## 🚀 How to Run Locally

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/autostream-agent.git
cd autostream-agent
```

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Get your FREE Gemini API key

1. Go to [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy the key

### Step 5 — Set up your environment file

```bash
# Copy the example file
cp .env.example .env
```

Now open `.env` in VS Code and replace `your_gemini_api_key_here` with your actual key:

```
GOOGLE_API_KEY=AIzaSy...your_actual_key...
```

### Step 6 — Run the agent

```bash
python main.py
```

You should see the AutoStream banner and can start chatting immediately.

### Available commands during chat

| Command | Action |
|---|---|
| Any message | Chat normally |
| `reset` | Start a fresh conversation |
| `state` | (Debug) Print current agent state |
| `quit` / `exit` | Close the agent |

---

## 💬 Example Conversation

```
You: Hi there!
🤖 Alex: Hey! Welcome to AutoStream 🎬 — we help content creators automate their
         video editing so they can focus on creating. Want to know about our plans
         or pricing? I'm happy to help!

You: What plans do you offer?
🤖 Alex: Great question! AutoStream has two plans:

         📦 Basic Plan — $29/month
           • 10 videos/month, 720p exports, email support
           Best for beginners and casual creators.

         🚀 Pro Plan — $79/month
           • Unlimited videos, 4K exports, AI captions, 24/7 live support
           Best for professional creators growing their channels.

         Would you like to know more about either plan?

You: That sounds amazing, I want to try the Pro plan for my YouTube channel!
🤖 Alex: That's great! I'd love to set you up. First, could you share your full name?

You: Akshita Sharma
🤖 Alex: Nice to meet you, Akshita! 😊 What's your email address?

You: akshita@example.com
🤖 Alex: Almost there! Which creator platform are you primarily on?

You: YouTube
✅  LEAD CAPTURED SUCCESSFULLY
    Lead ID   : LEAD-20240115143022
    Name      : Akshita Sharma
    Email     : akshita@example.com
    Platform  : YouTube

🤖 Alex: 🎉 You're all set, Akshita! I've registered your interest in the
         AutoStream Pro Plan. Our team will reach out to akshita@example.com
         within 24 hours. We're excited to help you grow your YouTube channel! 🚀
```

---

## 🏗️ Architecture Explanation

### Why LangGraph?

LangGraph was chosen over a simple chatbot loop because this agent requires **conditional multi-step workflows** — the conversation doesn't follow a single linear path. Depending on the user's intent, the agent needs to take completely different paths: answer a pricing question via RAG, or progressively collect lead information across multiple turns, and only then execute a tool. LangGraph models this as a **directed state graph**, where each node is a specific action (classify, answer, collect, capture) and edges define which node to visit next based on runtime conditions. This gives us clean separation of concerns and makes the flow easy to extend (e.g. adding a "schedule_demo" node later would just be a new node and a new edge).

### How State is Managed

Every turn, the agent maintains an `AgentState` TypedDict that holds: the full message history, the current classified intent, three lead fields (name, email, platform), a `lead_captured` flag, and an `awaiting_field` tracker. This state is passed into the graph's `invoke()` call and the updated state is returned and persisted in the `AutoStreamAgent` class between turns. The `messages` field uses LangGraph's `add_messages` annotation, which automatically merges new messages into the history rather than overwriting it — this is what enables memory across 5–6 conversation turns without any external database.

---

## 📱 WhatsApp Deployment via Webhooks

### What is a Webhook?

A **webhook** is an HTTP endpoint on your server that an external service (like WhatsApp) can call whenever an event happens — in this case, whenever a user sends your business a WhatsApp message.

### Integration Architecture

```
User (WhatsApp) ──► WhatsApp Cloud API ──► POST /webhook ──► Your Server ──► AutoStream Agent
                                                                    │
                                                          (agent processes + responds)
                                                                    │
                    User (WhatsApp) ◄── WhatsApp Cloud API ◄────────┘
```

### Step-by-Step Integration

**1. Set up a Meta Developer App**
- Create an app at [developers.facebook.com](https://developers.facebook.com)
- Add the "WhatsApp" product to your app
- Get a temporary access token and a phone number ID

**2. Create a webhook endpoint (Flask example)**

```python
# whatsapp_webhook.py
from flask import Flask, request, jsonify
from agent import AutoStreamAgent

app = Flask(__name__)

# Store one agent per user session (phone number)
sessions: dict[str, AutoStreamAgent] = {}

@app.route("/webhook", methods=["GET"])
def verify_webhook():
    """WhatsApp sends a GET request to verify your webhook URL."""
    verify_token = "YOUR_VERIFY_TOKEN"   # set this in Meta dashboard
    mode      = request.args.get("hub.mode")
    token     = request.args.get("hub.verify_token")
    challenge = request.args.get("hub.challenge")

    if mode == "subscribe" and token == verify_token:
        return challenge, 200
    return "Forbidden", 403


@app.route("/webhook", methods=["POST"])
def receive_message():
    """Receives incoming WhatsApp messages and runs them through the agent."""
    data = request.get_json()

    try:
        entry   = data["entry"][0]
        changes = entry["changes"][0]["value"]
        message = changes["messages"][0]

        sender_phone = message["from"]        # e.g. "919999999999"
        user_text    = message["text"]["body"]

        # Get or create session for this phone number
        if sender_phone not in sessions:
            sessions[sender_phone] = AutoStreamAgent()

        agent = sessions[sender_phone]
        response_text = agent.chat(user_text)

        # Send reply back via WhatsApp Cloud API
        send_whatsapp_message(sender_phone, response_text)

    except (KeyError, IndexError):
        pass  # Ignore non-message events (status updates, etc.)

    return jsonify({"status": "ok"}), 200


def send_whatsapp_message(phone: str, text: str):
    """Sends a reply message via WhatsApp Cloud API."""
    import requests, os
    url = f"https://graph.facebook.com/v18.0/{os.getenv('WA_PHONE_NUMBER_ID')}/messages"
    headers = {
        "Authorization": f"Bearer {os.getenv('WA_ACCESS_TOKEN')}",
        "Content-Type": "application/json"
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": phone,
        "type": "text",
        "text": {"body": text}
    }
    requests.post(url, headers=headers, json=payload)


if __name__ == "__main__":
    app.run(port=5000)
```

**3. Expose your server with ngrok (for local testing)**

```bash
pip install flask
ngrok http 5000
```

Copy the ngrok URL (e.g. `https://abc123.ngrok.io/webhook`) and paste it in the Meta Developer dashboard under Webhooks.

**4. Deploy to production**

For production, deploy the Flask app to any cloud platform:
- **Render** (free tier available)
- **Railway** (free tier available)
- **AWS EC2 / GCP Cloud Run**

Set `WA_ACCESS_TOKEN` and `WA_PHONE_NUMBER_ID` as environment variables.

---

## 🛠️ Tech Stack

| Component | Technology | Why |
|---|---|---|
| Language | Python 3.9+ | Industry standard for ML/AI |
| Agent Framework | LangGraph 0.2+ | Production-grade stateful agents |
| LLM | Gemini 1.5 Flash | Free tier, fast, accurate |
| LLM Integration | LangChain Google GenAI | Official LangChain connector |
| Knowledge Base | JSON (local file) | Simple, no infra needed |
| Retrieval | Keyword-based RAG | Efficient for scoped domain |
| Lead Tool | Mock Python function | Simulates CRM API call |
| Env Management | python-dotenv | Secure API key handling |

---

## 👩‍💻 Author

Built by **Akshita Sharma** as part of the ServiceHive ML Intern Assignment.

- GitHub: [github.com/YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- LinkedIn: [linkedin.com/in/YOUR_PROFILE](https://linkedin.com/in/YOUR_PROFILE)
