"""
main.py
-------
CLI entry point for the AutoStream AI Agent.
Run this file to start a conversation in your terminal.

Usage:
    python main.py
"""

import sys
import os

# ── Terminal color helpers (no extra library needed) ──────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
GRAY   = "\033[90m"
WHITE  = "\033[97m"
BLUE   = "\033[94m"
MAGENTA = "\033[95m"


def print_banner():
    print(f"""
{CYAN}{BOLD}
╔══════════════════════════════════════════════════════╗
║          🎬  AutoStream AI Sales Agent               ║
║     Powered by LangGraph + Gemini 2.0 Flash          ║
╚══════════════════════════════════════════════════════╝
{RESET}
{GRAY}Type your message and press Enter to chat.
Commands: {WHITE}'reset'{GRAY} to start over | {WHITE}'quit'{GRAY} or {WHITE}'exit'{GRAY} to stop
{RESET}""")


def print_agent_response(text: str):
    """Prints agent response with formatting."""
    # Convert markdown bold (**text**) to terminal bold
    import re
    def bold_replace(match):
        return f"{BOLD}{match.group(1)}{RESET}{GREEN}"
    
    formatted = re.sub(r'\*\*(.*?)\*\*', bold_replace, text)
    
    print(f"\n{GREEN}🤖 Alex (AutoStream):{RESET}")
    print(f"{GREEN}{formatted}{RESET}\n")
    print(f"{GRAY}{'─' * 55}{RESET}")


def print_user_input_prompt():
    return input(f"\n{BLUE}{BOLD}You: {RESET}")


def main():
    print_banner()

    # Import here so errors surface clearly
    try:
        from agent import AutoStreamAgent
    except ValueError as e:
        print(f"\n{YELLOW}⚠️  Setup Error:{RESET}\n{e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n{YELLOW}⚠️  Failed to initialize agent:{RESET}\n{e}")
        sys.exit(1)

    agent = AutoStreamAgent()
    print(f"{GRAY}Agent initialized. Starting conversation...{RESET}\n")
    print(f"{GRAY}{'─' * 55}{RESET}")

    while True:
        try:
            user_input = print_user_input_prompt()
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n{GRAY}Goodbye! 👋{RESET}\n")
            break

        user_input = user_input.strip()

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "bye", "q"):
            print(f"\n{GRAY}Thanks for chatting with AutoStream! Goodbye 👋{RESET}\n")
            break

        if user_input.lower() == "reset":
            agent.reset()
            print(f"\n{YELLOW}🔄 Conversation reset. Starting fresh!{RESET}\n")
            print(f"{GRAY}{'─' * 55}{RESET}")
            continue

        if user_input.lower() == "state":
            # Debug command: prints current agent state
            print(f"\n{GRAY}[DEBUG] Current state:{RESET}")
            for key, val in agent._state.items():
                if key != "messages":
                    print(f"  {key}: {val!r}")
            print(f"  messages: [{len(agent._state['messages'])} messages]\n")
            continue

        # Get agent response
        try:
            response = agent.chat(user_input)
            print_agent_response(response)

            # If lead was just captured, offer to reset
            if agent._state.get("lead_captured"):
                print(f"{GRAY}(Lead captured! Type 'reset' to start a new conversation){RESET}")

        except Exception as e:
            print(f"\n{YELLOW}⚠️  Error: {e}{RESET}")
            print(f"{GRAY}Please check your API key and internet connection.{RESET}\n")


if __name__ == "__main__":
    main()
