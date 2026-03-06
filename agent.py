"""JaMo – AI Agent powered by Ollama (gpt-oss:20b)."""

import os
import sys

import ollama

MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


def build_client() -> ollama.Client:
    """Return an Ollama client pointed at OLLAMA_HOST."""
    return ollama.Client(host=OLLAMA_HOST)


class JaMoAgent:
    """Conversational AI agent that keeps a message history."""

    def __init__(self, model: str = MODEL) -> None:
        self.model = model
        self.client = build_client()
        self.history: list[dict] = []

    def chat(self, user_message: str) -> str:
        """Send a message and return the assistant's reply."""
        self.history.append({"role": "user", "content": user_message})
        response = self.client.chat(model=self.model, messages=self.history)
        reply = response.message.content
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self) -> None:
        """Clear the conversation history."""
        self.history = []


def main() -> None:
    """Run JaMo in interactive mode."""
    agent = JaMoAgent()
    print(f"JaMo – model: {agent.model}  (host: {OLLAMA_HOST})")
    print("Type 'exit' or 'quit' to stop, 'reset' to clear history.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            sys.exit(0)

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            sys.exit(0)
        if user_input.lower() == "reset":
            agent.reset()
            print("History cleared.\n")
            continue

        reply = agent.chat(user_input)
        print(f"JaMo: {reply}\n")


if __name__ == "__main__":
    main()
