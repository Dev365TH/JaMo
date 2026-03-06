# JaMo

Agent AI with Ollama run local model (`gpt-oss:20b`) — written in Python, compatible with Docker.

## Features

- Conversational AI agent with full message-history context
- Uses [Ollama](https://ollama.com) to run the `gpt-oss:20b` model locally
- Configurable via environment variables
- Docker & Docker Compose ready

## Quick Start

### 1 — Local (Python)

```bash
# Install dependencies
pip install -r requirements.txt

# Start Ollama and pull the model (one-time)
ollama pull gpt-oss:20b

# Run the agent
python agent.py
```

### 2 — Docker Compose

```bash
docker compose up --build
```

Docker Compose will:
1. Start an **Ollama** service with a persistent volume for model data.
2. Build and start the **JaMo agent** (waits until Ollama is healthy).

Pull the model inside the running Ollama container once:

```bash
docker exec -it jamo_ollama ollama pull gpt-oss:20b
```

Then attach to the agent:

```bash
docker attach jamo_agent
```

## Configuration

| Variable       | Default                    | Description                        |
|----------------|----------------------------|------------------------------------|
| `OLLAMA_HOST`  | `http://localhost:11434`   | Ollama API endpoint                |
| `OLLAMA_MODEL` | `gpt-oss:20b`              | Model to use                       |

Override at runtime:

```bash
OLLAMA_MODEL=llama3 python agent.py
```

## Agent Commands

| Input   | Action                        |
|---------|-------------------------------|
| text    | Send message to the model     |
| `reset` | Clear conversation history    |
| `exit`  | Quit the agent                |

## Development

```bash
pip install pytest
pytest test_agent.py -v
```
