FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent.py .

ENV OLLAMA_MODEL=gpt-oss:20b
ENV OLLAMA_HOST=http://ollama:11434

CMD ["python", "agent.py"]
