# SimpleMem REST API Server

A self-hosted REST API server wrapping [SimpleMem](https://github.com/aiming-lab/SimpleMem) for long-term memory management.

## Features

- 🧠 **Long-term Memory**: Store and retrieve memories using SimpleMem's semantic compression
- 👥 **Multi-tenant**: Each user has isolated memory storage
- 🔍 **Hybrid Retrieval**: Semantic search + keyword matching + metadata filtering
- ⚡ **Fast**: Parallel processing for memory building and retrieval
- 🔒 **Optional Auth**: API key authentication support

## Prerequisites

- Python 3.10+
- OpenAI API key (or compatible API like Qwen, Azure OpenAI)

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment
cp .env.example .env
# Edit .env with your API keys
```

## Configuration

Edit `.env` file:

```env
# OpenAI API (Required)
OPENAI_API_KEY=your-openai-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4.1-mini

# Voyage AI Embedding (Required)
EMBEDDING_MODEL=voyage-3-large
EMBEDDING_DIM=1024
EMBEDDING_BINDING_HOST=https://api.voyageai.com/v1
EMBEDDING_BINDING_API_KEY=your-voyage-api-key

# Database
SIMPLEMEM_DB_PATH=./simplemem_data
SIMPLEMEM_PORT=8100
SIMPLEMEM_API_SECRET=  # Leave empty to disable auth
```

## Running the Server

```bash
# Development mode (with auto-reload)
python server.py

# Or using uvicorn directly
uvicorn server:app --host 0.0.0.0 --port 8100 --reload

# Production mode
uvicorn server:app --host 0.0.0.0 --port 8100 --workers 4
```

## API Endpoints

### Health Check
```
GET /health
```

### Add Dialogue
```
POST /users/{user_id}/dialogues
{
  "speaker": "User",
  "content": "I prefer to wake up at 6am",
  "timestamp": "2026-02-02T10:00:00"  // optional
}
```

### Add Dialogues (Batch)
```
POST /users/{user_id}/dialogues/batch
{
  "dialogues": [
    {"speaker": "User", "content": "Question here"},
    {"speaker": "Assistant", "content": "Answer here"}
  ]
}
```

### Store Q&A Pair
```
POST /users/{user_id}/qa
{
  "question": "Thuốc kháng sinh nào phù hợp?",
  "answer": "Dựa trên tình trạng...",
  "clinical_context": "Bệnh nhân có tiền sử dị ứng penicillin"  // optional
}
```

### Query Memory (with AI answer)
```
POST /users/{user_id}/query
{
  "question": "Bệnh nhân có tiền sử bệnh gì?"
}

Response:
{
  "answer": "Bệnh nhân có tiền sử dị ứng penicillin...",
  "confidence": "high",
  "contexts_used": 3
}
```

### Get Relevant Context (for RAG)
```
POST /users/{user_id}/context
{
  "question": "Thuốc nào đã được kê?"
}

Response:
{
  "context": "=== KÝ ỨC DÀI HẠN ===\n[Ký ức 1]\nNội dung: ...",
  "memory_count": 3
}
```

### Retrieve Raw Memories
```
POST /users/{user_id}/retrieve
{
  "query": "thuốc kháng sinh",
  "limit": 10
}
```

### Get Memory Stats
```
GET /users/{user_id}/stats

Response:
{
  "total_entries": 42,
  "topics": ["Thuốc kháng sinh", "Điều trị"],
  "persons": ["Bác sĩ A", "Bệnh nhân X"]
}
```

### List All Memories
```
GET /users/{user_id}/memories
```

### Clear All Memories
```
DELETE /users/{user_id}/memories
```

## Authentication

If `SIMPLEMEM_API_SECRET` is set, include the header:
```
X-API-Key: your-secret-key
```

## Integration with VietDoc-Analyzer

Configure in VietDoc-Analyzer's `.env`:

```env
SIMPLEMEM_API_URL=http://localhost:8100
SIMPLEMEM_API_SECRET=  # If using auth
```

## Docker (Optional)

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8100
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8100"]
```

```bash
docker build -t simplemem-server .
docker run -p 8100:8100 --env-file .env simplemem-server
```

## License

MIT License
