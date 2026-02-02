"""
SimpleMem REST API Server
==========================
A FastAPI wrapper around SimpleMem for long-term memory management.
Provides HTTP REST API for Node.js/TypeScript backends to integrate.

Usage:
    uvicorn server:app --host 0.0.0.0 --port 8100 --reload
"""

import os
from datetime import datetime
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =============================================================================
# Configuration (BEFORE importing SimpleMem)
# =============================================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")

# Embedding configuration (Voyage AI)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "voyage-3-large")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
EMBEDDING_BINDING_HOST = os.getenv("EMBEDDING_BINDING_HOST", "https://api.voyageai.com/v1")
EMBEDDING_BINDING_API_KEY = os.getenv("EMBEDDING_BINDING_API_KEY", "")

DB_PATH = os.getenv("SIMPLEMEM_DB_PATH", "./simplemem_data")
API_SECRET = os.getenv("SIMPLEMEM_API_SECRET", "")  # Optional API key for auth
SERVER_PORT = int(os.getenv("SIMPLEMEM_PORT", "8100"))

# =============================================================================
# Voyage AI Embedding Model (patch BEFORE importing SimpleMem)
# =============================================================================

class VoyageEmbeddingModel:
    """
    Voyage AI embedding model that replaces SimpleMem's default Qwen model.
    Must be created BEFORE SimpleMem is imported to avoid loading Qwen.
    """
    
    def __init__(self):
        import httpx
        self.client = httpx.Client(timeout=30.0)
        self.api_key = EMBEDDING_BINDING_API_KEY
        self.base_url = EMBEDDING_BINDING_HOST
        self.model_name = EMBEDDING_MODEL
        self.dimension = EMBEDDING_DIM
        self.model_type = "voyage"
        self.supports_query_prompt = True
        self.model = None  # Not used but SimpleMem may check for it
        print(f"[Voyage] Initialized: model={self.model_name}, dim={self.dimension}")
    
    def encode(self, texts: List[str], **kwargs) -> Any:
        """Encode texts using Voyage AI API"""
        import numpy as np
        if not texts:
            return np.array([])
        
        # Handle single string
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            response = self.client.post(
                f"{self.base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model_name,
                    "input": texts,
                    "input_type": kwargs.get("input_type", "document")
                }
            )
            response.raise_for_status()
            data = response.json()
            embeddings = [item["embedding"] for item in data["data"]]
            return np.array(embeddings, dtype=np.float32)
        except Exception as e:
            print(f"[Voyage] Error: {e}")
            raise
    
    def encode_single(self, text: str, is_query: bool = False) -> Any:
        """Encode a single text"""
        import numpy as np
        input_type = "query" if is_query else "document"
        result = self.encode([text], input_type=input_type)
        return result[0] if len(result) > 0 else np.zeros(self.dimension)
    
    def encode_documents(self, texts: List[str]) -> Any:
        """Encode documents"""
        return self.encode(texts, input_type="document")
    
    def encode_queries(self, texts: List[str]) -> Any:
        """Encode queries"""
        return self.encode(texts, input_type="query")
    
    def get_sentence_embedding_dimension(self) -> int:
        """Return embedding dimension"""
        return self.dimension


# Monkey-patch SimpleMem's EmbeddingModel BEFORE importing SimpleMemSystem
# This prevents loading the heavy Qwen model
def _patch_simplemem_embedding():
    """Replace SimpleMem's EmbeddingModel with Voyage AI version in ALL modules"""
    
    # Create a patched EmbeddingModel class
    class PatchedEmbeddingModel(VoyageEmbeddingModel):
        def __init__(self, model_name=None, use_optimization=True):
            super().__init__()
            print(f"[SimpleMem] Using Voyage AI instead of {model_name or 'default Qwen'}")
    
    # Patch in all modules that import EmbeddingModel
    import simplemem.utils.embedding as embedding_module
    import simplemem.utils as utils_module
    import simplemem.database.vector_store as vector_store_module
    import simplemem.system as system_module
    
    embedding_module.EmbeddingModel = PatchedEmbeddingModel
    utils_module.EmbeddingModel = PatchedEmbeddingModel
    vector_store_module.EmbeddingModel = PatchedEmbeddingModel
    system_module.EmbeddingModel = PatchedEmbeddingModel
    
    print("[SimpleMem] Patched EmbeddingModel in all modules to use Voyage AI")

# Apply patch before importing SimpleMemSystem
_patch_simplemem_embedding()

# NOW import SimpleMem (it will use our patched EmbeddingModel)
from simplemem import SimpleMemSystem

DB_PATH = os.getenv("SIMPLEMEM_DB_PATH", "./simplemem_data")
API_SECRET = os.getenv("SIMPLEMEM_API_SECRET", "")  # Optional API key for auth
SERVER_PORT = int(os.getenv("SIMPLEMEM_PORT", "8100"))

# =============================================================================
# Pydantic Models
# =============================================================================

class DialogueInput(BaseModel):
    speaker: str = Field(..., description="Speaker name (e.g., 'User', 'Assistant')")
    content: str = Field(..., description="Dialogue content")
    timestamp: Optional[str] = Field(None, description="ISO 8601 timestamp")

class DialogueBatchInput(BaseModel):
    dialogues: List[DialogueInput]

class QueryInput(BaseModel):
    question: str = Field(..., description="Question to ask the memory system")

class RetrieveInput(BaseModel):
    query: str = Field(..., description="Query to search for relevant memories")
    limit: int = Field(10, description="Maximum number of memories to retrieve")

class QAPairInput(BaseModel):
    question: str
    answer: str
    clinical_context: Optional[str] = None

class MemoryEntry(BaseModel):
    entry_id: str
    lossless_restatement: str
    keywords: List[str]
    timestamp: Optional[str] = None
    location: Optional[str] = None
    persons: List[str] = []
    entities: List[str] = []
    topic: Optional[str] = None

class MemoryStats(BaseModel):
    total_entries: int
    topics: List[str]
    persons: List[str]

class QueryResponse(BaseModel):
    answer: str
    confidence: str
    contexts_used: int

class RetrieveResponse(BaseModel):
    memories: List[MemoryEntry]
    total: int

class ContextResponse(BaseModel):
    context: str
    memory_count: int

# =============================================================================
# Vietnamese Healthcare Domain Prompts (Monkey-patch for SimpleMem)
# =============================================================================

def build_vietnamese_extraction_prompt(self, dialogue_text: str, dialogue_ids, context: str) -> str:
    """
    Vietnamese extraction prompt for Healthcare domain.
    This replaces SimpleMem's default English prompt.
    Only extracts important personal/health information FROM USER'S QUESTIONS.
    """
    return f"""
Nhiệm vụ của bạn là trích xuất thông tin CÁ NHÂN QUAN TRỌNG **từ câu hỏi/phát biểu của NGƯỜI DÙNG** trong cuộc hội thoại y tế sau.

{context}

[Cuộc hội thoại hiện tại]
{dialogue_text}

[NGUYÊN TẮC QUAN TRỌNG]
⚠️ **CHỈ TRÍCH XUẤT THÔNG TIN TỪ CÂU NÓI CỦA NGƯỜI DÙNG (User)** - KHÔNG lấy từ câu trả lời của Trợ lý (Assistant)
⚠️ Thông tin cá nhân thường xuất hiện khi user tự giới thiệu hoàn cảnh trong câu hỏi

[CHỈ LƯU CÁC LOẠI THÔNG TIN SAU (nếu USER đề cập)]
1. **Thông tin cá nhân**: Tên, tuổi, giới tính, nghề nghiệp, địa chỉ
2. **Tình trạng sức khỏe**: Bệnh đang mắc (u não, tiểu đường, ung thư...), triệu chứng, dị ứng
3. **Thân nhân**: Vợ/chồng/con/cha mẹ (tuổi, sức khỏe, là liệt sĩ/thương binh...)
4. **Bảo hiểm y tế**: Loại BHYT, đối tượng hưởng, nơi đăng ký KCB

[KHÔNG LƯU]
- Câu trả lời/hướng dẫn của Trợ lý (Assistant) - đã có trong knowledge base
- Câu chào hỏi, cảm ơn
- Câu hỏi chung không chứa thông tin cá nhân

[Ví dụ - Trích xuất đúng]
Hội thoại:
[2026-01-15] User: Tôi bị u não, vợ tôi là liệt sĩ, muốn hỏi về quyền lợi BHYT
[2026-01-15] Assistant: Theo quy định, bạn được hưởng 100% chi phí KCB...

Output (chỉ lấy từ User):
```json
[
  {{
    "lossless_restatement": "Người dùng đang bị bệnh u não.",
    "keywords": ["u não", "bệnh"],
    "timestamp": "2026-01-15T00:00:00",
    "location": null,
    "persons": ["người dùng"],
    "entities": ["u não"],
    "topic": "Bệnh lý của người dùng"
  }},
  {{
    "lossless_restatement": "Vợ của người dùng là liệt sĩ.",
    "keywords": ["vợ", "liệt sĩ"],
    "timestamp": null,
    "location": null,
    "persons": ["vợ người dùng"],
    "entities": ["liệt sĩ"],
    "topic": "Thân nhân liệt sĩ"
  }}
]
```

[Định dạng Output - TIẾNG VIỆT]
```json
[
  {{
    "lossless_restatement": "Câu hoàn chỉnh TIẾNG VIỆT (đầy đủ chủ ngữ)",
    "keywords": ["từ_khóa"],
    "timestamp": "YYYY-MM-DDTHH:MM:SS hoặc null",
    "location": "địa điểm hoặc null",
    "persons": ["tên_người"],
    "entities": ["bệnh", "cơ_sở_y_tế"],
    "topic": "chủ đề ngắn gọn"
  }}
]
```

Nếu KHÔNG có thông tin cá nhân từ User, trả về: []

Xử lý cuộc hội thoại. Chỉ trả về JSON.
"""


VIETNAMESE_SYSTEM_MESSAGE = "Bạn là trợ lý trích xuất thông tin y tế. Chỉ trích xuất thông tin CÁ NHÂN từ câu nói của NGƯỜI DÙNG, KHÔNG lấy từ câu trả lời của trợ lý. Output JSON tiếng Việt."


# =============================================================================
# SimpleMem Instance Manager (Multi-tenant by user_id)
# =============================================================================

class SimpleMemManager:
    """
    Manages SimpleMem instances for multiple users.
    Each user gets their own table in the database for isolation.
    EmbeddingModel is already patched to use Voyage AI at module level.
    """
    
    def __init__(self):
        self._instances: Dict[str, SimpleMemSystem] = {}
        self._config_set = False
        
    def _ensure_config(self):
        """Validate configuration"""
        if not self._config_set:
            if not OPENAI_API_KEY:
                raise RuntimeError("OPENAI_API_KEY environment variable is required")
            if not EMBEDDING_BINDING_API_KEY:
                raise RuntimeError("EMBEDDING_BINDING_API_KEY is required for Voyage AI")
            
            self._config_set = True
            print(f"[SimpleMem] Config: LLM={LLM_MODEL}, Embedding={EMBEDDING_MODEL}, DB={DB_PATH}")
    
    def get_instance(self, user_id: str) -> SimpleMemSystem:
        """
        Get or create SimpleMem instance for a user.
        Each user has their own table for data isolation.
        EmbeddingModel already patched to Voyage AI at import time.
        """
        self._ensure_config()
        
        if user_id not in self._instances:
            table_name = f"user_{user_id}_memories"
            print(f"[SimpleMem] Creating instance for user {user_id} (table: {table_name})")
            
            # Create instance - EmbeddingModel is already patched to use Voyage AI
            # Disable planning and reflection for faster ask()
            instance = SimpleMemSystem(
                api_key=OPENAI_API_KEY,
                base_url=OPENAI_BASE_URL,
                model=LLM_MODEL,
                db_path=DB_PATH,
                table_name=table_name,
                clear_db=False,
                enable_planning=False,
                enable_reflection=False,
                max_reflection_rounds=0,
            )
            
            # Monkey-patch Vietnamese extraction prompt for healthcare domain
            if hasattr(instance, 'memory_builder'):
                import types
                instance.memory_builder._build_extraction_prompt = types.MethodType(
                    build_vietnamese_extraction_prompt, 
                    instance.memory_builder
                )
                print(f"[SimpleMem] Patched Vietnamese healthcare prompt for user {user_id}")
            
            self._instances[user_id] = instance
        
        return self._instances[user_id]
    
    def clear_user_data(self, user_id: str) -> bool:
        """Clear all memories for a user"""
        try:
            if user_id in self._instances:
                # Clear the vector store
                self._instances[user_id].vector_store.clear()
                # Remove instance to force re-creation
                del self._instances[user_id]
            else:
                # Create instance just to clear it
                instance = self.get_instance(user_id)
                instance.vector_store.clear()
                del self._instances[user_id]
            
            print(f"[SimpleMem] Cleared all data for user {user_id}")
            return True
        except Exception as e:
            print(f"[SimpleMem] Error clearing data for user {user_id}: {e}")
            return False

# Global manager instance
mem_manager = SimpleMemManager()

# =============================================================================
# FastAPI App
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler"""
    print("=" * 60)
    print("SimpleMem REST API Server Starting...")
    print(f"  - Database Path: {DB_PATH}")
    print(f"  - LLM Model: {LLM_MODEL}")
    print(f"  - Embedding Model: {EMBEDDING_MODEL}")
    print("=" * 60)
    yield
    print("SimpleMem Server shutting down...")

app = FastAPI(
    title="SimpleMem API",
    description="Long-term memory service for LLM agents using SimpleMem",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# Authentication Dependency
# =============================================================================

async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """Optional API key verification"""
    if API_SECRET and x_api_key != API_SECRET:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return True

# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "simplemem-server",
        "timestamp": datetime.now().isoformat(),
    }

@app.post("/users/{user_id}/dialogues", dependencies=[Depends(verify_api_key)])
async def add_dialogue(user_id: str, dialogue: DialogueInput):
    """
    Add a single dialogue to user's memory.
    SimpleMem will automatically:
    - Extract atomic facts
    - Resolve coreferences (pronouns -> names)
    - Anchor relative timestamps to absolute
    """
    try:
        system = mem_manager.get_instance(user_id)
        
        timestamp = dialogue.timestamp or datetime.now().isoformat()
        system.add_dialogue(dialogue.speaker, dialogue.content, timestamp)
        system.finalize()
        
        return {
            "success": True,
            "message": f"Dialogue added for user {user_id}",
        }
    except Exception as e:
        print(f"[SimpleMem] Error adding dialogue: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/users/{user_id}/dialogues/batch", dependencies=[Depends(verify_api_key)])
async def add_dialogues_batch(user_id: str, batch: DialogueBatchInput):
    """Add multiple dialogues to user's memory in batch"""
    try:
        system = mem_manager.get_instance(user_id)
        
        for d in batch.dialogues:
            timestamp = d.timestamp or datetime.now().isoformat()
            system.add_dialogue(d.speaker, d.content, timestamp)
        
        system.finalize()
        
        return {
            "success": True,
            "entries_added": len(batch.dialogues),
            "message": f"Added {len(batch.dialogues)} dialogues for user {user_id}",
        }
    except Exception as e:
        print(f"[SimpleMem] Error adding batch: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/users/{user_id}/qa", dependencies=[Depends(verify_api_key)])
async def store_qa_pair(user_id: str, qa: QAPairInput):
    """
    Store a Q&A pair as memory.
    Convenience endpoint for storing conversation turns.
    """
    try:
        system = mem_manager.get_instance(user_id)
        timestamp = datetime.now().isoformat()
        
        # Add clinical context if provided
        if qa.clinical_context:
            system.add_dialogue("User", f"[Bối cảnh: {qa.clinical_context}]", timestamp)
        
        # Add question
        system.add_dialogue("User", qa.question, timestamp)
        
        # Add answer (truncate if too long)
        answer = qa.answer[:3000] + "..." if len(qa.answer) > 3000 else qa.answer
        system.add_dialogue("Assistant", answer, timestamp)
        
        system.finalize()
        
        return {
            "success": True,
            "message": f"Q&A pair stored for user {user_id}",
        }
    except Exception as e:
        print(f"[SimpleMem] Error storing Q&A: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/users/{user_id}/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
async def query_memory(user_id: str, query: QueryInput):
    """
    Query memories and generate AI-synthesized answer.
    Uses planning + hybrid retrieval + reflection for best results.
    """
    try:
        system = mem_manager.get_instance(user_id)
        
        # Check if there are any memories
        memories = system.get_all_memories()
        if not memories:
            return QueryResponse(
                answer="",
                confidence="low",
                contexts_used=0,
            )
        
        # Use SimpleMem's ask method
        answer = system.ask(query.question)
        
        return QueryResponse(
            answer=answer,
            confidence="high" if answer else "low",
            contexts_used=len(memories),
        )
    except Exception as e:
        print(f"[SimpleMem] Error querying: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/users/{user_id}/retrieve", response_model=RetrieveResponse, dependencies=[Depends(verify_api_key)])
async def retrieve_memories(user_id: str, retrieve: RetrieveInput):
    """
    Retrieve relevant memory entries (raw data).
    Useful for providing context to RAG without generating answer.
    """
    try:
        system = mem_manager.get_instance(user_id)
        
        # Use hybrid retriever to get relevant contexts
        contexts = system.hybrid_retriever.retrieve(retrieve.query)
        
        # Convert to response format
        memories = []
        for ctx in contexts[:retrieve.limit]:
            memories.append(MemoryEntry(
                entry_id=ctx.entry_id if hasattr(ctx, 'entry_id') else str(id(ctx)),
                lossless_restatement=ctx.lossless_restatement if hasattr(ctx, 'lossless_restatement') else str(ctx),
                keywords=ctx.keywords if hasattr(ctx, 'keywords') else [],
                timestamp=ctx.timestamp if hasattr(ctx, 'timestamp') else None,
                location=ctx.location if hasattr(ctx, 'location') else None,
                persons=ctx.persons if hasattr(ctx, 'persons') else [],
                entities=ctx.entities if hasattr(ctx, 'entities') else [],
                topic=ctx.topic if hasattr(ctx, 'topic') else None,
            ))
        
        return RetrieveResponse(
            memories=memories,
            total=len(memories),
        )
    except Exception as e:
        print(f"[SimpleMem] Error retrieving: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/users/{user_id}/context", response_model=ContextResponse, dependencies=[Depends(verify_api_key)])
async def get_relevant_context(user_id: str, query: QueryInput):
    """
    Get formatted context string from relevant memories.
    Uses SimpleMem's ask() method which follows the proper 3-stage pipeline.
    Planning and reflection are disabled at instance level for fast retrieval.
    Also includes raw memory entries for more context.
    """
    try:
        import time
        start_time = time.time()
        
        system = mem_manager.get_instance(user_id)
        
        # Check if there are any memories
        all_memories = system.get_all_memories()
        if not all_memories:
            return ContextResponse(context="", memory_count=0)
        
        # Use SimpleMem's ask() - with planning/reflection disabled at instance level
        synthesized_answer = system.ask(query.question)
        
        elapsed = time.time() - start_time
        print(f"[SimpleMem] ask() for user {user_id}: {elapsed:.2f}s")
        
        # Build context with both synthesized answer AND raw memories
        context_parts = []
        
        # Add synthesized answer first
        if synthesized_answer and synthesized_answer.strip():
            context_parts.append(f"[Tóm tắt liên quan]\n{synthesized_answer}")
        
        # Add raw memory entries for more context
        context_parts.append("\n[Chi tiết ký ức đã lưu]")
        for idx, mem in enumerate(all_memories, 1):
            mem_parts = [f"- Ký ức {idx}:"]
            
            if hasattr(mem, 'lossless_restatement') and mem.lossless_restatement:
                mem_parts.append(f"  Nội dung: {mem.lossless_restatement}")
            
            if hasattr(mem, 'topic') and mem.topic:
                mem_parts.append(f"  Chủ đề: {mem.topic}")
                
            if hasattr(mem, 'persons') and mem.persons:
                mem_parts.append(f"  Liên quan: {', '.join(mem.persons)}")
            
            if hasattr(mem, 'timestamp') and mem.timestamp:
                mem_parts.append(f"  Thời gian: {mem.timestamp}")
            
            context_parts.append("\n".join(mem_parts))
        
        formatted_context = f"=== KÝ ỨC DÀI HẠN VỀ NGƯỜI DÙNG ===\n{chr(10).join(context_parts)}\n=== KẾT THÚC KÝ ỨC ==="
        
        return ContextResponse(
            context=formatted_context,
            memory_count=len(all_memories),
        )
    except Exception as e:
        print(f"[SimpleMem] Error getting context: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/users/{user_id}/stats", response_model=MemoryStats, dependencies=[Depends(verify_api_key)])
async def get_memory_stats(user_id: str):
    """Get memory statistics for a user"""
    try:
        system = mem_manager.get_instance(user_id)
        memories = system.get_all_memories()
        
        # Extract unique topics and persons
        topics = set()
        persons = set()
        
        for mem in memories:
            if hasattr(mem, 'topic') and mem.topic:
                topics.add(mem.topic)
            if hasattr(mem, 'persons') and mem.persons:
                persons.update(mem.persons)
        
        return MemoryStats(
            total_entries=len(memories),
            topics=list(topics),
            persons=list(persons),
        )
    except Exception as e:
        print(f"[SimpleMem] Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/users/{user_id}/memories", dependencies=[Depends(verify_api_key)])
async def clear_memories(user_id: str):
    """
    Clear all memories for a user.
    WARNING: This is irreversible!
    """
    try:
        success = mem_manager.clear_user_data(user_id)
        
        if success:
            return {"success": True, "message": f"Cleared all memories for user {user_id}"}
        else:
            raise HTTPException(status_code=500, detail="Failed to clear memories")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[SimpleMem] Error clearing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/users/{user_id}/memories", dependencies=[Depends(verify_api_key)])
async def list_all_memories(user_id: str):
    """List all memories for a user (for debugging)"""
    try:
        system = mem_manager.get_instance(user_id)
        memories = system.get_all_memories()
        
        return {
            "user_id": user_id,
            "total": len(memories),
            "memories": [
                {
                    "entry_id": mem.entry_id if hasattr(mem, 'entry_id') else str(id(mem)),
                    "lossless_restatement": mem.lossless_restatement if hasattr(mem, 'lossless_restatement') else str(mem),
                    "keywords": mem.keywords if hasattr(mem, 'keywords') else [],
                    "timestamp": mem.timestamp if hasattr(mem, 'timestamp') else None,
                    "topic": mem.topic if hasattr(mem, 'topic') else None,
                }
                for mem in memories
            ],
        }
    except Exception as e:
        print(f"[SimpleMem] Error listing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=SERVER_PORT,
        reload=True,
    )
