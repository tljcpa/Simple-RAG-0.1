from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import shutil

from app.rag import RAGEngine
from app.config import settings, logger

app = FastAPI(title="Simple-RAG", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

engine = RAGEngine()

class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str
    contexts: List[str]

@app.get("/")
async def root():
    return FileResponse("static/index.html")

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename.endswith(".txt"):
        raise HTTPException(400, "Only .txt files are supported")
    
    save_path = settings.DOCS_DIR / file.filename
    try:
        content_bytes = await file.read()
        
        text = ""
        decoded = False
        
        # Try UTF-8-SIG (Windows), UTF-8, then GBK
        for encoding in ["utf-8-sig", "utf-8", "gbk"]:
            try:
                text = content_bytes.decode(encoding)
                decoded = True
                break
            except UnicodeDecodeError:
                continue
        
        if not decoded:
            raise HTTPException(400, "Encoding Error: Use UTF-8 or GBK.")
            
        # 先做去重判断：如果内容 hash 已存在，直接返回 duplicate，不写盘也不入库
        result = engine.add_document(file.filename, text)

        if result["status"] == "duplicate":
            # 重复文件不重复入库，提示命中的是哪个已有文档
            return {
                "status": "duplicate",
                "chunks_added": 0,
                "message": f"内容重复，已存在文档：{result['filename']}"
            }

        # 非重复才把原始文件写到磁盘
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(text)

        return {"status": "success", "chunks_added": result["chunks_added"]}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(500, str(e))

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")
    
    result = engine.chat(req.query)
    return ChatResponse(answer=result['answer'], contexts=result['contexts'])

@app.get("/api/documents")
async def list_documents():
    # 返回已上传文档列表（文件名、上传时间、片段数、内容 hash）
    return {"documents": engine.list_documents()}

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    # 删除指定文档及其向量
    ok = engine.delete_document(filename)
    if not ok:
        raise HTTPException(404, "Document not found")
    return {"status": "success", "deleted": filename}

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "docs_count": len(engine.chunks) if engine.chunks else 0,
        "documents_count": len(engine.documents)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)