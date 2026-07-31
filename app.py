from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import rag as rag
import multi_agent as multi_agent


app = FastAPI(title="Document Q&A API", version="1.0")


class DocumentInfo(BaseModel):
    id: int
    filename: str
    total_pages: int
    total_chunks: int


class UploadResponse(BaseModel):
    message: str
    document: DocumentInfo


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]


class DeleteResponse(BaseModel):
    message: str
    id: int


class ChatRequest(BaseModel):
    message: str


class SourceCitation(BaseModel):
    filename: str
    page: int
    preview: str


class ChatResponse(BaseModel):
    answer: str
    summary: str
    details: List[str]
    sources: List[SourceCitation]
    answered_from_documents: bool
    agent_used: str = ""  # which agent answered (rag_agent or web_search_agent)


@app.post("/upload-document", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail=f"'{file.filename}' is not a PDF.")

    try:
        contents = await file.read()
        doc_info = rag.upload_and_index_document(file.filename, contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {e}")

    return UploadResponse(
        message="Document uploaded and indexed successfully.",
        document=DocumentInfo(
            id=doc_info["id"],
            filename=doc_info["filename"],
            total_pages=doc_info["total_pages"],
            total_chunks=doc_info["total_chunks"],
        ),
    )


@app.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    docs_data = rag.get_documents_list()
    docs = [
        DocumentInfo(
            id=d["id"],
            filename=d["filename"],
            total_pages=d["total_pages"],
            total_chunks=d["total_chunks"],
        )
        for d in docs_data
    ]
    return DocumentListResponse(documents=docs)


@app.delete("/documents/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: int):
    success = rag.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Document with id {doc_id} not found.")
    return DeleteResponse(message="Document deleted successfully.", id=doc_id)


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        chat_res = rag.run_chat(payload.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {e}")

    sources = [
        SourceCitation(
            filename=s["filename"],
            page=s["page"],
            preview=s["preview"],
        )
        for s in chat_res["sources"]
    ]

    return ChatResponse(
        answer=chat_res["answer"],
        summary=chat_res["summary"],
        details=chat_res.get("details", []),
        sources=sources,
        answered_from_documents=chat_res["answered_from_documents"],
    )


# new: multi-agent endpoint -- router decides between rag and web search automatically
@app.post("/ask", response_model=ChatResponse)
async def ask(payload: ChatRequest):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        result = multi_agent.run(payload.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {e}")

    sources = [
        SourceCitation(
            filename=s["filename"],
            page=s["page"],
            preview=s["preview"],
        )
        for s in result["sources"]
    ]

    return ChatResponse(
        answer=result["answer"],
        summary=result["answer"],
        details=[],
        sources=sources,
        answered_from_documents=result["answered_from_documents"],
        agent_used=result.get("agent_used", ""),
    )


@app.post("/clear-history")
async def clear_history():
    rag.clear_conversation_history()
    return {"message": "Conversation history cleared."}