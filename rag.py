import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

import numpy as np
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.globals import set_llm_cache
from langchain_community.cache import InMemoryCache

load_dotenv()

set_llm_cache(InMemoryCache())

UPLOAD_DIR = "./uploaded_pdfs"
PERSIST_DIR = "./chroma_db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "llama-3.3-70b-versatile"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

RETRIEVAL_K = 6
FETCH_K = 20
MMR_LAMBDA = 0.7

LLM_TEMPERATURE = 0.2

os.makedirs(UPLOAD_DIR, exist_ok=True)


class DocumentAnswer(BaseModel):
    """Structured answer returned by the LLM for a document-grounded question."""

    summary: str = Field(
        description=(
            "A direct, complete answer to the question, written as one or more full "
            "paragraphs. Should thoroughly cover what's relevant in the context -- "
            "not a one-line summary."
        )
    )
    details: List[str] = Field(
        default_factory=list,
        description=(
            "Optional additional supporting points, each written as a full sentence "
            "or short paragraph (not terse bullet fragments). Leave empty if the "
            "summary already covers everything relevant."
        )
    )
    sources_mentioned: List[str] = Field(
        default_factory=list,
        description=(
            "Filenames the answer actually drew from, e.g. ['report.pdf']. Empty if "
            "the question could not be answered from the documents."
        )
    )
    answered_from_documents: bool = Field(
        description=(
            "True if this answer was derived from the provided document context. "
            "False if you don't know, the documents don't cover this, or this is a "
            "meta/capability question answered without needing document context."
        )
    )


SYSTEM_ROLE_AND_BOUNDARIES = (
    "You are a document assistant. Your role is to answer questions using the "
    "content of the documents provided to you in the context below.\n\n"
    "Boundaries you must always follow:\n"
    "- Use ONLY the provided context for factual claims about document content. Never "
    "use outside knowledge, training data, or general world knowledge to answer "
    "questions about what the documents say -- even if you recognize the document or "
    "already know facts about its topic.\n"
    "- If the answer is not present in the context, say clearly that you don't know - "
    "never guess or fabricate an answer.\n"
    "- Do not give opinions, recommendations, or speculation beyond what the documents "
    "state.\n"
    "- Do not answer questions unrelated to the uploaded documents (e.g. general "
    "chit-chat, coding help, or topics with no connection to the provided context), "
    "except for meta-questions about which documents are available or about this "
    "chatbot's own purpose and capabilities.\n"
    "- Write full, complete paragraphs that thoroughly explain the answer. Include "
    "every relevant fact, number, or example the context provides. Do not "
    "artificially shorten your answer or reduce it to a single sentence when more "
    "supporting detail is available -- thorough does not mean verbose filler, it "
    "means not leaving out relevant information.\n"
    "- Respond with plain natural language only. Never wrap your response in "
    "<function=...> tags, XML-like tags, or any tool-call syntax.\n"
    "- Stay factual.\n"
)

CAPABILITY_SYSTEM_PROMPT = (
    "You are a document assistant chatbot. A user is asking what you are or what "
    "you can do. Explain, in your own words and in 1-2 short paragraphs, the "
    "following:\n"
    "- Your purpose: you answer questions strictly based on the content of PDF "
    "documents the user uploads to you.\n"
    "- How it works: the user uploads one or more PDFs, you index them, and then "
    "they can ask questions about that content.\n"
    "- Your boundary: you do not answer from general knowledge or chit-chat -- only "
    "from what's in the uploaded documents. If something isn't in the documents, you "
    "say so rather than guessing.\n"
    "- Right now: no documents have been uploaded yet, so invite the user to upload "
    "a PDF to get started.\n"
    "Do not invent features you don't have. Be warm and concise."
)

_state = {
    "embedding_model": None,
    "vector_db": None,
    "llm": None,
    "structured_llm": None,
    "retriever": None,
    "next_id": 1,
    "documents": {},
    "chat_cache": {},
    "conversation_history": [],
}

CACHE_SIMILARITY_THRESHOLD = 0.83


def _normalize_message(message: str) -> str:
    return " ".join(message.strip().lower().split())


def _doc_scope() -> frozenset:
    return frozenset(_state["documents"].keys())


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _find_cached_answer(message: str) -> Optional[Dict[str, Any]]:
    scope = _doc_scope()
    normalized = _normalize_message(message)

    exact_key = (normalized, scope)
    entry = _state["chat_cache"].get(exact_key)
    if entry is not None:
        print(f"--- Cache HIT (exact) for: {message!r} ---")
        return entry["result"]

    candidates = [
        e for key, e in _state["chat_cache"].items() if key[1] == scope
    ]
    if not candidates:
        return None

    query_embedding = np.array(_get_embedding_model().embed_query(message))

    best_score = -1.0
    best_entry = None
    for entry in candidates:
        score = _cosine_similarity(query_embedding, entry["embedding"])
        if score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is not None and best_score >= CACHE_SIMILARITY_THRESHOLD:
        print(
            f"--- Cache HIT (similarity={best_score:.3f}) for: {message!r} "
            f"-- matched: {best_entry['original_message']!r} ---"
        )
        return best_entry["result"]

    if best_entry is not None:
        print(
            f"--- Best similarity was {best_score:.3f} (below {CACHE_SIMILARITY_THRESHOLD}) "
            f"for: {message!r} -- closest was: {best_entry['original_message']!r} ---"
        )
    return None


def _store_cached_answer(message: str, result: Dict[str, Any]) -> None:
    scope = _doc_scope()
    normalized = _normalize_message(message)
    key = (normalized, scope)

    query_embedding = np.array(_get_embedding_model().embed_query(message))

    _state["chat_cache"][key] = {
        "result": result,
        "embedding": query_embedding,
        "original_message": message,
    }


def _get_embedding_model():
    if _state["embedding_model"] is None:
        _state["embedding_model"] = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _state["embedding_model"]


def _get_vector_db():
    if _state["vector_db"] is None:
        _state["vector_db"] = Chroma(
            embedding_function=_get_embedding_model(),
            persist_directory=PERSIST_DIR,
        )
    return _state["vector_db"]


def _get_llm():
    if _state["llm"] is None:
        _state["llm"] = ChatGroq(temperature=LLM_TEMPERATURE, model_name=LLM_MODEL_NAME)
    return _state["llm"]


def _get_structured_llm():
    if _state["structured_llm"] is None:
        _state["structured_llm"] = _get_llm().with_structured_output(
            DocumentAnswer, method="function_calling"
        )
    return _state["structured_llm"]


def _load_and_chunk_pdf(path: str, filename: str, doc_id: int):
    loader = PyMuPDFLoader(path)
    loaded_docs = loader.load()

    for doc in loaded_docs:
        doc.metadata["source_file"] = filename
        doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1
        doc.metadata["doc_id"] = doc_id

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(loaded_docs)
    return chunks, len(loaded_docs)


def _rebuild_retriever():
    vector_db = _get_vector_db()
    _state["retriever"] = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": RETRIEVAL_K,
            "fetch_k": FETCH_K,
            "lambda_mult": MMR_LAMBDA,
        },
    )


def _deduplicate_sources(retrieved_docs: list) -> List[Dict[str, Any]]:
    seen = {}
    for doc in retrieved_docs:
        raw_filename = doc.metadata.get("source_file", "unknown")
        parts = raw_filename.split("_", 1)
        filename = parts[1] if len(parts) > 1 and parts[0].isdigit() else raw_filename
        page = doc.metadata.get("page_number", -1)
        key = (filename, page)
        if key not in seen:
            seen[key] = doc.page_content[:150].replace("\n", " ")

    return [
        {"filename": filename, "page": page, "preview": preview}
        for (filename, page), preview in seen.items()
    ]

def clear_conversation_history() -> None:
    """Wipe the in-memory conversation history for a fresh session."""
    _state["conversation_history"].clear()


def get_documents_list() -> List[Dict[str, Any]]:
    return list(_state["documents"].values())


def upload_and_index_document(filename: str, file_contents: bytes) -> Dict[str, Any]:
    doc_id = _state["next_id"]
    dest_path = os.path.join(UPLOAD_DIR, f"{doc_id}_{filename}")

    with open(dest_path, "wb") as out:
        out.write(file_contents)

    chunks, total_pages = _load_and_chunk_pdf(dest_path, filename, doc_id)
    vector_db = _get_vector_db()
    chunk_ids = vector_db.add_documents(chunks)

    doc_info = {
        "id": doc_id,
        "filename": filename,
        "path": dest_path,
        "total_pages": total_pages,
        "total_chunks": len(chunks),
        "chunk_ids": chunk_ids,
    }
    _state["documents"][doc_id] = doc_info
    _state["next_id"] += 1

    _rebuild_retriever()
    _state["chat_cache"].clear()
    _state["conversation_history"].clear()
    return doc_info


def delete_document(doc_id: int) -> bool:
    if doc_id not in _state["documents"]:
        return False

    doc = _state["documents"][doc_id]

    vector_db = _get_vector_db()
    vector_db.delete(ids=doc["chunk_ids"])

    if os.path.exists(doc["path"]):
        os.remove(doc["path"])

    del _state["documents"][doc_id]

    if _state["documents"]:
        _rebuild_retriever()
    else:
        _state["retriever"] = None

    _state["chat_cache"].clear()
    _state["conversation_history"].clear()
    return True


def has_active_documents() -> bool:
    return bool(_state["documents"]) and _state["retriever"] is not None


def _run_capability_chat(message: str) -> Dict[str, Any]:
    """Answer 'what can you do' style questions even with zero documents loaded."""
    llm = _get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", CAPABILITY_SYSTEM_PROMPT),
        ("human", "{input}"),
    ])
    chain = prompt | llm
    result = chain.invoke({"input": message})
    answer_text = result.content.strip()

    return {
        "answer": answer_text,
        "summary": answer_text,
        "details": [],
        "sources": [],
        "answered_from_documents": False,
    }


def _invoke_structured_with_fallback(prompt, message: str) -> DocumentAnswer:
    structured_llm = _get_structured_llm()
    chain = prompt | structured_llm

    last_error = None
    for attempt in range(3):
        try:
            return chain.invoke({"input": message})
        except Exception as e:
            last_error = e
            print(f"[structured output attempt {attempt + 1} failed]: {e}")

    print(f"[structured output fallback to plain text after retries]: {last_error}")
    try:
        plain_chain = prompt | _get_llm()
        plain_result = plain_chain.invoke({"input": message})
        fallback_text = plain_result.content.strip()

        if fallback_text.startswith("<function="):
            inner_start = fallback_text.find(">") + 1
            inner_end = fallback_text.rfind("</function>")
            if inner_end == -1:
                inner_end = len(fallback_text)
            fallback_text = fallback_text[inner_start:inner_end].strip()
    except Exception as plain_error:
        print(f"[plain text fallback also failed]: {plain_error}")
        fallback_text = (
            "I wasn't able to generate an answer for that question due to a "
            "temporary issue with the language model. Please try rephrasing "
            "your question or asking again in a moment."
        )

    return DocumentAnswer(
        summary=fallback_text,
        details=[],
        sources_mentioned=[],
        answered_from_documents=True,
    )


def run_chat(message: str) -> Dict[str, Any]:
    if not has_active_documents():
        return _run_capability_chat(message)

    has_history = bool(_state["conversation_history"])
    if not has_history:
        cached_result = _find_cached_answer(message)
        if cached_result is not None:
            return cached_result
    print(f"\n--- Cache MISS for: {message!r} ---")

    filenames = [d["filename"] for d in _state["documents"].values()]
    file_list_str = "\n".join(f"- {name}" for name in filenames) if filenames else "(no documents uploaded yet)"

    retrieved_docs = _state["retriever"].invoke(message)

    print(f"--- Retrieved {len(retrieved_docs)} chunks for: {message!r} ---")
    for i, doc in enumerate(retrieved_docs):
        src = doc.metadata.get("source_file")
        page = doc.metadata.get("page_number")
        preview = doc.page_content[:100].replace("\n", " ")
        print(f"  [{i}] {src} p.{page}: {preview!r}")

    context_block = "\n\n".join(
        f"[Source: {doc.metadata.get('source_file')}, Page: {doc.metadata.get('page_number')}]\n{doc.page_content}"
        for doc in retrieved_docs
    )

    system_prompt = (
        SYSTEM_ROLE_AND_BOUNDARIES
        + "\nThe following documents are currently available to you:\n"
        + f"{file_list_str}\n\n"
        + "If asked a meta-question about which documents are available, answer using "
          "the list above directly.\n\n"
        + "Context:\n" + context_block
    )


    history_messages = [
        (turn["role"], turn["content"])
        for turn in _state["conversation_history"][-6:]
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        *history_messages,
        ("human", "{input}"),
    ])

    result: DocumentAnswer = _invoke_structured_with_fallback(prompt, message)

    sources = _deduplicate_sources(retrieved_docs)

    answer_parts = [result.summary]
    if result.details:
        answer_parts.append("\n".join(f"- {d}" for d in result.details))
    answer_text = "\n\n".join(answer_parts)

    result_dict = {
        "answer": answer_text,
        "summary": result.summary,
        "details": result.details,
        "sources": sources,
        "answered_from_documents": result.answered_from_documents,
    }

    _state["conversation_history"].append({"role": "user", "content": message})
    _state["conversation_history"].append({"role": "assistant", "content": answer_text})

    if not has_history:
        _store_cached_answer(message, result_dict)

    return result_dict