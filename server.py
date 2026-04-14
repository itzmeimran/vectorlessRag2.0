"""
FastAPI service providing a vectorless RAG pipeline using LangChain.

This module implements an in‑memory page index over arbitrary data sources.  Ingest
functions accept various formats—plain text, JSON, files (PDF, Word, CSV, Excel,
ODF), webpages, SQL queries and MongoDB queries—and normalise them into pages.
A BM25 lexical index (from the ``rank_bm25`` package) enables keyword search
without any embedding or vector store.  A custom LangChain retriever
``PageIndexRetriever`` wraps the BM25 search so that the retrieved pages can be
fed directly into a LangChain retrieval chain along with an LLM to produce
grounded answers.

Example usage:

.. code-block:: bash

   uvicorn vectorless_rag_langchain_server:app --reload

Then POST JSON bodies to the endpoints described below to ingest content, search
for relevant pages, or perform RAG queries.  See the README.md for details.

"""

import json
import os
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi import Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import numpy as np
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# optional dependencies; imported lazily when needed
import pandas as pd  # type: ignore
import io
import requests  # type: ignore
from bs4 import BeautifulSoup  # type: ignore
import docx  # type: ignore
import pypdf  # type: ignore
from sqlalchemy import create_engine, text as sql_text  # type: ignore
from sqlalchemy.engine import Engine  # type: ignore
from pymongo import MongoClient  # type: ignore


class Page(BaseModel):
    """Data structure representing a single page of content."""

    source_id: str
    source_type: str
    page_index: int
    title: str
    locator: Optional[str]
    content: str
    metadata: Dict[str, Any]


class PageIndexStore:
    """Stores pages and provides BM25 retrieval over their content."""

    def __init__(self) -> None:
        self.pages: List[Page] = []
        self.bm25: Optional[BM25Okapi] = None
        self.tokenized_corpus: List[List[str]] = []

    def add_pages(self, new_pages: List[Page]) -> None:
        """Add pages to the store and rebuild the BM25 index."""
        self.pages.extend(new_pages)
        # Tokenise the content of each page for BM25.  A simple whitespace
        # split is used here; in production you might want to use a more
        # sophisticated tokenizer that handles punctuation and multiple languages.
        self.tokenized_corpus = [p.content.lower().split() for p in self.pages]
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Page, float]]:
        """Return the top_k pages for the query along with their scores."""
        if not self.pages:
            return []
        if not self.bm25:
            # rebuild index if it does not exist
            self.tokenized_corpus = [p.content.lower().split() for p in self.pages]
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)  # type: ignore
        # pair each page with its score
        pairs = list(zip(self.pages, scores))
        # sort by score descending and take top_k
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_k]


class PageIndexRetriever(BaseRetriever):
    """LangChain retriever wrapping PageIndexStore."""

    store: PageIndexStore
    top_k: int = 5

    def __init__(self, store: PageIndexStore, top_k: int = 5) -> None:
        super().__init__()
        self.store = store
        self.top_k = top_k

    def _get_relevant_documents(self, query: str) -> List[Document]:
        results = self.store.search(query, self.top_k)
        docs: List[Document] = []
        for page, score in results:
            # Attach metadata so the LLM can cite page_index and locator
            meta = {
                "source_id": page.source_id,
                "source_type": page.source_type,
                "page_index": page.page_index,
                "locator": page.locator,
                "title": page.title,
                "metadata": page.metadata,
                "score": score,
            }
            docs.append(Document(page_content=page.content, metadata=meta))
        return docs


class IngestTextRequest(BaseModel):
    text: str
    title: Optional[str] = None
    source_id: Optional[str] = None


class IngestJSONRequest(BaseModel):
    json_string: str
    title: Optional[str] = None
    source_id: Optional[str] = None


class IngestWebRequest(BaseModel):
    url: str
    title: Optional[str] = None
    source_id: Optional[str] = None


class IngestSQLRequest(BaseModel):
    connection_string: str
    query: str
    title: Optional[str] = None
    source_id: Optional[str] = None


class IngestMongoRequest(BaseModel):
    connection_string: str
    database: str
    collection: str
    query: Dict[str, Any]
    title: Optional[str] = None
    source_id: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    page_index: int
    content: str
    source_id: str
    source_type: str
    title: str
    locator: Optional[str]
    score: float


class RagRequest(BaseModel):
    query: str
    top_k: int = 5
    use_llm: bool = True
    model: Optional[str] = None  # e.g. "gpt-4-0125-preview"
    temperature: float = 0.2


class RagResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    used_llm: bool
    model: Optional[str]
    fallback_reason: Optional[str] = None


app = FastAPI(title="Vectorless RAG (LangChain)", version="2.0")

# Configure CORS for convenience if using in the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


store = PageIndexStore()


def _generate_source_id(prefix: str) -> str:
    """Generate a unique source identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _split_text_into_pages(text: str, page_chars: int = 2000) -> List[str]:
    """Split a long text into roughly page‑sized chunks on paragraph boundaries."""
    paragraphs = re.split(r"\n\s*\n", text.strip())
    pages: List[str] = []
    current: List[str] = []
    current_len = 0
    for para in paragraphs:
        words = para.split()
        if current_len + len(para) > page_chars and current:
            pages.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += len(para)
    if current:
        pages.append("\n\n".join(current))
    return pages


def ingest_text(text: str, title: Optional[str], source_id: Optional[str]) -> List[Page]:
    sid = source_id or _generate_source_id("text")
    pages_text = _split_text_into_pages(text)
    pages: List[Page] = []
    for idx, chunk in enumerate(pages_text):
        pages.append(
            Page(
                source_id=sid,
                source_type="text",
                page_index=idx,
                title=title or sid,
                locator=None,
                content=chunk,
                metadata={},
            )
        )
    return pages


def ingest_json(json_string: str, title: Optional[str], source_id: Optional[str]) -> List[Page]:
    sid = source_id or _generate_source_id("json")
    try:
        obj = json.loads(json_string)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}")
    pretty = json.dumps(obj, indent=2, ensure_ascii=False)
    pages_str = _split_text_into_pages(pretty)
    pages: List[Page] = []
    for idx, chunk in enumerate(pages_str):
        pages.append(
            Page(
                source_id=sid,
                source_type="json",
                page_index=idx,
                title=title or sid,
                locator=None,
                content=chunk,
                metadata={},
            )
        )
    return pages


def ingest_web(url: str, title: Optional[str], source_id: Optional[str]) -> List[Page]:
    sid = source_id or _generate_source_id("web")
    try:
        resp = requests.get(url)
        resp.raise_for_status()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Error fetching URL: {exc}")
    # use BeautifulSoup to remove scripts/styles and get text
    soup = BeautifulSoup(resp.content, "html.parser")
    # remove script and style elements
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = re.sub(r"\n{2,}", "\n\n", text)
    pages_str = _split_text_into_pages(text)
    pages: List[Page] = []
    for idx, chunk in enumerate(pages_str):
        pages.append(
            Page(
                source_id=sid,
                source_type="web",
                page_index=idx,
                title=title or soup.title.string.strip() if soup.title and soup.title.string else (title or sid),
                locator=f"{url}#page={idx}",
                content=chunk,
                metadata={"url": url},
            )
        )
    return pages


def ingest_file(upload: UploadFile, title: Optional[str], source_id: Optional[str]) -> List[Page]:
    sid = source_id or _generate_source_id("file")
    filename = upload.filename or sid
    ext = os.path.splitext(filename)[1].lower()
    data = upload.file.read()
    pages: List[Page] = []

    def _add_page(content: str, idx: int, locator: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> None:
        pages.append(
            Page(
                source_id=sid,
                source_type=ext.lstrip("."),
                page_index=idx,
                title=title or filename,
                locator=locator,
                content=content,
                metadata=meta or {},
            )
        )

    if ext in {".txt", ""}:
        text = data.decode("utf-8", errors="ignore")
        for idx, chunk in enumerate(_split_text_into_pages(text)):
            _add_page(chunk, idx, meta={"filename": filename})
    elif ext == ".json":
        pages.extend(ingest_json(data.decode("utf-8", errors="ignore"), title or filename, sid))
    elif ext == ".csv":
        # treat each row as a page; use StringIO to feed pandas
        try:
            decoded = data.decode("utf-8", errors="ignore")
        except Exception:
            decoded = data.decode("ISO-8859-1", errors="ignore")
        df = pd.read_csv(io.StringIO(decoded))
        for idx, row in df.iterrows():
            content = json.dumps(row.to_dict(), ensure_ascii=False)
            _add_page(content, idx, meta={"filename": filename})
    elif ext in {".xls", ".xlsx", ".xlsb", ".ods"}:
        # use BytesIO to read binary Excel-like formats
        df = pd.read_excel(io.BytesIO(data), engine=None)  # let pandas infer the engine
        for idx, row in df.iterrows():
            content = json.dumps(row.to_dict(), ensure_ascii=False)
            _add_page(content, idx, meta={"filename": filename})
    elif ext == ".pdf":
        # parse each page of the PDF
        try:
            pdf_reader = pypdf.PdfReader(upload.file)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PDF: {exc}")
        for idx, page in enumerate(pdf_reader.pages):
            text = page.extract_text() or ""
            _add_page(text.strip(), idx, locator=f"{filename}#page={idx}", meta={"filename": filename})
    elif ext in {".doc", ".docx"}:
        doc = docx.Document(upload.file)
        index = 0
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                _add_page(text, index, meta={"filename": filename})
                index += 1
        # tables
        for tbl in doc.tables:
            for row in tbl.rows:
                cells = [cell.text.strip() for cell in row.cells]
                text = " | ".join(cells)
                if text:
                    _add_page(text, index, meta={"filename": filename})
                    index += 1
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
    return pages


def ingest_sql(connection_string: str, query: str, title: Optional[str], source_id: Optional[str]) -> List[Page]:
    sid = source_id or _generate_source_id("sql")
    try:
        engine: Engine = create_engine(connection_string)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid SQL connection: {exc}")
    try:
        with engine.connect() as conn:
            result = conn.execute(sql_text(query))
            rows = result.fetchall()
            columns = result.keys()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"SQL query failed: {exc}")
    pages: List[Page] = []
    for idx, row in enumerate(rows):
        record = {col: row[i] for i, col in enumerate(columns)}
        content = json.dumps(record, ensure_ascii=False)
        pages.append(
            Page(
                source_id=sid,
                source_type="sql",
                page_index=idx,
                title=title or sid,
                locator=f"sql_row_{idx}",
                content=content,
                metadata={"columns": list(columns)},
            )
        )
    return pages


def ingest_mongo(connection_string: str, database: str, collection: str, query: Dict[str, Any], title: Optional[str], source_id: Optional[str]) -> List[Page]:
    sid = source_id or _generate_source_id("mongo")
    try:
        client = MongoClient(connection_string)
        db = client[database]
        coll = db[collection]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid MongoDB connection: {exc}")
    try:
        cursor = coll.find(query)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"MongoDB query failed: {exc}")
    pages: List[Page] = []
    for idx, doc in enumerate(cursor):
        # remove the internal _id since it's not JSON serialisable unless we convert it
        doc_copy = {k: (str(v) if k == "_id" else v) for k, v in doc.items()}
        content = json.dumps(doc_copy, ensure_ascii=False)
        pages.append(
            Page(
                source_id=sid,
                source_type="mongo",
                page_index=idx,
                title=title or sid,
                locator=f"mongo_doc_{idx}",
                content=content,
                metadata={},
            )
        )
    return pages


def build_llm_messages(context_docs: List[Document], query: str) -> List[Dict[str, str]]:
    """Construct chat messages for the LLM with system and user prompts."""
    context_strings: List[str] = []
    citations: List[str] = []
    for doc in context_docs:
        meta = doc.metadata
        page_index = meta.get("page_index")
        locator = meta.get("locator")
        citation = f"[pageIndex:{page_index} | locator:{locator}]"
        citations.append(citation)
        context_strings.append(f"{citation}\n{doc.page_content}")
    full_context = "\n\n".join(context_strings)
    system_prompt = (
        "You are an expert assistant. Answer the user's question only using the provided context. "
        "Do not invent facts that are not contained in the context. When referencing information, "
        "include citations in the form [pageIndex:<page_index> | locator:<locator>] exactly as given."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "assistant", "content": f"Context:\n{full_context}"},
        {"role": "user", "content": query},
    ]
    return messages


def call_llm(messages: List[Dict[str, str]], model: Optional[str], temperature: float) -> str:
    """Call OpenAI LLM with the given messages. Returns the assistant message content."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable not set")
    model_name = model or os.environ.get("OPENAI_MODEL", "gpt-4-0125-preview")
    llm = ChatOpenAI(model=model_name, temperature=temperature, openai_api_key=api_key)
    # In LangChain, ChatOpenAI takes a list of dict messages
    response = llm.invoke(messages)
    # response is of type ChatMessage
    return response.content


@app.post("/ingest/text")
def ingest_text_endpoint(req: IngestTextRequest) -> Dict[str, Any]:
    """Ingest a block of raw text into the page store."""
    pages = ingest_text(req.text, req.title, req.source_id)
    store.add_pages(pages)
    return {"source_id": pages[0].source_id, "num_pages": len(pages)}


@app.post("/ingest/json")
def ingest_json_endpoint(req: IngestJSONRequest) -> Dict[str, Any]:
    pages = ingest_json(req.json_string, req.title, req.source_id)
    store.add_pages(pages)
    return {"source_id": pages[0].source_id, "num_pages": len(pages)}


@app.post("/ingest/web")
def ingest_web_endpoint(req: IngestWebRequest) -> Dict[str, Any]:
    pages = ingest_web(req.url, req.title, req.source_id)
    store.add_pages(pages)
    return {"source_id": pages[0].source_id, "num_pages": len(pages)}


@app.post("/ingest/file")
async def ingest_file_endpoint(
    file: UploadFile = File(...),
    title: Optional[str] = Body(default=None),
    source_id: Optional[str] = Body(default=None),
) -> Dict[str, Any]:
    pages = ingest_file(file, title, source_id)
    store.add_pages(pages)
    return {"source_id": pages[0].source_id, "num_pages": len(pages)}


@app.post("/ingest/sql")
def ingest_sql_endpoint(req: IngestSQLRequest) -> Dict[str, Any]:
    pages = ingest_sql(req.connection_string, req.query, req.title, req.source_id)
    store.add_pages(pages)
    return {"source_id": pages[0].source_id, "num_pages": len(pages)}


@app.post("/ingest/mongo")
def ingest_mongo_endpoint(req: IngestMongoRequest) -> Dict[str, Any]:
    pages = ingest_mongo(req.connection_string, req.database, req.collection, req.query, req.title, req.source_id)
    store.add_pages(pages)
    return {"source_id": pages[0].source_id, "num_pages": len(pages)}


@app.post("/search")
def search_endpoint(req: SearchRequest) -> Dict[str, Any]:
    results = store.search(req.query, req.top_k)
    response_results: List[SearchResult] = []
    for page, score in results:
        response_results.append(
            SearchResult(
                page_index=page.page_index,
                content=page.content,
                source_id=page.source_id,
                source_type=page.source_type,
                title=page.title,
                locator=page.locator,
                score=score,
            )
        )
    return {"results": [r.dict() for r in response_results]}


@app.post("/rag")
def rag_endpoint(req: RagRequest) -> RagResponse:
    # Step 1: get relevant documents
    retriever = PageIndexRetriever(store=store, top_k=req.top_k)
    docs = retriever._get_relevant_documents(req.query)  # type: ignore (private method usage)
    citations = []
    for d in docs:
        meta = d.metadata
        citations.append(
            {
                "source_id": meta.get("source_id"),
                "source_type": meta.get("source_type"),
                "page_index": meta.get("page_index"),
                "locator": meta.get("locator"),
                "title": meta.get("title"),
                "score": meta.get("score"),
            }
        )
    # Step 2: if use_llm, build context and call LLM via LangChain
    if req.use_llm:
        try:
            messages = build_llm_messages(docs, req.query)
            answer = call_llm(messages, req.model, req.temperature)
            return RagResponse(
                answer=answer,
                citations=citations,
                used_llm=True,
                model=req.model or os.environ.get("OPENAI_MODEL", "gpt-4-0125-preview"),
                fallback_reason=None,
            )
        except Exception as exc:
            # LLM failed; fall back to extractive answer
            fallback = "\n\n".join([f"[pageIndex:{d.metadata.get('page_index')} | locator:{d.metadata.get('locator')}]\n" + d.page_content for d in docs])
            return RagResponse(
                answer=fallback,
                citations=citations,
                used_llm=False,
                model=req.model or os.environ.get("OPENAI_MODEL"),
                fallback_reason=str(exc),
            )
    else:
        # purely extractive answer
        fallback = "\n\n".join([f"[pageIndex:{d.metadata.get('page_index')} | locator:{d.metadata.get('locator')}]\n" + d.page_content for d in docs])
        return RagResponse(
            answer=fallback,
            citations=citations,
            used_llm=False,
            model=None,
            fallback_reason="LLM usage disabled by request",
        )
