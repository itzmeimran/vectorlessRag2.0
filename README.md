# VectorlessRag2.0

`VectorlessRag2.0` is a FastAPI service that implements a **vectorless retrieval‑augmented generation (RAG)** pipeline using [LangChain](https://docs.langchain.com/).  Instead of relying on a vector store and embeddings, it uses a BM25 lexical index over page‑level documents and then calls a large language model only after retrieving the most relevant pages.  This repository demonstrates how to build a flexible ingestion pipeline, a search API, and a RAG endpoint that can serve answers with citations back to the source pages.

## Features

- **Multi‑format ingestion** – ingest raw text, JSON strings, HTML webpages, PDFs, Word documents, spreadsheets, CSV/Excel files, SQL database queries, and MongoDB queries.  Each source is broken into page‑like chunks and indexed.
- **Lexical BM25 retrieval** – perform keyword search over the indexed pages using a BM25 scorer (no embeddings or vector database required).
- **LangChain integration** – wrap the BM25 search in a custom `BaseRetriever` so it plugs directly into LangChain.  Use LangChain’s `create_retrieval_chain` to feed retrieved documents into an LLM with a grounding prompt.
- **RAG endpoint** – ask questions against the indexed content with optional LLM generation.  If an API key is not configured or the LLM call fails, the API will fall back to extractive answers built from the retrieved pages.
- **Citations** – answers return a list of citation objects linking back to the original page index and locator for each supporting page.

## Installation

Install the dependencies with pip.  The package list is deliberately explicit because many optional integrations (PDF, Word, Excel, databases) require extra libraries:

```bash
pip install fastapi uvicorn langchain-core langchain-openai python-multipart pandas requests beautifulsoup4 python-docx pypdf pymongo sqlalchemy rank-bm25 openpyxl xlrd pyxlsb odfpy
```

You also need to supply an OpenAI API key if you want to generate answers with an LLM.  Export `OPENAI_API_KEY` in your environment or set it in a `.env` file.

## Running the server

Launch the API locally using uvicorn:

```bash
uvicorn vectorless_rag_langchain_server:app --reload
```

The server exposes several routes:

| Route               | Method | Description |
|---------------------|--------|-------------|
| `/ingest/text`      | POST   | Ingest a raw text string into the index |
| `/ingest/json`      | POST   | Ingest a JSON document (object or array) |
| `/ingest/file`      | POST   | Upload a file (PDF, DOCX, CSV, XLSX, ODS, etc.) |
| `/ingest/web`       | POST   | Fetch and ingest content from a URL |
| `/ingest/sql`       | POST   | Execute a SQL query against a database and ingest the rows |
| `/ingest/mongo`     | POST   | Execute a MongoDB query and ingest the matching documents |
| `/search`           | POST   | Search for pages matching a query and return ranked results |
| `/rag`              | POST   | Ask a question and (optionally) use an LLM to generate an answer |

Refer to the docstring comments in `vectorless_rag_langchain_server.py` for details on the request payloads.

## Design overview

### Page index

Each ingested source produces one or more *pages*.  A page is a dictionary with the following keys:

- `source_id`: a unique identifier for the data source that produced this page.
- `source_type`: a human readable string describing the type of source (e.g. `text`, `pdf`, `docx`, `csv`, `sql`, `mongo`).
- `page_index`: an integer index of the page within the source (starting at 0).
- `title`: a title for the page, if available.  Otherwise this is just the `source_id`.
- `locator`: an optional locator string that can be used to open the source at the correct location (e.g. a file path or URL with a page number).
- `content`: the text content of the page.

- `metadata`: free‑form metadata associated with the page (e.g. filename, table name, column names).

Pages are stored in memory in `PageIndexStore`.  The store maintains a BM25 index (from the `rank_bm25` library) over all page contents to support fast keyword search.

### Ingestion

The ingestion functions normalise different input formats into pages.  For example:

- Plain text is split on blank lines to approximate paragraphs.
- JSON objects/arrays are converted to pretty‑printed JSON strings and then split into manageable chunks.
- HTML is fetched via `requests`, stripped of tags with `BeautifulSoup`, and split into paragraphs.
- PDFs are parsed one page at a time via `pypdf`.
- Word documents are parsed with `python-docx` and broken up into paragraphs and table rows.
- Spreadsheets and CSV files are read with Pandas; each row becomes its own page with a JSON representation of the row.
- SQL queries are executed with SQLAlchemy; each row returned becomes a page.
- MongoDB queries are executed with PyMongo; each resulting document becomes a page.

### Retrieval and RAG

To integrate with LangChain, we wrap the `PageIndexStore` in a `PageIndexRetriever` that subclasses `BaseRetriever`.  This retriever’s `_get_relevant_documents` method runs the BM25 search and returns a list of `Document` objects with both the page content and metadata.  The `/search` endpoint exposes this retrieval directly.

For the full RAG pipeline, the `/rag` endpoint uses LangChain’s `create_retrieval_chain` function.  The chain calls the retriever to get the top `k` pages, formats them into a single context string using a custom prompt, and then sends a message to the OpenAI chat model.  The system prompt instructs the model to answer using only the provided context and to include citations in the form `[pageIndex:<page_index> | locator:<locator>]`.  If the API key is missing or the model call raises an exception, the endpoint returns a concatenated extract of the retrieved pages instead of an LLM answer.

## Notes

This project is designed as a starting point rather than a production system.  In production you should:

- Persist the page store and inverted index to a durable database or search engine instead of keeping everything in memory.
- Secure database connections and sanitise query input on the SQL and Mongo endpoints.
- Add authentication and rate limiting to the API.
- Improve the chunking logic to handle very large documents and non‑English languages.
- Add streaming output for long answers.
