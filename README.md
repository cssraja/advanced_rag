# advanced_rag

A starting structure for building a Retrieval-Augmented Generation (RAG)
application in Python.

```text
advanced_rag/
├── configs/                  # Application and model configuration
├── data/
│   ├── raw/                  # Original source documents
│   ├── processed/            # Cleaned and chunked documents
│   └── index/                # Local vector index (generated)
├── docs/                     # Design notes and project documentation
├── scripts/                  # Ingestion and maintenance entry points
├── src/
│   └── advanced_rag/
│       ├── api/              # HTTP or application interface
│       ├── config/           # Configuration loading and validation
│       ├── evaluation/       # Retrieval and answer quality evaluation
│       ├── generation/       # Prompt construction and LLM calls
│       ├── ingestion/        # Loading, parsing, and chunking documents
│       ├── retrieval/        # Search and reranking
│       └── storage/          # Vector and metadata store integrations
└── tests/
    ├── integration/          # Tests across RAG components
    └── unit/                 # Isolated component tests
```

Keep source code under `src/advanced_rag/`. Store source documents in
`data/raw/`; treat processed files and indexes as generated data rather than
application code.

## Local embeddings

The project uses FastEmbed with the local `BAAI/bge-small-en-v1.5` model
(English, 512-token input limit). No API key or per-request embedding charge is
needed. The model weights are downloaded on first use; embedding and indexing
then run locally. This model is intended for English text.

## Extracting source documents

Put supported documents in `data/raw/` locally. Supported formats are PDF,
Word DOCX, Markdown, TXT, HTML, CSV, PowerPoint PPTX, and Excel XLSX. Files in
`data/raw/` are ignored by Git; obtain or share them separately. Website URLs
may be listed in `configs/sources.yaml`, but the ingestion CLI currently does
not fetch them. The standalone website loader checks `robots.txt` and fetches
only a configured page; it does not crawl links.

Install the dependencies and run the extraction/indexing command from the
project root in PowerShell:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m advanced_rag.ingestion.cli
```

The command loads supported files from `data/raw/`, chunks extracted text, and writes one JSONL record per chunk to
`data/processed/documents.jsonl`, creates local embeddings, and saves a
persistent Chroma vector index in `data/index/`. Change the model with
`--embedding-model` if using another FastEmbed-supported model. The default
chunk size is 200 characters with 30 characters of overlap; adjust these
with `--chunk-size` and `--chunk-overlap`. Use `--input-directory` to choose a
different folder (`--pdf-directory` remains as an alias). PDF text extraction includes
detected tables; DOCX tables, PPTX slides, and XLSX sheets are extracted too.
Chunks retain source and page, slide, or sheet citation metadata where
available. To OCR PDF pages without selectable text, install Tesseract
separately and run with `--ocr`; OCR is English by default.
Before chunking and indexing, ingestion masks every other letter/digit in
detected email addresses and phone numbers. This partially masks the indexed
text; it does not modify the source PDFs or fully anonymize the information.
Re-run ingestion to replace any previously generated JSONL and vector index
with the masked content.

The prompt builder in `src/advanced_rag/generation/prompts.py` combines a
question with retrieved chunks, citation metadata, and grounding instructions.
`OllamaChatModel` sends that prompt to a local Ollama chat model.

The app runs vector search and BM25 keyword search independently, requesting
the top `k` chunks from each. Reciprocal Rank Fusion (RRF) combines the ranked
lists without comparing their incompatible raw scores, then selects the final
top `k` chunks for the prompt. Vector results are ranked by ascending Chroma
distance; BM25 results are ranked by descending lexical relevance score.
BM25 reads the processed chunks in `data/processed/documents.jsonl`. It ranks
matching query terms; it is not strict exact-phrase search.

To use the hybrid retriever directly:

```python
from advanced_rag.generation import build_rag_prompt
from advanced_rag.generation import OllamaChatModel
from advanced_rag.retrieval import BM25Retriever, HybridRetriever, VectorRetriever
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore

question = "What does the source say about this topic?"
vector_retriever = VectorRetriever(
    LocalEmbeddings(),
    ChromaVectorStore("data/index"),
)
bm25_retriever = BM25Retriever("data/processed/documents.jsonl")
retriever = HybridRetriever(vector_retriever, bm25_retriever)
results = retriever.retrieve(question, top_k=5)

for result in results:
    citation = result.metadata.get("citation", result.source)
    print(f"[{citation}]")
    print(result.text)

messages = build_rag_prompt(question, results)
answer = OllamaChatModel(model_name="llama3.2:3b").generate(messages)
print(answer)
```

Run this from the project root after creating the index and starting Ollama.
Install Ollama and download the model once with `ollama pull llama3.2:3b`.
In a new PowerShell terminal, set `$env:PYTHONPATH = "src"` first.

To retrieve chunks and generate an answer directly from PowerShell:

```powershell
python -m advanced_rag.retrieval.cli --question "What does the source say about this topic?" --top-k 5
```

The command gets up to five candidates from each search, uses RRF to choose
the final top five, and prints titled score lists for BM25, vector, and hybrid
retrieval without printing chunk text. It then prints the generated answer
with citation IDs such as `[S1]`. It requires the processed chunk file from
ingestion and the Ollama server to be running. Use the same `--embedding-model`
value that was used to build the vector index.

## Browser UI

Install dependencies, then start the local Streamlit app from PowerShell:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m streamlit run src\advanced_rag\ui\app.py
```

Use the browser page to upload any supported document and rebuild the index,
then enter questions there. Uploaded files are retained in `data/raw/`;
indexing processes all supported files in that folder. Enable OCR in the UI
for scanned PDFs (Tesseract must be installed). Email addresses and phone
numbers are partially masked before chunks are saved, embedded, and indexed.
In the question form, select Vector search, BM25 search, or both; selecting
both uses hybrid ranking.