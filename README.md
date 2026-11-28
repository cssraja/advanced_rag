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

Put source files in `data/raw/` locally and list the individual website URLs
to fetch in `configs/sources.yaml`. Files in `data/raw/` are ignored by Git;
obtain or share them separately. Website loading checks each site's
`robots.txt` and fetches only the configured page; it does not crawl links.

Install the dependencies and run the extraction/indexing command from the
project root in PowerShell:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m advanced_rag.ingestion.cli
```

The command chunks extracted text, writes one JSONL record per chunk to
`data/processed/documents.jsonl`, creates local embeddings, and saves a
persistent Chroma vector index in `data/index/`. Change the model with
`--embedding-model` if using another FastEmbed-supported model. The default
chunk size is 1,200 characters with 200 characters of overlap; adjust these
with `--chunk-size` and `--chunk-overlap`. PDF text extraction includes
detected tables. Each chunk retains citation metadata: the PDF filename and
page, or the website title and URL. To OCR text embedded in PDF images or
scanned pages, install Tesseract separately and run with `--ocr`; OCR is
English by default.