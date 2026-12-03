# Health Insurance RAG Assistant

A Retrieval-Augmented Generation application that answers health insurance questions using relevant information retrieved from local PDF documents.

## Features

- PDF text extraction using PyPDF
- Text chunking and preprocessing
- Semantic search using ChromaDB
- Persistent vector database
- Distance-based relevance filtering
- Context-grounded answer generation
- Qwen2.5 3B through Ollama
- Rejection of unsupported questions

## Architecture

User Question → ChromaDB Retrieval → Relevant Documents → Context Filtering → Qwen2.5 3B → Grounded Answer

## Technology Stack

- Python
- ChromaDB
- Qwen2.5 3B
- Ollama
- PyPDF
- ReportLab

## Project Structure

```text
Health_Insurance_RAG/
├── src/
├── documents/
├── data/chroma_db/
├── backups/
├── rag_env/
└── README.md
```

## Installation

Create and activate the virtual environment:

```powershell
python -m venv rag_env
.\rag_env\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install chromadb requests pypdf reportlab pillow
```

Download the model:

```powershell
ollama pull qwen2.5:3b
```

Ensure Ollama is running, then start the application:

```powershell
python .\src\rag_project.py
```

Type `exit` to stop the application.

## RAG Configuration

| Parameter | Value |
|---|---|
| LLM | Qwen2.5 3B |
| Vector Database | ChromaDB |
| Top-K | 5 |
| Distance Threshold | 0.70 |
| Temperature | 0 |

## Functional Testing

Six functional smoke tests were performed:

| Test | Result |
|---|---|
| Deductible definition | PASS |
| Copayment definition | PASS |
| Coinsurance definition | PASS |
| Pre-existing disease waiting period | PASS |
| Cosmetic treatment coverage | PASS |
| Unsupported monthly premium question | PASS |

**Result: 6/6 tests passed.**

The system correctly rejected a question when the requested premium information was unavailable in the indexed documents.

## Limitations

- The knowledge base contains a limited set of documents.
- Retrieval quality depends on document coverage and relevance.
- The distance threshold may need tuning.
- Six smoke tests do not represent a comprehensive accuracy benchmark.
- This application is for educational purposes and does not replace official insurance guidance.

## Future Improvements

- Expand the knowledge base.
- Improve source citations and metadata filtering.
- Perform larger-scale retrieval and answer evaluation.
- Add a graphical user interface.

## Disclaimer

This project is intended for educational and demonstration purposes only. Always consult official insurance policy documents for actual coverage and cost information.
