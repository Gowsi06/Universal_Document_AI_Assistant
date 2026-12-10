
# Universal Document AI Assistant

An AI-powered document assistant that allows users to upload multiple document formats, extract content, and ask questions using Retrieval-Augmented Generation (RAG).

## Features

- Upload multiple document formats.
- Extract text from documents.
- AI-powered question answering.
- Semantic search using embeddings.
- Context-aware responses.
- Professional Streamlit interface.
- Groq API integration.
- Support for multiple document uploads.
- Document-based chat experience.

## Supported File Formats

- PDF
- DOCX
- TXT
- CSV
- XLSX
- JSON
- XML
- HTML
- Markdown
- PPTX

Additional formats can be added through custom extractors.

## Technologies Used

- Python
- Streamlit
- Groq API
- LangChain
- Sentence Transformers
- FAISS
- PyMuPDF
- Pandas

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open project folder

```bash
cd Universal_Document_AI_Assistant
```

### 3. Create virtual environment

```bash
python -m venv .venv
```

### 4. Activate environment

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure API key

Create a `.env` file and add:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your API key:

https://console.groq.com/keys

### 7. Run application

```bash
streamlit run app.py
```

## Project Structure

```text
Universal_Document_AI_Assistant/
│
├── .venv/
├── app.py
├── rag_engine.py
├── requirements.txt
├── README.md
├── .env
├── .env.example
├── .gitignore
└── LICENSE
```

## Security

Never upload your `.env` file or expose your API key publicly.

## License

This project is licensed under the MIT License.
