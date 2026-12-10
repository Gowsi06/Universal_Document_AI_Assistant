
import io
import json
import re
import csv

import numpy as np
import pandas as pd
import streamlit as st

from pypdf import PdfReader
from docx import Document
from pptx import Presentation
from sentence_transformers import SentenceTransformer


# Supported document formats
SUPPORTED_EXTENSIONS = [
    "pdf",
    "docx",
    "pptx",
    "txt",
    "md",
    "csv",
    "xlsx",
    "xls",
    "json"
]


# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


# Extract text from uploaded documents
def extract_text(uploaded_file):

    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    text = ""

    try:

        if filename.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(file_bytes))
            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        elif filename.endswith(".docx"):
            document = Document(io.BytesIO(file_bytes))
            text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        elif filename.endswith(".pptx"):
            presentation = Presentation(io.BytesIO(file_bytes))
            slides = []

            for slide in presentation.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        slides.append(shape.text)

            text = "\n".join(slides)

        elif filename.endswith((".txt", ".md")):
            text = file_bytes.decode("utf-8", errors="replace")

        elif filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(file_bytes))
            text = df.to_string(index=False)

        elif filename.endswith(".xlsx"):
            excel = pd.ExcelFile(io.BytesIO(file_bytes))
            sheets = []

            for sheet in excel.sheet_names:
                df = pd.read_excel(excel, sheet_name=sheet)
                sheets.append(
                    f"Sheet: {sheet}\n{df.to_string(index=False)}"
                )

            text = "\n\n".join(sheets)

        elif filename.endswith(".xls"):
            df = pd.read_excel(io.BytesIO(file_bytes))
            text = df.to_string(index=False)

        elif filename.endswith(".json"):
            data = json.loads(file_bytes.decode("utf-8"))
            text = json.dumps(data, indent=2, ensure_ascii=False)

        else:
            raise ValueError(f"Unsupported file: {filename}")

    except Exception as error:
        raise ValueError(
            f"Could not extract {filename}: {error}"
        ) from error

    if not text.strip():
        raise ValueError(f"No readable text found in {filename}")

    return text


# Split text into smaller chunks
def split_text(text, chunk_size=800, overlap=150):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Build vector store
def build_vector_store(uploaded_files):

    all_chunks = []
    model = load_embedding_model()

    for uploaded_file in uploaded_files:

        text = extract_text(uploaded_file)

        chunks = split_text(text)

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": uploaded_file.name
            })

    if not all_chunks:
        raise ValueError("No document content was extracted.")

    texts = [item["text"] for item in all_chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings, all_chunks


# Retrieve relevant document chunks
def retrieve_chunks(question, index, chunks, top_k=4):

    if index is None or len(chunks) == 0:
        return []

    model = load_embedding_model()

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    scores = np.dot(index, query_embedding)

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for i in top_indices:

        results.append({
            "text": chunks[i]["text"],
            "source": chunks[i]["source"],
            "score": float(scores[i])
        })

    return results
