# backend/document_processors.py
import os
import PyPDF2
from docx import Document

def extract_text_from_txt(file_path: str) -> str:
    """Extracts text from plain text files with encoding fallbacks."""
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode text file {os.path.basename(file_path)} with any standard encoding.")

def extract_text_from_pdf(file_path: str) -> str:
    """Extracts text from PDF documents page by page."""
    text_content = []
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_content.append(page_text)
    
    return "\n\n".join(text_content)

def extract_text_from_docx(file_path: str) -> str:
    """Extracts text from Microsoft Word documents."""
    try:
        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
    except Exception as e:
        raise ValueError(f"Failed to read DOCX file {os.path.basename(file_path)}: {str(e)}")

def extract_text(file_path: str) -> str:
    """
    Main router for document extraction.
    Determines document type by extension and extracts its text.
    """
    _, ext = os.path.splitext(file_path.lower())
    if ext == ".txt":
        return extract_text_from_txt(file_path)
    elif ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext in [".docx", ".doc"]:
        return extract_text_from_docx(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")
