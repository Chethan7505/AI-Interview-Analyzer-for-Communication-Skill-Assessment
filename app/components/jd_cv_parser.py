"""
jd_cv_parser.py — Job Description and CV Text Extractor
=========================================================
Extracts plain text from:
  - PDF files (via pypdf)
  - DOCX files (via python-docx)
  - Plain text paste (passthrough)

No OCR — assumes machine-readable PDFs.
If extraction yields < 100 characters, warns the user.
"""

import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger

logger = get_logger("jd_cv_parser")

MIN_CHARS = 100  # warn below this


def extract_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        pages  = [page.extract_text() or "" for page in reader.pages]
        text   = "\n".join(pages).strip()
        logger.info(f"PDF extracted — {len(reader.pages)} pages, {len(text)} chars")
        return text
    except Exception as e:
        raise ValueError(f"PDF extraction failed: {e}") from e


def extract_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX bytes using python-docx."""
    try:
        import docx
        doc  = docx.Document(io.BytesIO(file_bytes))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        logger.info(f"DOCX extracted — {len(doc.paragraphs)} paragraphs, {len(text)} chars")
        return text
    except Exception as e:
        raise ValueError(f"DOCX extraction failed: {e}") from e


def extract_from_upload(uploaded_file) -> tuple[str, str]:
    """
    Extract text from a Streamlit UploadedFile object.

    Args:
        uploaded_file: st.file_uploader result

    Returns:
        (extracted_text, warning_message_or_empty_string)
    """
    if uploaded_file is None:
        return "", ""

    name  = uploaded_file.name.lower()
    data  = uploaded_file.read()

    try:
        if name.endswith(".pdf"):
            text = extract_pdf(data)
        elif name.endswith(".docx"):
            text = extract_docx(data)
        elif name.endswith(".txt"):
            text = data.decode("utf-8", errors="replace").strip()
        else:
            return "", f"Unsupported file type: {name}. Use PDF, DOCX, or TXT."
    except ValueError as e:
        return "", str(e)

    warning = ""
    if len(text) < MIN_CHARS:
        warning = (
            f"Only {len(text)} characters extracted from {name}. "
            f"The file may be scanned (image-only PDF) or empty. "
            f"Please paste the text manually instead."
        )
        logger.warning(warning)

    return text, warning


def extract_from_text(pasted_text: str) -> tuple[str, str]:
    """
    Passthrough for pasted text. Validates minimum length.

    Returns:
        (cleaned_text, warning_or_empty)
    """
    text = pasted_text.strip()
    if len(text) < MIN_CHARS:
        return text, (
            f"Text is very short ({len(text)} characters). "
            f"More context leads to better personalised questions."
        )
    return text, ""