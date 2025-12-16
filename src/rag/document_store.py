from dataclasses import dataclass
from typing import Dict, Any, List, Optional
from pathlib import Path
import re
try:
    import pypdf
except ImportError:
    pypdf = None

@dataclass
class Document:
    text: str
    metadata: Dict[str, Any]

def load_raw_documents(base_path: Path | str | None = None) -> List[Document]:
    """
    Load PDF documents from the data/raw/reports directory.

    Args:
        base_path: The root directory of the project. If None, infers from file location.

    Returns:
        List of Document objects containing extracted text and metadata.
    """
    if pypdf is None:
        raise ImportError("pypdf is required to load PDF documents. Please install it via pip.")

    if base_path is None:
        # Infer project root from this file's location: src/rag/document_store.py
        # parents[0] = src/rag
        # parents[1] = src
        # parents[2] = project_root
        project_root = Path(__file__).resolve().parents[2]
    else:
        project_root = Path(base_path)

    reports_dir = project_root / "data" / "raw" / "reports"
    
    if not reports_dir.exists():
        print(f"Warning: Reports directory not found at {reports_dir}")
        return []

    documents = []
    
    # Look for all PDF files
    pdf_files = list(reports_dir.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files in {reports_dir}")

    for pdf_file in pdf_files:
        try:
            reader = pypdf.PdfReader(pdf_file)
            text_parts = []
            
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text_parts.append(extracted)
            
            full_text = "\n".join(text_parts)
            
            # Infer metadata from filename (e.g., "AAPL_2023_10K.pdf")
            filename = pdf_file.name
            ticker = "UNKNOWN"
            year = None
            
            # Simple heuristic: Split by underscore
            parts = filename.split('_')
            if len(parts) >= 1:
                ticker = parts[0].upper()
            
            # Look for 4-digit year in the filename
            year_match = re.search(r'\b(20\d{2})\b', filename)
            if year_match:
                year = int(year_match.group(1))

            metadata = {
                "ticker": ticker,
                "year": year,
                "source_file": filename
            }

            if not full_text.strip():
                # TODO: Handle scanned PDFs (OCR might be needed in Phase 2)
                print(f"Warning: No text extracted from {filename}")
                continue

            documents.append(Document(text=full_text, metadata=metadata))
            print(f"Loaded {filename}: {len(full_text)} chars")
            
        except Exception as e:
            print(f"Error loading {pdf_file}: {e}")

    print(f"Successfully loaded {len(documents)} documents.")
    return documents

def chunk_documents(
    documents: List[Document], 
    chunk_size: int = 1500, 
    overlap: int = 200
) -> List[Document]:
    """
    Split documents into smaller chunks for embedding.

    Args:
        documents: List of full-text Documents.
        chunk_size: Target size of each chunk in characters.
        overlap: Number of overlapping characters between chunks.

    Returns:
        List of chunked Document objects.
    """
    chunked_docs = []

    for doc in documents:
        text = doc.text
        text_len = len(text)
        start = 0
        chunk_idx = 0
        
        while start < text_len:
            end = min(start + chunk_size, text_len)
            
            # If we are not at the end, try to break at the last newline or space within the window
            # to avoid splitting words in half.
            if end < text_len:
                # Look for last newline in the last 10% of the chunk
                lookback_limit = max(start, end - int(chunk_size * 0.1))
                last_newline = text.rfind('\n', lookback_limit, end)
                if last_newline != -1:
                    end = last_newline + 1
                else:
                    # Fallback to space
                    last_space = text.rfind(' ', lookback_limit, end)
                    if last_space != -1:
                        end = last_space + 1
            
            chunk_text = text[start:end]
            
            # Create new metadata for the chunk
            chunk_metadata = doc.metadata.copy()
            chunk_metadata["chunk_index"] = chunk_idx
            
            chunked_docs.append(Document(text=chunk_text, metadata=chunk_metadata))
            
            # Move start pointer forward, accounting for overlap
            start += (chunk_size - overlap)
            # Ensure we don't get stuck if overlap >= chunk_size (invalid config) or logic error
            if start >= end:
                start = end
            
            chunk_idx += 1
            
            # TODO: Implement section-aware chunking (e.g., MD&A, Risk Factors) in Phase 2
            # TODO: Use more advanced PDF parsing (tables, sections) in Phase 2

    return chunked_docs
