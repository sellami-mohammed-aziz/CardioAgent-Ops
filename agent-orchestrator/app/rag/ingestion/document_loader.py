
from pathlib import Path
from typing import Any
import logging

import fitz  


logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Loads PDF medical guidelines and extracts their pages.

    Each extracted page is returned as a dictionary containing:
    - content: extracted text
    - metadata: source information and page number
    """

    SUPPORTED_EXTENSIONS = {".pdf"}

    def __init__(self, documents_dir: str | Path):
        self.documents_dir = Path(documents_dir)

        if not self.documents_dir.exists():
            raise FileNotFoundError(
                f"Documents directory not found: {self.documents_dir}"
            )

        if not self.documents_dir.is_dir():
            raise NotADirectoryError(
                f"Expected a directory: {self.documents_dir}"
            )

    def load_pdf(self, file_path: str | Path) -> list[dict[str, Any]]:
        """Extract text page by page from a PDF."""

        file_path = Path(file_path)

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        if not file_path.is_file():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        documents = []

        try:
            with fitz.open(file_path) as pdf:
                pdf_metadata = pdf.metadata or {}

                for page_number, page in enumerate(pdf, start=1):
                    content = page.get_text("text").strip()

                    if not content:
                        logger.warning(
                            "Empty page detected: %s, page %s",
                            file_path.name,
                            page_number,
                        )
                        continue

                    documents.append({
                        "content": content,
                        "metadata": {
                            "source": file_path.name,
                            "file_path": str(file_path.resolve()),
                            "page": page_number,
                            "total_pages": len(pdf),
                            "title": pdf_metadata.get("title") or file_path.stem,
                            "author": pdf_metadata.get("author"),
                            "format": "pdf",
                        },
                    })

            logger.info(
                "Loaded %s pages from %s",
                len(documents),
                file_path.name,
            )

            return documents

        except (fitz.FileDataError, RuntimeError) as exc:
            logger.exception("Failed to read PDF: %s", file_path)
            raise ValueError(
                f"Unable to read PDF {file_path.name}"
            ) from exc

    def load_directory(self) -> list[dict[str, Any]]:
        """Load all supported documents from the configured directory."""

        all_documents = []

        pdf_files = sorted(
            file
            for file in self.documents_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )

        if not pdf_files:
            logger.warning(
                "No PDF documents found in %s",
                self.documents_dir,
            )

        for pdf_file in pdf_files:
            try:
                documents = self.load_pdf(pdf_file)
                all_documents.extend(documents)

            except (ValueError, OSError) as exc:
                logger.error(
                    "Skipping %s: %s",
                    pdf_file.name,
                    exc,
                )

        logger.info(
            "Total extracted pages: %s",
            len(all_documents),
        )

        return all_documents
