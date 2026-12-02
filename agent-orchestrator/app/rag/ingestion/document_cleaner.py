
import re
import logging
from typing import Any

logger = logging.getLogger(__name__)


class DocumentCleaner:
    """
    Cleans text extracted from medical guideline documents.

    Input:
        A list of documents returned by DocumentLoader.

    Output:
        The same documents with cleaned content and preserved metadata.
    """

    def clean_text(self, text: str) -> str:
        """Clean the extracted text while preserving medical information."""

        if not text or not text.strip():
            return ""

        # 1. Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 2. Remove null characters and control characters
        text = text.replace("\x00", "")
        text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        # 3. Normalize common whitespace characters
        text = text.replace("\xa0", " ")
        text = text.replace("\u200b", "")
        text = text.replace("\ufeff", "")

        # 4. Remove excessive spaces while preserving line breaks
        text = re.sub(r"[ \t]+", " ", text)

        # 5. Fix words broken across lines by PDF extraction
        # Example: cardio-
        #          vascular -> cardiovascular
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

        # 6. Join lines that are clearly part of the same paragraph
        lines = text.split("\n")
        cleaned_lines = []

        for line in lines:
            line = line.strip()

            if not line:
                if cleaned_lines and cleaned_lines[-1] != "":
                    cleaned_lines.append("")
                continue

            if cleaned_lines and cleaned_lines[-1] != "":
                previous_line = cleaned_lines[-1]

                # Avoid joining headings, list items and table-like lines
                is_new_section = (
                    line.startswith(("#", "•", "-", "*"))
                    or re.match(r"^\d+(\.\d+)*[\s.)]", line)
                    or line.isupper()
                )

                previous_is_heading = (
                    previous_line.isupper()
                    or previous_line.endswith(":")
                )

                if not is_new_section and not previous_is_heading:
                    cleaned_lines[-1] = previous_line + " " + line
                    continue

            cleaned_lines.append(line)

        text = "\n".join(cleaned_lines)

        # 7. Remove repeated spaces and excessive blank lines
        text = re.sub(r" {2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def clean_document(
        self,
        document: dict[str, Any]
    ) -> dict[str, Any]:
        """Clean one document while preserving its metadata."""

        cleaned_document = document.copy()

        content = document.get("content", "")

        cleaned_document["content"] = self.clean_text(content)

        # Keep metadata unchanged
        cleaned_document["metadata"] = document.get("metadata", {}).copy()

        return cleaned_document

    def clean_documents(
        self,
        documents: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Clean a collection of documents."""

        cleaned_documents = []

        for document in documents:
            try:
                cleaned_document = self.clean_document(document)

                if not cleaned_document["content"]:
                    logger.warning(
                        "Skipping empty document: %s",
                        document.get("metadata", {}).get("source", "unknown")
                    )
                    continue

                cleaned_documents.append(cleaned_document)

            except (TypeError, AttributeError) as exc:
                logger.error(
                    "Unable to clean document: %s",
                    exc
                )

        logger.info(
            "Cleaned %s documents out of %s",
            len(cleaned_documents),
            len(documents)
        )

        return cleaned_documents
