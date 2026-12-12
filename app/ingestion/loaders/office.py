import logging
from unstructured.partition.auto import partition

logger = logging.getLogger(__name__)


def parse_office(file_path: str):
    """
    Parses Office documents (.docx, .pptx) using the Unstructured library.
    Unlike PDFs, these formats are structured and lightweight, so they are processed locally.
    """
    try:
        # Unstructured automatically detects if it's docx or pptx
        elements = partition(filename=file_path)
        full_text = "\n".join([str(el) for el in elements])

        if not full_text.strip():
            logger.warning("Unstructured returned empty text for %s", file_path)
        else:
            logger.info("Successfully parsed %d characters", len(full_text))

        return full_text
    except Exception:
        logger.exception("Office parse failed for %s", file_path)
        raise
