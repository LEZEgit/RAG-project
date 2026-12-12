import os
import sys
import uuid
import json
import logging

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embedding import embed_texts, get_embedding_dim
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_text

logger = logging.getLogger(__name__)

# Local folder where parsed + chunked JSON metadata is saved (replaces GCS processed bucket)
PROCESSED_DATA_DIR = "processed_data"

# Initialize Qdrant Client
qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def process_file(file_path: str, filename: str, source_type: str):
    """Parse → chunk → save locally → embed → index in Qdrant."""
    try:
        # 1. Extract text based on file extension
        ext = filename.lower().rsplit(".", 1)[-1]
        if ext == "pdf":
            full_text = parse_pdf(file_path)
        elif ext in ("html", "htm"):
            full_text = parse_html(file_path)
        elif ext == "txt":
            full_text = parse_text(file_path)
        elif ext in ("docx", "pptx"):
            from app.ingestion.loaders.office import parse_office
            full_text = parse_office(file_path)
        else:
            logger.warning("Skipping unsupported file type: %s", filename)
            return

        if not full_text or not full_text.strip():
            logger.warning("No text extracted from %s; skipping.", filename)
            return

        # 2. Chunk text
        chunks = chunk_text(full_text)
        if not chunks:
            return

        # 3. Save processed metadata locally
        processed_data = {
            "filename": filename,
            "source_type": source_type,
            "chunks": chunks,
        }
        local_path = save_processed_locally(processed_data, source_type, filename)
        logger.info("Saved processed data to %s", local_path)

        # 4. Embed and index in Qdrant
        embeddings = embed_texts(chunks)
        points = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "text": chunk,
                    "source": filename,
                    "source_type": source_type,
                },
            )
            for chunk, vector in zip(chunks, embeddings)
        ]

        qdrant_client.upsert(
            collection_name=settings.QDRANT_COLLECTION,
            points=points,
        )
        logger.info("Indexed %d points to Qdrant from %s.", len(points), filename)

    except Exception:
        logger.exception("Failed to process %s", filename)


def process_directory(dir_path: str, source_type: str):
    """Process every file in a directory."""
    files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
    logger.info("Found %d files in %s.", len(files), dir_path)
    for filename in files:
        process_file(os.path.join(dir_path, filename), filename, source_type)


def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Pass --wipe to drop and recreate the Qdrant collection before ingestion.
    """
    # Wipe collection if requested
    if wipe and qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
        qdrant_client.delete_collection(settings.QDRANT_COLLECTION)
        logger.info("Collection '%s' deleted.", settings.QDRANT_COLLECTION)

    # Recreate collection — dimension resolved at runtime after embedding model probe
    if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
        dim = get_embedding_dim()
        qdrant_client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
            ),
        )
        logger.info(
            "Created collection '%s' (%d-dim, Cosine).",
            settings.QDRANT_COLLECTION,
            dim,
        )

    # Route to sub-folders or treat the whole dir as one source
    subdirs = [
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ]

    if not subdirs:
        if explicit_source_type:
            source_type = explicit_source_type
        else:
            base_name = os.path.basename(os.path.normpath(base_dir)).lower()
            source_type = (
                "true" if "true" in base_name
                else "noisy" if "noisy" in base_name
                else "general"
            )
        logger.info("No sub-folders found; processing '%s' as '%s'.", base_dir, source_type)
        process_directory(base_dir, source_type)
    else:
        for subdir in subdirs:
            source_type = (
                "true" if "true" in subdir.lower()
                else "noisy" if "noisy" in subdir.lower()
                else subdir
            )
            process_directory(os.path.join(base_dir, subdir), source_type)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logger.info("Ingestion job completed.")
