"""app.multimodal.pipeline — End-to-end multimodal document processing pipeline.

Coordinates visual extraction from PDF/DOCX/MD, VLM description generation,
and packaging into unified LangChain Document chunks with rich visual metadata.
"""

from pathlib import Path

from langchain_core.documents import Document
from langsmith import traceable

from app.core.config import settings
from app.core.tracing import (
    META_MODULE,
    RUN_TYPE_CHAIN,
    TAG_EKIP,
    add_trace_metadata,
    add_trace_tags,
)
from app.multimodal.describer import describe_visual_element
from app.multimodal.extractor import extract_visual_elements
from app.multimodal.models import ExtractedVisualElement


def _extract_elements_from_file(
    file_path: Path,
    images_dir: Path,
) -> list[ExtractedVisualElement]:
    """Dispatch file to corresponding format visual extractor.

    Args:
        file_path: Path to target document.
        images_dir: Target directory where image crops are persisted.

    Returns:
        List of extracted visual elements.
    """
    return extract_visual_elements(file_path, images_dir)


def _element_to_document(
    element: ExtractedVisualElement,
    idx: int,
    archive_name: str | None,
) -> Document:
    """Transform extracted visual element and its VLM description into a chunk Document.

    Args:
        element: Extracted visual element object.
        idx: Enumeration index for deterministic ID.
        archive_name: User-facing archive filename.

    Returns:
        LangChain Document chunk with visual provenance metadata.
    """
    desc = describe_visual_element(element)
    section_name = element.caption or f"Page {element.page_number} Visual Artifact"
    header_block = (
        f"[{element.element_type.value.upper()}]\n"
        f"Document: {element.source_doc} (Page {element.page_number})\n"
        f"Section: {section_name}\n"
    )
    content = f"{header_block}\n{desc}"

    stem = Path(element.source_doc).stem
    chunk_id = f"{stem}_vis_{element.page_number}_{idx:03d}"

    metadata = {
        "source": element.source_doc,
        "section": section_name,
        "page_number": element.page_number,
        "element_type": element.element_type.value,
        "image_path": str(element.image_path.resolve()),
        "chunk_id": chunk_id,
        "archive_name": archive_name or "",
        "is_visual": True,
    }
    return Document(page_content=content, metadata=metadata)


@traceable(
    name="multimodal.process_folder",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, "multimodal", "pipeline"],
    metadata={META_MODULE: "app.multimodal.pipeline"},
)
def process_folder_visual_elements(
    folder_path: Path,
    images_output_dir: Path,
    archive_name: str | None = None,
) -> list[Document]:
    """Scan folder for engineering documents and generate multimodal visual chunks.

    Args:
        folder_path: Directory holding source engineering documents.
        images_output_dir: Directory where image crops are persisted on disk.
        archive_name: User-facing archive filename.

    Returns:
        List of LangChain Document chunks representing visual tables and diagrams.
    """
    if not settings.enable_multimodal or not folder_path.is_dir():
        return []

    images_output_dir.mkdir(parents=True, exist_ok=True)
    visual_docs: list[Document] = []
    chunk_idx = 1

    for file_path in sorted(folder_path.rglob("*")):
        if file_path.is_file():
            elements = _extract_elements_from_file(file_path, images_output_dir)
            for el in elements:
                doc = _element_to_document(el, chunk_idx, archive_name)
                visual_docs.append(doc)
                chunk_idx += 1

    add_trace_tags([f"visual_chunks:{len(visual_docs)}"])
    add_trace_metadata({"folder": str(folder_path), "chunks": len(visual_docs)})
    return visual_docs
