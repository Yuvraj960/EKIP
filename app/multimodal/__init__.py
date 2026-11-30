"""app.multimodal — Multimodal RAG subsystem for engineering documents.

Extracts, structures, embeds, and visually cites flowcharts, architecture diagrams,
and tables using PyMuPDF and Vision-Language Models.
"""

from app.multimodal.describer import describe_visual_element
from app.multimodal.extractor import (
    extract_docx_visual_elements,
    extract_markdown_visual_elements,
    extract_pdf_visual_elements,
)
from app.multimodal.models import ElementType, ExtractedVisualElement
from app.multimodal.pipeline import process_folder_visual_elements

__all__ = [
    "ElementType",
    "ExtractedVisualElement",
    "describe_visual_element",
    "extract_docx_visual_elements",
    "extract_markdown_visual_elements",
    "extract_pdf_visual_elements",
    "process_folder_visual_elements",
]
