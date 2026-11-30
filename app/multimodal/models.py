"""app.multimodal.models — Typed schemas for multimodal visual elements.

Defines representations of extracted images, architecture diagrams, flowcharts,
and tables discovered during document ingestion.
"""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


class ElementType(StrEnum):
    """Categorical classification of an extracted visual document artifact."""

    TABLE = "table"
    FLOWCHART = "flowchart"
    ARCHITECTURE_DIAGRAM = "architecture_diagram"
    SCREENSHOT = "screenshot"
    IMAGE = "image"


class ExtractedVisualElement(BaseModel):
    """Container for an extracted visual artifact saved to disk.

    Attributes:
        image_path: Local filesystem path where the image crop is saved.
        element_type: Categorized artifact type (table, flowchart, diagram, image).
        page_number: Source page number in document (1-indexed).
        source_doc: Source document filename.
        caption: Optional surrounding text, header, or alt attribute.
        bounding_box: Optional (x0, y0, x1, y1) rectangle on source page.
    """

    image_path: Path = Field(description="Local disk path to saved visual element.")
    element_type: ElementType = Field(
        default=ElementType.IMAGE,
        description="Categorical type of visual element.",
    )
    page_number: int = Field(default=1, description="Source page number.")
    source_doc: str = Field(description="Filename of the source document.")
    caption: str | None = Field(default=None, description="Nearby caption or title.")
    bounding_box: tuple[float, float, float, float] | None = Field(
        default=None,
        description="Bounding coordinates on page.",
    )
