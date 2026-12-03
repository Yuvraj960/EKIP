"""tests.unit.test_multimodal — Unit tests for Multimodal RAG subsystem.

Tests visual element extraction, VLM description generation, caching,
chunk generation with metadata, and citation enrichment.
"""

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from PIL import Image

from app.api.schemas import Citation
from app.chains.answer import _enrich_citations
from app.multimodal.describer import (
    VISION_SYSTEM_PROMPT,
    _encode_image_to_base64,
    _extract_content_text,
    _get_cache_path,
    _load_cached_description,
    _save_cached_description,
    describe_visual_element,
)
from app.multimodal.extractor import (
    _save_image_crop,
    extract_docx_visual_elements,
    extract_markdown_visual_elements,
    extract_pdf_visual_elements,
    extract_visual_elements,
)
from app.multimodal.models import ElementType, ExtractedVisualElement
from app.multimodal.pipeline import process_folder_visual_elements


def _create_test_png_bytes(width: int, height: int) -> bytes:
    """Generate in-memory PNG bytes for testing image dimensions.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        Encoded PNG byte sequence.
    """
    img = Image.new("RGB", (width, height), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_element_type_enum() -> None:
    """Verify all expected visual element types exist in ElementType enum."""
    assert ElementType.TABLE.value == "table"
    assert ElementType.FLOWCHART.value == "flowchart"
    assert ElementType.ARCHITECTURE_DIAGRAM.value == "architecture_diagram"
    assert ElementType.SCREENSHOT.value == "screenshot"
    assert ElementType.IMAGE.value == "image"


def test_extracted_visual_element_model() -> None:
    """Verify ExtractedVisualElement model initialization and defaults."""
    element = ExtractedVisualElement(
        image_path=Path("data/test/img1.png"),
        element_type=ElementType.TABLE,
        source_doc="doc.pdf",
        page_number=1,
    )
    assert element.image_path == Path("data/test/img1.png")
    assert element.element_type == ElementType.TABLE
    assert element.source_doc == "doc.pdf"
    assert element.page_number == 1
    assert element.caption is None
    assert element.bounding_box is None


def test_save_image_crop_dimension_filter(tmp_path: Path) -> None:
    """Verify that images smaller than minimum dimension are ignored."""
    small_bytes = _create_test_png_bytes(50, 50)
    out_path = tmp_path / "images" / "small.png"
    saved = _save_image_crop(small_bytes, out_path, min_dim=100)
    assert saved is None
    assert not out_path.exists()


def test_save_image_crop_valid_dimension(tmp_path: Path) -> None:
    """Verify that images meeting minimum dimension are written to disk."""
    valid_bytes = _create_test_png_bytes(150, 150)
    out_path = tmp_path / "images" / "valid.png"
    saved = _save_image_crop(valid_bytes, out_path, min_dim=100)
    assert saved is not None
    assert saved.exists()
    assert saved.stat().st_size > 0


def test_extract_markdown_visuals(tmp_path: Path) -> None:
    """Verify parsing and extracting images referenced in markdown files."""
    images_dir = tmp_path / "assets"
    images_dir.mkdir(parents=True)
    img_file = images_dir / "arch.png"
    img_file.write_bytes(_create_test_png_bytes(120, 120))

    md_file = tmp_path / "readme.md"
    md_file.write_text("# Title\n\n![Architecture](assets/arch.png)\n", encoding="utf-8")

    elements = extract_markdown_visual_elements(md_file, tmp_path / "out_images")
    assert len(elements) == 1
    assert elements[0].element_type == ElementType.ARCHITECTURE_DIAGRAM
    assert elements[0].source_doc == md_file.name
    assert elements[0].page_number == 1


def test_extract_docx_visual_elements(tmp_path: Path) -> None:
    """Verify extracting media images from a word docx zip archive."""
    docx_file = tmp_path / "test_doc.docx"
    valid_bytes = _create_test_png_bytes(120, 120)
    with zipfile.ZipFile(docx_file, "w") as zf:
        zf.writestr("word/media/image1.png", valid_bytes)

    out_dir = tmp_path / "docx_images"
    elements = extract_docx_visual_elements(docx_file, out_dir)
    assert len(elements) == 1
    assert elements[0].element_type == ElementType.IMAGE
    assert elements[0].source_doc == docx_file.name
    assert elements[0].image_path.exists()


def test_extract_pdf_visual_elements(tmp_path: Path) -> None:
    """Verify rendering vector drawings from a generated PDF document."""
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    for i in range(20):
        page.draw_line((10, i * 10), (100, i * 10))
    doc.save(str(pdf_path))
    doc.close()

    out_dir = tmp_path / "pdf_images"
    elements = extract_pdf_visual_elements(pdf_path, out_dir)
    assert len(elements) >= 1
    assert elements[0].element_type == ElementType.FLOWCHART
    assert elements[0].image_path.exists()


def test_extract_visual_elements_unsupported(tmp_path: Path) -> None:
    """Verify unsupported file formats return empty list without crashing."""
    txt_file = tmp_path / "doc.txt"
    txt_file.write_text("plain text", encoding="utf-8")
    elements = extract_visual_elements(txt_file, tmp_path / "out")
    assert elements == []


def test_encode_image_to_base64(tmp_path: Path) -> None:
    """Verify image file is correctly base64-encoded to string."""
    img_file = tmp_path / "test.png"
    img_file.write_bytes(b"hello_world")
    encoded = _encode_image_to_base64(img_file)
    assert encoded == "aGVsbG9fd29ybGQ="


def test_vision_system_prompt_content() -> None:
    """Verify system prompt contains instructions for tables, flowcharts, and architecture."""
    assert "TABLE" in VISION_SYSTEM_PROMPT
    assert "FLOWCHART" in VISION_SYSTEM_PROMPT
    assert "Markdown table" in VISION_SYSTEM_PROMPT


def test_get_cache_path() -> None:
    """Verify cache path appends .desc.json extension correctly."""
    img_path = Path("data/images/diagram.png")
    cache_path = _get_cache_path(img_path)
    assert cache_path == Path("data/images/diagram.png.desc.json")


def test_extract_content_text_formats() -> None:
    """Verify content extraction for both string and list structured payloads."""
    assert _extract_content_text("plain string") == "plain string"
    list_payload = [{"type": "text", "text": "line 1"}, {"type": "text", "text": "line 2"}]
    assert _extract_content_text(list_payload) == "line 1\nline 2"


def test_save_and_load_cached_description(tmp_path: Path) -> None:
    """Verify writing and reading cache files from disk."""
    cache_file = tmp_path / "test.png.desc.json"
    _save_cached_description(cache_file, "Cached text", "table")
    assert cache_file.exists()
    loaded = _load_cached_description(cache_file)
    assert loaded == "Cached text"


def test_describe_visual_element_cached(tmp_path: Path) -> None:
    """Verify describe_visual_element returns cached text if desc.json exists."""
    img_file = tmp_path / "flow.png"
    img_file.write_bytes(b"fake_image")
    cache_file = tmp_path / "flow.png.desc.json"
    cache_file.write_text(
        json.dumps({"description": "Cached flowchart explanation"}),
        encoding="utf-8",
    )

    element = ExtractedVisualElement(
        image_path=img_file,
        element_type=ElementType.FLOWCHART,
        source_doc="runbook.pdf",
        page_number=1,
    )

    desc = describe_visual_element(element)
    assert desc == "Cached flowchart explanation"


def test_describe_visual_element_vlm_invocation(tmp_path: Path) -> None:
    """Verify describe_visual_element calls VLM and persists cache when missing."""
    img_file = tmp_path / "arch.png"
    img_file.write_bytes(b"fake_image")

    element = ExtractedVisualElement(
        image_path=img_file,
        element_type=ElementType.ARCHITECTURE_DIAGRAM,
        source_doc="arch.pdf",
        page_number=4,
    )

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="Generated VLM architecture breakdown")

    with patch("app.multimodal.describer.get_vision_llm", return_value=mock_llm):
        desc = describe_visual_element(element)

    assert desc == "Generated VLM architecture breakdown"
    cache_file = tmp_path / "arch.png.desc.json"
    assert cache_file.exists()
    cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
    assert cached_data["description"] == "Generated VLM architecture breakdown"


def test_process_folder_visual_elements(tmp_path: Path) -> None:
    """Verify end-to-end folder scanning generates LangChain Document chunks."""
    images_dir = tmp_path / "assets"
    images_dir.mkdir(parents=True)
    img_file = images_dir / "table1.png"
    img_file.write_bytes(_create_test_png_bytes(120, 120))

    md_file = tmp_path / "spec.md"
    md_file.write_text("## Rates\n\n![Rate Limits](assets/table1.png)\n", encoding="utf-8")

    out_images = tmp_path / "output_images"
    with patch(
        "app.multimodal.pipeline.describe_visual_element",
        return_value="| Tier | RPS |\n|---|---|\n| Free | 10 |",
    ):
        chunks = process_folder_visual_elements(
            tmp_path,
            images_output_dir=out_images,
            archive_name="spec_v1",
        )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, Document)
    assert "| Tier | RPS |" in chunk.page_content
    assert chunk.metadata["source"] == "spec.md"
    assert chunk.metadata["page_number"] == 1
    assert chunk.metadata["is_visual"] is True
    assert chunk.metadata["archive_name"] == "spec_v1"
    assert "table1.png" in chunk.metadata["image_path"]


def test_enrich_citations_with_visual_metadata() -> None:
    """Verify citation enrichment maps image_path, page, and element_type."""
    citations = [
        Citation(
            source="runbook.pdf",
            section="Architecture Overview",
            passage_excerpt="Load balancer forwards traffic to web cluster.",
        ),
        Citation(
            source="readme.md",
            section="Introduction",
            passage_excerpt="EKIP is an intelligent platform.",
        ),
    ]
    chunks = [
        Document(
            page_content="Architecture diagram content",
            metadata={
                "source": "runbook.pdf",
                "section": "Architecture Overview",
                "image_path": "data/uploaded_docs/runbook/images/arch.png",
                "page_number": 5,
                "element_type": "architecture_diagram",
            },
        ),
    ]

    enriched = _enrich_citations(citations, chunks)
    assert enriched[0].image_path == "data/uploaded_docs/runbook/images/arch.png"
    assert enriched[0].page_number == 5
    assert enriched[0].element_type == "architecture_diagram"
    assert enriched[1].image_path is None
