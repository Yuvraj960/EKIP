"""app.multimodal.extractor — Visual document element extractor.

Extracts diagrams, flowcharts, tables, and embedded images from engineering
documents (PDF, DOCX, Markdown) using PyMuPDF and file structure heuristics.
"""

import io
import re
import zipfile
from pathlib import Path

import pymupdf
from PIL import Image

from app.core.config import settings
from app.multimodal.models import ElementType, ExtractedVisualElement

MARKDOWN_IMAGE_REGEX = re.compile(r"!\[(.*?)\]\((.*?)\)")


def _save_image_crop(
    image_bytes: bytes,
    output_path: Path,
    min_dim: int,
) -> Path | None:
    """Validate image dimensions and write image file to disk.

    Args:
        image_bytes: Raw image byte buffer.
        output_path: Target filesystem path.
        min_dim: Minimum width and height in pixels.

    Returns:
        Path if image exceeds min_dim and was written, else None.
    """
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if width < min_dim or height < min_dim:
                return None
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(str(output_path))
            return output_path
    except Exception:
        return None


def _extract_page_raster_images(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    page_num: int,
    source_stem: str,
    output_dir: Path,
) -> list[ExtractedVisualElement]:
    """Extract embedded bitmap images from a single PDF page.

    Args:
        doc: Open PyMuPDF document instance.
        page: Target page object.
        page_num: 1-indexed page number.
        source_stem: Document filename stem for naming.
        output_dir: Target directory for image storage.

    Returns:
        List of extracted image elements.
    """
    elements: list[ExtractedVisualElement] = []
    min_dim = settings.min_image_dimension

    for idx, img_info in enumerate(page.get_images(full=True), start=1):
        xref = img_info[0]
        base_img = doc.extract_image(xref)
        if not base_img:
            continue

        ext = base_img.get("ext", "png")
        out_path = output_dir / f"{source_stem}_p{page_num}_img{idx}.{ext}"
        saved = _save_image_crop(base_img["image"], out_path, min_dim)
        if saved:
            elements.append(
                ExtractedVisualElement(
                    image_path=saved,
                    element_type=ElementType.IMAGE,
                    page_number=page_num,
                    source_doc=f"{source_stem}.pdf",
                )
            )
    return elements


def _extract_page_vector_drawings(
    page: pymupdf.Page,
    page_num: int,
    source_stem: str,
    output_dir: Path,
) -> list[ExtractedVisualElement]:
    """Render page regions containing complex vector flowcharts or tables.

    Args:
        page: Target page object.
        page_num: 1-indexed page number.
        source_stem: Document filename stem for naming.
        output_dir: Target directory for image storage.

    Returns:
        List of extracted vector drawing elements.
    """
    drawings = page.get_drawings()
    tables = page.find_tables()
    elements: list[ExtractedVisualElement] = []

    if len(drawings) > 15 or len(tables.tables) > 0:
        pix = page.get_pixmap(dpi=150)
        out_path = output_dir / f"{source_stem}_p{page_num}_diagram.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out_path))

        el_type = ElementType.TABLE if len(tables.tables) > 0 else ElementType.FLOWCHART
        elements.append(
            ExtractedVisualElement(
                image_path=out_path,
                element_type=el_type,
                page_number=page_num,
                source_doc=f"{source_stem}.pdf",
                caption=f"Page {page_num} schematic diagram/table",
            )
        )
    return elements


def extract_pdf_visual_elements(
    pdf_path: Path,
    output_dir: Path,
) -> list[ExtractedVisualElement]:
    """Extract embedded images and rendered vector diagrams from a PDF document.

    Args:
        pdf_path: Path to the target PDF document.
        output_dir: Destination folder where extracted images are stored.

    Returns:
        List of all discovered visual elements.
    """
    elements: list[ExtractedVisualElement] = []
    source_stem = pdf_path.stem

    with pymupdf.open(str(pdf_path)) as doc:
        for page_num in range(1, len(doc) + 1):
            page = doc[page_num - 1]
            elements.extend(
                _extract_page_raster_images(doc, page, page_num, source_stem, output_dir)
            )
            elements.extend(
                _extract_page_vector_drawings(page, page_num, source_stem, output_dir)
            )

    return elements


def extract_markdown_visual_elements(
    md_path: Path,
    output_dir: Path,
) -> list[ExtractedVisualElement]:
    """Discover linked images within a Markdown document.

    Args:
        md_path: Path to the markdown file.
        output_dir: Destination directory.

    Returns:
        List of referenced visual elements.
    """
    text = md_path.read_text(encoding="utf-8", errors="ignore")
    elements: list[ExtractedVisualElement] = []
    parent_dir = md_path.parent

    for match in MARKDOWN_IMAGE_REGEX.finditer(text):
        caption, rel_path = match.group(1), match.group(2)
        local_img = (parent_dir / rel_path).resolve()
        if local_img.exists() and local_img.is_file():
            elements.append(
                ExtractedVisualElement(
                    image_path=local_img,
                    element_type=ElementType.ARCHITECTURE_DIAGRAM,
                    page_number=1,
                    source_doc=md_path.name,
                    caption=caption or local_img.stem,
                )
            )
    return elements


def extract_docx_visual_elements(
    docx_path: Path,
    output_dir: Path,
) -> list[ExtractedVisualElement]:
    """Extract embedded media images from a Word (.docx) archive.

    Args:
        docx_path: Path to the docx document.
        output_dir: Destination directory.

    Returns:
        List of extracted visual elements.
    """
    elements: list[ExtractedVisualElement] = []
    source_stem = docx_path.stem
    min_dim = settings.min_image_dimension

    try:
        with zipfile.ZipFile(docx_path) as zf:
            media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
            for idx, m_file in enumerate(media_files, start=1):
                data = zf.read(m_file)
                suffix = Path(m_file).suffix
                out_path = output_dir / f"{source_stem}_docx_img_{idx}{suffix}"
                saved = _save_image_crop(data, out_path, min_dim)
                if saved:
                    elements.append(
                        ExtractedVisualElement(
                            image_path=saved,
                            element_type=ElementType.IMAGE,
                            page_number=1,
                            source_doc=docx_path.name,
                        )
                    )
    except Exception:
        pass

    return elements


def extract_visual_elements(
    file_path: Path,
    output_dir: Path,
) -> list[ExtractedVisualElement]:
    """Extract visual elements from a document dispatching by file extension.

    Args:
        file_path: Path to target document (PDF, DOCX, Markdown).
        output_dir: Destination directory for image crops.

    Returns:
        List of extracted visual elements.
    """
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf_visual_elements(file_path, output_dir)
    if ext in (".md", ".markdown"):
        return extract_markdown_visual_elements(file_path, output_dir)
    if ext == ".docx":
        return extract_docx_visual_elements(file_path, output_dir)
    return []
