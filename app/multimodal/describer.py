"""app.multimodal.describer — Vision-Language Model descriptor and caching.

Analyzes extracted engineering images, diagrams, flowcharts, and tables using
multimodal LLMs (Gemini / Ollama Qwen-VL / Moondream) to produce dense, searchable
text representations with local disk caching.
"""

import base64
import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langsmith import traceable

from app.core.llm import get_vision_llm
from app.core.tracing import (
    META_MODULE,
    RUN_TYPE_CHAIN,
    TAG_EKIP,
    add_trace_metadata,
    add_trace_tags,
)
from app.multimodal.models import ExtractedVisualElement

VISION_SYSTEM_PROMPT: str = (
    "You are an expert engineering document analyzer. Analyze this technical image "
    "(architecture diagram, flowchart, sequence diagram, table, or system screenshot).\n"
    "1. If it is a TABLE: Output a complete, well-formatted Markdown table with all columns, "
    "rows, units, and values.\n"
    "2. If it is a FLOWCHART or SEQUENCE DIAGRAM: Describe all components, communication "
    "protocols (HTTP, gRPC, Kafka), data flow directions, decision diamonds, "
    "and failure branches.\n"
    "3. If it is an ARCHITECTURE SCHEMATIC: Describe all services, database clusters, VPCs, "
    "and network paths.\n"
    "4. If it is a SCREENSHOT or METRIC GRAPH: Detail all displayed metrics, axes, and states.\n"
    "Provide a dense, structured, factual description for technical search and citation."
)


def _encode_image_to_base64(path: Path) -> str:
    """Read image bytes from disk and return as base64 encoded string.

    Args:
        path: Filesystem path to image.

    Returns:
        Base64 ASCII string.
    """
    with path.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _get_cache_path(image_path: Path) -> Path:
    """Return the filesystem path for an image's description cache file.

    Args:
        image_path: Image path.

    Returns:
        Path object with .desc.json extension.
    """
    return image_path.with_suffix(image_path.suffix + ".desc.json")


def _load_cached_description(cache_path: Path) -> str | None:
    """Read previously generated description from disk cache if present.

    Args:
        cache_path: Cache file path.

    Returns:
        Cached text string or None if not found.
    """
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "description" in data:
                return str(data["description"])
        except Exception:
            pass
    return None


def _save_cached_description(cache_path: Path, description: str, element_type: str) -> None:
    """Persist generated visual description to disk cache.

    Args:
        cache_path: Cache file path.
        description: Generated text description.
        element_type: Visual element category.
    """
    try:
        payload = {"description": description, "element_type": element_type}
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def _extract_content_text(content: Any) -> str:
    """Extract plain text string from model response content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "\n".join(parts).strip()
    return str(content)


@traceable(
    name="multimodal.describe_visual_element",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, "multimodal", "vlm"],
    metadata={META_MODULE: "app.multimodal.describer"},
)
def describe_visual_element(
    element: ExtractedVisualElement,
    vision_llm: BaseChatModel | None = None,
) -> str:
    """Generate structured markdown description for a visual document element.

    Args:
        element: Extracted visual element object.
        vision_llm: Optional vision LLM instance (defaults to get_vision_llm()).

    Returns:
        Structured textual description or Markdown table representation.
    """
    cache_path = _get_cache_path(element.image_path)
    cached = _load_cached_description(cache_path)
    if cached:
        return cached

    b64_image = _encode_image_to_base64(element.image_path)
    prompt_text = (
        f"{VISION_SYSTEM_PROMPT}\n\n"
        f"Document: {element.source_doc} (Page {element.page_number})"
    )
    if element.caption:
        prompt_text += f"\nCaption/Title: {element.caption}"

    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt_text},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64_image}"},
            },
        ]
    )

    llm = vision_llm or get_vision_llm()
    response = llm.invoke([message])
    desc_text = _extract_content_text(response.content)

    _save_cached_description(cache_path, desc_text, element.element_type.value)
    add_trace_tags([f"type:{element.element_type.value}"])
    add_trace_metadata({"source_doc": element.source_doc, "page": element.page_number})
    return desc_text
