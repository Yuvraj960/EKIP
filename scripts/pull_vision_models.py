"""scripts.pull_vision_models — Pre-configured local Vision LLM downloader for Ollama.

Checks Ollama status and pulls pre-configured Vision Language Models (VLMs)
tailored for engineering document intelligence:
- qwen2.5-vl:3b (Recommended for RTX 4050 6GB VRAM, fast OCR and diagram parsing)
- moondream (Lightweight fallback for low-RAM CPUs)

Usage:
    python scripts/pull_vision_models.py [--model qwen2.5-vl:3b|moondream] [--all]
"""

import argparse
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

DEFAULT_VISION_MODEL: str = "qwen2.5-vl:3b"
FALLBACK_VISION_MODEL: str = "moondream"
OLLAMA_PING_URL: str = "http://localhost:11434/api/tags"


def _check_ollama_cli() -> bool:
    """Verify whether the ollama command-line executable exists in system PATH.

    Returns:
        True if ollama executable is found, False otherwise.
    """
    return shutil.which("ollama") is not None


def _check_ollama_running() -> bool:
    """Verify whether local Ollama daemon service is responding to HTTP requests.

    Returns:
        True if Ollama server responds, False otherwise.
    """
    try:
        req = urllib.request.Request(OLLAMA_PING_URL, method="GET")
        with urllib.request.urlopen(req, timeout=3) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _pull_single_model(model_name: str) -> bool:
    """Invoke ollama pull command for a specific model tag.

    Args:
        model_name: Name or tag of the Ollama model.

    Returns:
        True if pull succeeded, False otherwise.
    """
    print(f"\n[EKIP Multimodal] Pulling Vision Model: {model_name}...")
    try:
        proc = subprocess.run(["ollama", "pull", model_name], check=True)
        return proc.returncode == 0
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"[EKIP Multimodal] Error pulling {model_name}: {exc}", file=sys.stderr)
        return False


def pull_vision_models(model: str = DEFAULT_VISION_MODEL, pull_all: bool = False) -> int:
    """Coordinate verification and pulling of local vision language models.

    Args:
        model: Specific model tag to pull.
        pull_all: Whether to pull both primary and fallback models.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    if not _check_ollama_cli():
        print("[Error] 'ollama' executable not found in PATH.", file=sys.stderr)
        print("Please download and install Ollama from https://ollama.com", file=sys.stderr)
        return 1

    if not _check_ollama_running():
        print("[Warning] Ollama daemon is not responding at localhost:11434.", file=sys.stderr)
        print("Starting Ollama background service is required before pulling models.")

    targets = [DEFAULT_VISION_MODEL, FALLBACK_VISION_MODEL] if pull_all else [model]
    success = True
    for target in targets:
        if not _pull_single_model(target):
            success = False

    if success:
        print("\n" + "=" * 60)
        print("  Vision Models Ready for Local Multimodal RAG!")
        print("=" * 60)
        print("To activate in EKIP, update your .env file:")
        print("  VISION_ENGINE=LOCAL")
        print(f"  VISION_MODEL={targets[0]}")
        print("=" * 60)
        return 0
    return 1


def main() -> int:
    """CLI argument parser and entry point.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Pull pre-configured local Vision LLMs for EKIP Multimodal RAG."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_VISION_MODEL,
        help=f"Model tag to pull (default: {DEFAULT_VISION_MODEL})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Pull both primary (qwen2.5-vl:3b) and fallback (moondream) models",
    )
    args = parser.parse_args()
    return pull_vision_models(model=args.model, pull_all=args.all)


if __name__ == "__main__":
    sys.exit(main())
