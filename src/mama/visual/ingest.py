from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

from mama.chunks.io import sha256_file
from mama.settings import Settings

logger = logging.getLogger("mama.visual.ingest")

VISUAL_CHUNK_PREFIX = "visual:"


def visual_chunk_id(asset_id: str) -> str:
    return f"{VISUAL_CHUNK_PREFIX}{asset_id}"


def parse_asset_id(chunk_id: str) -> str:
    if chunk_id.startswith(VISUAL_CHUNK_PREFIX):
        return chunk_id[len(VISUAL_CHUNK_PREFIX) :]
    return chunk_id


def iter_manifest(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} invalid JSON") from exc


def manifest_row_to_chunk(row: dict[str, Any], root: Path) -> dict[str, Any]:
    asset_id = row["asset_id"]
    page = int(row["page_number"])
    text = (row.get("extracted_text") or "").strip()
    if not text:
        text = (
            "[Rendered PDF page indexed as a visual asset; "
            "on-page text extraction was minimal. Diagrams or layouts may dominate.]"
        )

    image_path = row.get("image_path") or ""
    rel_image = image_path
    try:
        rel_image = str(Path(image_path).as_posix())
    except (TypeError, ValueError):
        pass

    flags = []
    if row.get("image_rich_candidate"):
        flags.append("image_rich")
    if row.get("low_text_candidate"):
        flags.append("low_text")

    header = f"Visual page render | {row['source_pdf']} | page {page}"
    if flags:
        header += f" | {', '.join(flags)}"

    return {
        "chunk_id": visual_chunk_id(asset_id),
        "asset_id": asset_id,
        "source_pdf": row["source_pdf"],
        "source_pdf_sha256": row.get("source_pdf_sha256"),
        "page_start": page,
        "page_end": page,
        "page_number": page,
        "text": text,
        "index_text": f"{header}\n\n{text}",
        "image_path": rel_image,
        "asset_type": row.get("asset_type", "rendered_pdf_page"),
        "image_rich_candidate": bool(row.get("image_rich_candidate")),
        "low_text_candidate": bool(row.get("low_text_candidate")),
        "characters": row.get("characters"),
        "modality": "visual",
    }


def build_visual_chunks_jsonl(settings: Settings) -> dict[str, Any]:
    manifest = settings.visual_manifest
    if not manifest.is_file():
        raise FileNotFoundError(f"Visual manifest missing: {manifest}")

    out_path = settings.visual_chunks_jsonl
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with out_path.open("w", encoding="utf-8") as out:
        for row in iter_manifest(manifest):
            chunk = manifest_row_to_chunk(row, settings.root)
            out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            count += 1

    summary = {
        "visual_chunks_path": str(out_path.relative_to(settings.root)),
        "manifest_path": str(manifest.relative_to(settings.root)),
        "manifest_sha256": sha256_file(manifest),
        "chunk_count": count,
    }
    summary_path = out_path.parent / "visual_chunking_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote %d visual chunks -> %s", count, out_path)
    return summary


def load_visual_chunks(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows