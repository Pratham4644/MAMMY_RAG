
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from io import BytesIO

import pymupdf
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
OUTPUT_DIR = ROOT / "data" / "visual_assets"

ANALYSIS_CSV = REPORT_DIR / "page_level_analysis.csv"

EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "venv311",
    "__pycache__", "node_modules",
    "visual_assets", "page_previews"
}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger("mama.visual")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def discover_pdfs():
    results = []

    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue

        relative_parts = path.relative_to(ROOT).parts

        if any(part.lower() in EXCLUDED_DIRS
               for part in relative_parts):
            continue

        results.append(path)

    return sorted(results, key=lambda p: str(p).lower())


def load_candidates():
    if not ANALYSIS_CSV.exists():
        raise FileNotFoundError(
            f"Page analysis CSV missing: {ANALYSIS_CSV}"
        )

    candidates = defaultdict(list)

    with ANALYSIS_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f)

        required = {
            "filename", "page_number",
            "image_references", "characters"
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"CSV missing columns: {sorted(missing)}"
            )

        for row in reader:
            filename = Path(row["filename"]).name

            image_refs = int(row["image_references"] or 0)
            chars = int(row["characters"] or 0)

            image_rich = (
                row.get("image_rich_candidate", "").lower()
                == "true"
            )

            low_text = (
                row.get("low_text_candidate", "").lower()
                == "true"
            )

            if image_rich or (low_text and image_refs > 0):
                candidates[filename.lower()].append({
                    "page_number": int(row["page_number"]),
                    "characters": chars,
                    "image_references": image_refs,
                    "image_rich": image_rich,
                    "low_text": low_text,
                })

    return candidates


def render_page(page, dpi):
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(dpi / 72, dpi / 72),
        colorspace=pymupdf.csRGB,
        alpha=False
    )

    return pix.tobytes("png")


def process_pdf(
    pdf_path,
    candidates,
    dpi,
    pdf_hash_cache,
    image_hash_cache,
    manifest
):
    document = pymupdf.open(pdf_path)

    pdf_hash = pdf_hash_cache.get(pdf_path)

    if pdf_hash is None:
        pdf_hash = sha256_file(pdf_path)
        pdf_hash_cache[pdf_path] = pdf_hash

    doc_output = OUTPUT_DIR / pdf_path.stem
    doc_output.mkdir(parents=True, exist_ok=True)

    saved = 0
    duplicates = 0

    try:
        for item in candidates:
            page_number = item["page_number"]
            page_index = page_number - 1

            if not 0 <= page_index < len(document):
                logger.warning(
                    "Invalid page %s in %s",
                    page_number, pdf_path.name
                )
                continue

            page = document[page_index]
            png_bytes = render_page(page, dpi)

            image_hash = hashlib.sha256(
                png_bytes
            ).hexdigest()

            width, height = Image.open(
                BytesIO(png_bytes)
            ).size

            existing_path = image_hash_cache.get(image_hash)

            if existing_path is not None:
                duplicates += 1
                relative_path = existing_path

            else:
                image_path = (
                    doc_output / f"page_{page_number:04d}.png"
                )

                image_path.write_bytes(png_bytes)

                relative_path = str(
                    image_path.relative_to(ROOT)
                )

                image_hash_cache[image_hash] = relative_path
                saved += 1

            record = {
                "asset_id": image_hash,
                "asset_type": "rendered_pdf_page",
                "source_pdf": pdf_path.name,
                "source_pdf_sha256": pdf_hash,
                "page_number": page_number,
                "page_index": page_index,
                "image_path": relative_path,
                "sha256": image_hash,
                "duplicate": existing_path is not None,
                "width": width,
                "height": height,
                "dpi": dpi,
                "characters": item["characters"],
                "image_references": item["image_references"],
                "image_rich_candidate": item["image_rich"],
                "low_text_candidate": item["low_text"],
                "extracted_text": page.get_text("text").strip()
            }

            manifest.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    finally:
        document.close()

    logger.info(
        "%s | saved=%d | duplicate references=%d",
        pdf_path.name, saved, duplicates
    )

    return saved, duplicates


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pdf", type=str, default=None)

    args = parser.parse_args()

    if args.dpi < 72 or args.dpi > 300:
        parser.error("--dpi must be between 72 and 300")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Project root: %s", ROOT)
    logger.info("Analysis CSV: %s", ANALYSIS_CSV)

    pdf_files = discover_pdfs()

    logger.info("PDFs discovered: %d", len(pdf_files))

    if not pdf_files:
        raise RuntimeError(
            "No PDFs discovered. Check your project folder."
        )

    if args.pdf:
        matches = [
            p for p in pdf_files
            if p.name.lower() == args.pdf.lower()
        ]

        if not matches:
            available = "\n".join(
                str(p.relative_to(ROOT))
                for p in pdf_files[:30]
            )

            raise FileNotFoundError(
                f"PDF not found: {args.pdf}\n"
                f"Discovered PDFs:\n{available}"
            )

        pdf_files = matches

    if args.limit:
        pdf_files = pdf_files[:args.limit]

    candidates = load_candidates()

    available_names = {p.name.lower() for p in pdf_files}

    selected = {
        name: pages
        for name, pages in candidates.items()
        if name in available_names
    }

    logger.info(
        "PDFs with visual candidates: %d",
        len(selected)
    )

    for path in pdf_files:
        count = len(selected.get(path.name.lower(), []))
        logger.info("%s: %d candidate pages", path.name, count)

    if not selected:
        raise RuntimeError(
            "No matching candidate pages. "
            "Check CSV filenames against discovered PDFs."
        )

    manifest_path = OUTPUT_DIR / "visual_manifest.jsonl"

    total_saved = 0
    total_duplicates = 0
    processed = 0

    pdf_hash_cache = {}
    image_hash_cache = {}

    with manifest_path.open(
        "w", encoding="utf-8"
    ) as manifest:

        for pdf_path in pdf_files:
            pages = selected.get(pdf_path.name.lower(), [])

            if not pages:
                continue

            logger.info(
                "Processing %s (%d pages)",
                pdf_path.name, len(pages)
            )

            saved, duplicates = process_pdf(
                pdf_path,
                pages,
                args.dpi,
                pdf_hash_cache,
                image_hash_cache,
                manifest
            )

            processed += 1
            total_saved += saved
            total_duplicates += duplicates

    summary = {
        "pdfs_discovered": len(discover_pdfs()),
        "pdfs_processed": processed,
        "unique_visual_pages": total_saved,
        "duplicate_references": total_duplicates,
        "manifest_records": sum(
            len(pages) for pages in selected.values()
            if pages
        ),
        "dpi": args.dpi,
        "manifest": str(manifest_path)
    }

    (OUTPUT_DIR / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    logger.info("PIPELINE COMPLETE")
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
