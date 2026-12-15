
import pymupdf
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "Raw_data"
REPORT_DIR = ROOT / "reports"
PREVIEW_DIR = REPORT_DIR / "page_previews"

REPORT_DIR.mkdir(exist_ok=True)
PREVIEW_DIR.mkdir(exist_ok=True)

# Representative pages: page numbers are 1-based.
TARGETS = [
    ("Pregnancy Book 2024.pdf", [6, 32]),
    ("BNS-042 Block-2.pdf", [1, 93, 151]),
    ("4299609646262586.pdf", [1, 2, 199]),
    ("MCPC-2nd-ed.pdf", [2, 224, 466]),
    ("Arbor-The-Pregnancy-Book-2025-v1.pdf", [19, 31]),
]

rows = []

for filename, page_numbers in TARGETS:

    pdf_path = RAW_DIR / filename

    if not pdf_path.exists():
        print(f"NOT FOUND: {filename}")
        continue

    print(f"\nInspecting: {filename}")

    try:
        doc = pymupdf.open(pdf_path)

        for page_number in page_numbers:

            if page_number > len(doc):
                continue

            page = doc[page_number - 1]

            text = page.get_text("text").strip()

            # Actual image occurrences and their properties.
            image_info = page.get_image_info(xrefs=True)

            # Unique image XREFs on this page.
            unique_xrefs = {
                item["xref"]
                for item in image_info
                if item.get("xref", 0) > 0
            }

            # Vector drawing information.
            drawings = page.get_drawings()

            total_image_area = 0

            for item in image_info:

                bbox = item.get("bbox")

                if bbox:
                    rect = pymupdf.Rect(bbox)
                    total_image_area += rect.get_area()

                rows.append({
                    "filename": filename,
                    "page_number": page_number,
                    "xref": item.get("xref", 0),
                    "width": item.get("width", 0),
                    "height": item.get("height", 0),
                    "bbox": str(item.get("bbox", "")),
                    "colorspace": item.get("colorspace", 0),
                    "bpc": item.get("bpc", 0)
                })

            page_area = page.rect.get_area()

            image_coverage = (
                total_image_area / page_area
                if page_area else 0
            )

            print(f"\nPage: {page_number}")
            print(f"Characters: {len(text)}")
            print(f"Image occurrences: {len(image_info)}")
            print(f"Unique image XREFs: {len(unique_xrefs)}")
            print(f"Vector drawings: {len(drawings)}")
            print(f"Approx. summed image coverage: {image_coverage:.2%}")

            # Save page preview for visual verification.
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(1.2, 1.2),
                alpha=False
            )

            safe_name = pdf_path.stem.replace(" ", "_")

            preview_path = (
                PREVIEW_DIR /
                f"{safe_name}_page_{page_number}.png"
            )

            pix.save(preview_path)

            print(f"Preview saved: {preview_path}")

        doc.close()

    except Exception as error:
        print(f"ERROR: {error}")


if rows:

    output = REPORT_DIR / "image_occurrence_diagnostics.csv"

    with open(
        output,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nImage report saved: {output}")

print("\n========== DIAGNOSTICS COMPLETE ==========")
print(f"Image occurrence records: {len(rows)}")
print(f"Page previews: {PREVIEW_DIR}")
print("==========================================")
