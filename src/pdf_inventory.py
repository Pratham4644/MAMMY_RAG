
import pymupdf as fitz
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "Raw_data"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = []

pdf_files = sorted(RAW_DIR.rglob("*.pdf"))

print(f"\nFound {len(pdf_files)} PDF files\n")

for pdf_path in pdf_files:

    print(f"Inspecting: {pdf_path.name}")

    try:
        doc = fitz.open(pdf_path)

        total_chars = 0
        pages_with_text = 0
        pages_with_little_text = 0
        total_images = 0
        page_details = []

        for page_number, page in enumerate(doc, start=1):

            text = page.get_text("text")
            char_count = len(text.strip())

            images = page.get_images(full=True)
            image_count = len(images)

            total_chars += char_count
            total_images += image_count

            if char_count >= 50:
                pages_with_text += 1
            else:
                pages_with_little_text += 1

            page_details.append({
                "page": page_number,
                "characters": char_count,
                "embedded_images": image_count,
                "likely_image_based": char_count < 50
            })

        results.append({
            "filename": pdf_path.name,
            "file_size_mb": round(
                pdf_path.stat().st_size / (1024 * 1024), 2
            ),
            "pages": len(doc),
            "total_text_characters": total_chars,
            "pages_with_text": pages_with_text,
            "pages_with_little_text": pages_with_little_text,
            "embedded_image_references": total_images,
            "status": "success",
            "page_details": page_details
        })

        doc.close()

    except Exception as e:
        results.append({
            "filename": pdf_path.name,
            "status": "failed",
            "error": str(e)
        })

# Save JSON report
json_path = REPORT_DIR / "pdf_inventory.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Save CSV report
csv_path = REPORT_DIR / "pdf_inventory.csv"

fields = [
    "filename",
    "file_size_mb",
    "pages",
    "total_text_characters",
    "pages_with_text",
    "pages_with_little_text",
    "embedded_image_references",
    "status"
]

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for item in results:
        writer.writerow({
            key: item.get(key, "")
            for key in fields
        })

successful = sum(
    item["status"] == "success" for item in results
)

failed = len(results) - successful

total_pages = sum(
    item.get("pages", 0) for item in results
)

print("\n========== INVENTORY SUMMARY ==========")
print(f"PDF files   : {len(results)}")
print(f"Successful  : {successful}")
print(f"Failed      : {failed}")
print(f"Total pages : {total_pages}")
print(f"JSON report : {json_path}")
print(f"CSV report  : {csv_path}")
print("=======================================\n")
