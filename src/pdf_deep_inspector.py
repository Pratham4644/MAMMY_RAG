import pymupdf as fitz
import pymupdf
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "Raw_data"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

summary_rows = []
page_rows = []

pdf_files = sorted(RAW_DIR.rglob("*.pdf"))

print(f"\nDeep inspection: {len(pdf_files)} PDFs\n")

for pdf_path in pdf_files:

    print(f"Inspecting: {pdf_path.name}")

    try:
        doc = pymupdf.open(pdf_path)

        total_chars = 0
        total_words = 0
        total_image_refs = 0
        document_xrefs = set()
        low_text_pages = 0
        image_rich_pages = 0

        for page_number, page in enumerate(doc, start=1):

            text = page.get_text("text").strip()
            words = page.get_text("words")

            chars = len(text)
            word_count = len(words)

            images = page.get_images(full=True)

            image_xrefs = {
                image[0] for image in images
                if image and image[0] > 0
            }

            image_count = len(images)

            total_chars += chars
            total_words += word_count
            total_image_refs += image_count

            document_xrefs.update(image_xrefs)

            if chars < 50:
                low_text_pages += 1

            if image_count >= 5:
                image_rich_pages += 1

            page_rows.append({
                "filename": pdf_path.name,
                "page_number": page_number,
                "characters": chars,
                "words": word_count,
                "image_references": image_count,
                "unique_image_xrefs_on_page": len(image_xrefs),
                "page_width": round(page.rect.width, 2),
                "page_height": round(page.rect.height, 2),
                "low_text_candidate": chars < 50,
                "image_rich_candidate": image_count >= 5
            })

        summary_rows.append({
            "filename": pdf_path.name,
            "pages": len(doc),
            "total_characters": total_chars,
            "total_words": total_words,
            "total_image_references": total_image_refs,
            "unique_image_xrefs": len(document_xrefs),
            "low_text_pages": low_text_pages,
            "image_rich_pages": image_rich_pages,
            "status": "success"
        })

        doc.close()

    except Exception as e:

        print(f"ERROR: {e}")

        summary_rows.append({
            "filename": pdf_path.name,
            "status": "failed",
            "error": str(e)
        })


def save_csv(filename, rows):

    if not rows:
        return

    output_path = REPORT_DIR / filename

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {output_path}")


save_csv("deep_inspection_summary.csv", summary_rows)
save_csv("page_level_analysis.csv", page_rows)

successful = sum(
    row["status"] == "success"
    for row in summary_rows
)

print("\n========== DEEP INSPECTION ==========")
print(f"PDFs inspected       : {successful}")
print(f"Total page records   : {len(page_rows)}")
print(f"Summary reports      : 1")
print(f"Page-level reports   : 1")
print("====================================\n")
