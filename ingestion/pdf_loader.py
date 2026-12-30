
import pymupdf
import json
from pathlib import Path

from ingestion.cleaner import clean_text
from ingestion.advanced_cleaner import (
    find_repeated_lines,
    remove_repeated_lines
)


def extract_pdf(pdf_path):

    pdf_path = Path(pdf_path)

    output_path = Path("data/extracted") / f"{pdf_path.stem}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    extracted_data = {
        "document_name": pdf_path.name,
        "total_pages": 0,
        "pages": []
    }

    # 1. Extract and clean each page
    with pymupdf.open(pdf_path) as pdf:

        extracted_data["total_pages"] = len(pdf)

        for page_number, page in enumerate(pdf, start=1):

            raw_text = page.get_text("text")
            cleaned_text = clean_text(raw_text)

            extracted_data["pages"].append({
                "page_number": page_number,
                "text": cleaned_text
            })

    # 2. Detect repeated lines
    repeated_lines = find_repeated_lines(
        extracted_data["pages"],
        threshold=0.6
    )

    print("Repeated lines:", repeated_lines)

    # 3. Remove repeated lines
    extracted_data["pages"] = remove_repeated_lines(
        extracted_data["pages"],
        repeated_lines
    )

    # 4. Save FINAL cleaned data
    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            extracted_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("PDF extraction completed!")
    print("JSON saved:", output_path)

    return output_path


if __name__ == "__main__":

    pdf_path = "documents/College_Physics_2e-WEB_7Zesafu-23-1473.pdf"

    extract_pdf(pdf_path)
