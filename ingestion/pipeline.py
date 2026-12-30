
import json
from pathlib import Path

import chromadb

from ingestion.pdf_loader import extract_pdf
from ingestion.chunker import create_chunks
from ingestion.embedder import TextEmbedder


# 1. Initialize embedding model
embedder = TextEmbedder()


# 2. Connect to ChromaDB
client = chromadb.PersistentClient(
    path="./vector_db"
)

collection = client.get_or_create_collection(
    name="organization_documents_minilm",
    metadata={"hnsw:space": "cosine"}
)


def ingest_pdf(pdf_path):

    pdf_path = Path(pdf_path)

    # 3. Generate cleaned JSON using PDF loader
    json_path = extract_pdf(pdf_path)

    # 4. Read the extracted JSON
    with open(json_path, "r", encoding="utf-8") as file:
        extracted_data = json.load(file)

    all_chunks = []
    all_ids = []
    all_metadatas = []

    # 5. Process each page
    for page in extracted_data["pages"]:

        chunks = create_chunks(page["text"])

        for chunk_index, chunk_text in enumerate(chunks, start=1):

            chunk_id = (
                f"{pdf_path.stem}_"
                f"page{page['page_number']}_"
                f"chunk{chunk_index}"
            )

            all_ids.append(chunk_id)
            all_chunks.append(chunk_text)

            all_metadatas.append({
                "source": pdf_path.name,
                "page": page["page_number"],
                "chunk_index": chunk_index
            })

    if not all_chunks:
        print("No chunks generated.")
        return

    # 6. Generate embeddings
    embeddings = embedder.generate_embeddings(
        all_chunks
    ).tolist()

    # 7. Store in ChromaDB
    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas
    )

    print("\nPDF ingestion completed!")
    print("Document:", pdf_path.name)
    print("Total pages:", extracted_data["total_pages"])
    print("Total chunks:", len(all_chunks))
    print("Total records in collection:", collection.count())


if __name__ == "__main__":

    pdf_path = "documents/College_Physics_2e-WEB_7Zesafu-23-1473.pdf"

    ingest_pdf(pdf_path)
