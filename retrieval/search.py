import chromadb
from sentence_transformers import SentenceTransformer


# 1. Load the same embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./vector_db")

collection = client.get_collection(
    name="organization_documents_minilm"
)

retrieved_chunks = []
def search_documents(query, top_k=5):

    # 3. Convert user question into embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    ).tolist()

    # 4. Search ChromaDB
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )

    # 5. Display retrieved results
    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        print(f"\nResult {i + 1}")
        print("Source:", metadata["source"])
        print("Page:", metadata["page"])
        print("Distance:", round(distance, 4))
        print("Content:", document)
        chunk = {
            "source": metadata["source"],
            "page": metadata["page"],
            "text": document
        }

        retrieved_chunks.append(chunk)

    return retrieved_chunks



if __name__ == "__main__":

    question = input("Ask a question: ")

    search_documents(question)