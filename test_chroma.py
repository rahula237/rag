
# import chromadb

# # Create a persistent local database
# client = chromadb.PersistentClient(path="./vector_db")

# # Create or access a collection
# collection = client.get_or_create_collection(
#     name="organization_documents"
# )

# # Insert sample documents
# collection.upsert(
#     ids=["doc1", "doc2"],
#     documents=[
#         "Employees are eligible for annual leave.",
#         "The software team uses Angular and Node.js."
#     ],
#     metadatas=[
#         {"source": "hr_policy.pdf", "page": 1},
#         {"source": "technical_guide.pdf", "page": 5}
#     ]
# )

# # Search for relevant information
# queries = [
#     "What technologies does the software team use?",
#     "tech that team use?",
#     "Which programming languages are used?",
#     "What is the employee leave policy?"
# ]

# for query in queries:
#     results = collection.query(
#         query_texts=[query],
#         n_results=2
#     )

#     print(f"\nQuery: {query}")

#     # for doc, distance in zip(
#     #     results["documents"][0],
#     #     results["distances"][0]
#     # ):
#         # print(f"Distance: {distance:.4f} | Document: {doc}")

# from ingestion.chunker import create_chunks

# sample_text = """
# Employees are eligible for annual leave.
# Employees must submit their leave request to their manager.

# The manager must review and approve the leave request.
# Unused annual leave may be carried forward according to company policy.

# Employees are also eligible for sick leave.
# A medical certificate may be required for extended sick leave.
# """

# chunks = create_chunks(sample_text)

# # for index, chunk in enumerate(chunks, start=1):

#     # print(f"\n--- Chunk {index} ---")
#     # print(chunk)



# from sentence_transformers import SentenceTransformer

# # Load the pretrained embedding model
# model = SentenceTransformer("all-MiniLM-L6-v2")

# # Sample documents
# sentences = [
#     "The software team uses Angular and Node.js.",
#     "Employees are eligible for annual leave.",
#     "Developers build applications using programming languages."
# ]

# # Convert sentences into embeddings
# embeddings = model.encode(sentences)

# # Inspect results
# print("Number of sentences:", len(sentences))
# print("Embedding dimensions:", embeddings.shape)

# print("\nFirst sentence embedding:")
# print(embeddings[0])




import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./vector_db")

# 3. Create a collection
collection = client.get_or_create_collection(
    name="organization_documents_minilm",
    metadata={"hnsw:space": "cosine"}
)

# 4. Sample document chunks
documents = [
    "Employees are eligible for annual leave.",
    "The software team uses Angular and Node.js.",
    "Employees can apply for sick leave through HR."
]

ids = ["chunk_1", "chunk_2", "chunk_3"]

metadatas = [
    {"source": "hr_policy.pdf", "page": 1},
    {"source": "technical_guide.pdf", "page": 5},
    {"source": "hr_policy.pdf", "page": 2}
]

# 5. Generate embeddings
embeddings = model.encode(
    documents,
    normalize_embeddings=True
).tolist()

# 6. Store documents, embeddings and metadata
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)

# 7. Search using a question
query = "What technologies does the software team use?"

query_embedding = model.encode(
    [query],
    normalize_embeddings=True
).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=2
)

print(results)