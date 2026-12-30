
import requests
from retrieval.search import search_documents

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:3b"


def generate_answer(question, retrieved_chunks):

    # Convert retrieved chunks into context
    context = ""

    for index, chunk in enumerate(retrieved_chunks, start=1):
        context += f"""
        Context {index}
        Source: {chunk['source']}
        Page: {chunk['page']}
        Content: {chunk['text']}
        """

    # Instructions for the LLM
    system_prompt = """
    You are an assistant answering questions using organization documents.

    Rules:
    1. Answer using only the provided context.
    2. Do not invent facts or information.
    3. If the context does not contain the answer,
       clearly say that the information is not available.
    4. Keep the answer clear and easy to understand.
    5. Mention the source page numbers when relevant.
    """

    # Send request to Ollama
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": f"""
                Question: {question}

                Retrieved Context:
                {context}
                """
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=(10, 600)
    )

    response.raise_for_status()

    result = response.json()

    return result["message"]["content"]


# Test the LLM independently
if __name__ == "__main__":

    # question = "What is the law of conservation of energy?"

    # sample_chunks = [
    #     {
    #         "source": "physics.pdf",
    #         "page": 305,
    #         "text": (
    #             "The total energy of an isolated system "
    #             "remains constant."
    #         )
    #     }
    # ]

    # answer = generate_answer(question, sample_chunks)
    question = input("\nAsk a question: ")

    # Step 1: Retrieve relevant chunks
    retrieved_chunks = search_documents(question, top_k=5)

    if not retrieved_chunks:
        print("No relevant documents found.")
    else:

        # Step 2: Generate answer using Ollama
        answer = generate_answer(
            question,
            retrieved_chunks
        )

    print("\nGenerated Answer:")
    print(answer)
