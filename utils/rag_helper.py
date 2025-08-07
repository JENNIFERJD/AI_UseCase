# utils/rag_helper.py

# Changed imports to use the in-memory functions from embeddings.py
from models.embeddings import load_documents, create_in_memory_vector_store, get_embeddings_model, similarity_search_in_memory

def get_rag_context(query: str, k: int = 4) -> str:
    """
    Retrieves relevant document chunks from the in-memory vector store based on a user query.

    Args:
        query: The user's input query string.
        k: The number of relevant documents to retrieve.

    Returns:
        A single string containing the content of the retrieved documents.
    """
    try:
        print(f"\n--- RAG Debug: Starting retrieval for query: '{query}' ---")

        # Load documents and create/get the in-memory vector store
        # This will now return chunked documents
        docs = load_documents()
        if not docs:
            print("--- RAG Debug: No documents loaded. Returning empty context. ---")
            return ""

        in_memory_store = create_in_memory_vector_store(docs)
        if not in_memory_store:
            print("--- RAG Debug: In-memory vector store is empty. Returning empty context. ---")
            return ""
        print("--- RAG Debug: In-memory vector store created/loaded. ---")

        # Get the embedding for the query
        embeddings_model = get_embeddings_model()
        query_embedding = embeddings_model.embed_query(query)

        # Perform a similarity search on the in-memory store
        retrieved_docs = similarity_search_in_memory(query_embedding, in_memory_store, k=k)
        print(f"--- RAG Debug: Retrieved {len(retrieved_docs)} documents. ---")

        if not retrieved_docs:
            print("--- RAG Debug: No relevant documents found for the query. ---")
            return ""

        # Format the retrieved documents into a single string
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        
        print("\n--- RAG Debug: Retrieved Context ---")
        print(context)
        print("--- End RAG Debug ---")

        return context

    except Exception as e:
        print(f"--- RAG Debug: Error retrieving RAG context: {e} ---")
        return ""

# Example usage (for testing)
if __name__ == "__main__":
    print("--- Testing get_rag_context directly ---")
    test_query = "What events are happening this month?"
    context = get_rag_context(test_query)
    print(f"\nFinal Context from direct test (Events):\n{context}")

    test_query_menu = "What desserts do you offer?"
    context_menu = get_rag_context(test_query_menu)
    print(f"\nFinal Context for menu test (Desserts):\n{context_menu}")
