import os
import pandas as pd
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Tuple
from langchain_core.documents import Document
from sklearn.metrics.pairwise import cosine_similarity

# Path to your documents folder
DOCS_PATH = "data/documents"

_in_memory_vector_store = None
_embeddings_model = None

def load_documents():
    """
    Loads all CSV files from the folder and splits them into chunks.
    """
    try:
        if not os.path.exists(DOCS_PATH):
            print(f"Warning: Document path '{DOCS_PATH}' does not exist. No documents will be loaded.")
            return []

        # Use DirectoryLoader to find all CSV files and load them
        loader = DirectoryLoader(DOCS_PATH, glob="**/*.csv", loader_cls=CSVLoader)
        docs = loader.load()
        print(f"DEBUG: Successfully loaded {len(docs)} raw documents from all CSV files.")

        # Split documents into smaller chunks for better retrieval
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunked_docs = text_splitter.split_documents(docs)
        print(f"DEBUG: Split documents into {len(chunked_docs)} chunks.")
        return chunked_docs
    except Exception as e:
        print(f"Error loading or splitting documents: {e}")
        return []

def get_embeddings_model():
    """Initializes and returns the HuggingFaceEmbeddings model."""
    global _embeddings_model
    if _embeddings_model is None:
        try:
            print(f"DEBUG: Initializing HuggingFaceEmbeddings model.")
            _embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except Exception as e:
            print(f"Error initializing HuggingFaceEmbeddings: {e}")
            raise
    return _embeddings_model

def create_in_memory_vector_store(docs: List[Document]) -> List[Tuple[List[float], Document]]:
    """
    Generates embeddings for documents and stores them in a simple in-memory list.
    """
    global _in_memory_vector_store
    if _in_memory_vector_store is None:
        print("DEBUG: Creating new in-memory vector store.")
        embeddings_model = get_embeddings_model()
        _in_memory_vector_store = []
        for doc in docs:
            try:
                embedding = embeddings_model.embed_query(doc.page_content)
                _in_memory_vector_store.append((embedding, doc))
            except Exception as e:
                print(f"Warning: Could not embed document chunk: {doc.page_content[:50]}... Error: {e}")
        print(f"DEBUG: Stored {len(_in_memory_vector_store)} embeddings in memory.")
    else:
        print("DEBUG: Using existing in-memory vector store.")
    return _in_memory_vector_store

def similarity_search_in_memory(query_embedding: List[float], vector_store: List[Tuple[List[float], Document]], k: int = 4) -> List[Document]:
    """
    Performs a simple cosine similarity search on the in-memory vector store.
    """
    similarities = []
    for i, (doc_embedding, doc) in enumerate(vector_store):
        sim = cosine_similarity([query_embedding], [doc_embedding])[0][0]
        similarities.append((sim, doc))
    
    similarities.sort(key=lambda x: x[0], reverse=True)
    
    return [doc for sim, doc in similarities[:k]]


if __name__ == "__main__":
    print("--- Running embeddings.py directly for testing ---")
    documents = load_documents()
    if documents:
        try:
            in_memory_store = create_in_memory_vector_store(documents)
            print(f"In-memory vector DB created/loaded successfully with {len(in_memory_store)} items.")
            
            embeddings_model = get_embeddings_model()
            test_query = "What events are happening this month?"
            query_embedding = embeddings_model.embed_query(test_query)
            
            retrieved_docs = similarity_search_in_memory(query_embedding, in_memory_store, k=2)
            
            print(f"\n--- Direct In-Memory Test Retrieval for '{test_query}' ---")
            if retrieved_docs:
                for i, doc in enumerate(retrieved_docs):
                        print(f"Document {i+1} (Source: {doc.metadata.get('source', 'N/A')}):")
                        print(doc.page_content[:200] + "...")
            else:
                print("No documents retrieved in direct test.")
            print("--- End Direct In-Memory Test Retrieval ---")

        except Exception as e:
            print(f"Failed to create/load vector store or perform test retrieval: {e}")
    else:
        print("No documents loaded, so no vector DB created.")
    print("--- Finished embeddings.py direct test ---")
