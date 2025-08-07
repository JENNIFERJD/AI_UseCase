import os
import sys
from config.config import GROQ_API_KEY # Only import Groq key

from langchain_groq import ChatGroq
# We've removed imports for other providers to keep the code clean
# from langchain_openai import ChatOpenAI
# from langchain_google_genai import ChatGoogleGenerativeAI


def get_chat_model(provider="groq", model_name="llama3-8b-8192"):
    """
    Initialize and return the Groq chat model.
    This function is simplified to only support Groq.
    """
    try:
        if provider == "groq":
            return ChatGroq(api_key=GROQ_API_KEY, model=model_name)
        else:
            # Raise an error for any other provider, since only Groq is supported.
            raise ValueError("Unsupported provider. This function is configured for 'groq' only.")
    except Exception as e:
        raise RuntimeError(f"Failed to initialize {provider} model: {str(e)}")

