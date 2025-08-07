import streamlit as st
import os
import sys
from config.config import GROQ_API_KEY, GOOGLE_API_KEY, GOOGLE_PROJECT_ID
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Ensure the project root is in the sys path for proper module imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import the LLM model getter, RAG context retriever, and Web Search utility
from models.llm import get_chat_model # Using get_chat_model for flexibility
from utils.rag_helper import get_rag_context
from utils.websearch import perform_web_search # Import the DuckDuckGo web search utility


def get_chat_response(chat_model, messages, system_prompt):
    """
    Get response from the chat model.
    Prepares messages including a system prompt and conversation history.
    """
    try:
        # Prepare messages for the model, starting with the system prompt
        formatted_messages = [SystemMessage(content=system_prompt)]
        
        # Add conversation history to the formatted messages
        for msg in messages:
            if msg["role"] == "user":
                formatted_messages.append(HumanMessage(content=msg["content"]))
            else:
                formatted_messages.append(AIMessage(content=msg["content"]))
        
        # Get response from the chat model
        response = chat_model.invoke(formatted_messages)
        return response.content
    
    except Exception as e:
        # Catch and return any errors encountered during model invocation
        return f"Error getting response: {str(e)}"

def instructions_page():
    """Instructions and setup page for the chatbot."""
    st.title("The Chatbot Blueprint")
    st.markdown("Welcome! Follow these instructions to set up and use the chatbot.")
    
    st.markdown("""
    ## 🔧 Installation
                
    First, install the required dependencies: (Add Additional Libraries based on your needs)
    
    ```bash
    pip install -r requirements.txt
    ```
    
    ## API Key Setup
    
    You'll need API keys from your chosen provider. Get them from:
    
    ### OpenAI
    - Visit [OpenAI Platform](https://platform.openai.com/api-keys)
    - Create a new API key
    - Set the variables in config
    
    ### Groq
    - Visit [Groq Console](https://console.groq.com/keys)
    - Create a new API key
    - Set the variables in config
    
    ### Google Gemini
    - Visit [Google AI Studio](https://aistudio.google.com/app/apikey)
    - Create a new API key
    - Set the variables in config
    
    ## 📝 Available Models
    
    ### OpenAI Models
    Check [OpenAI Models Documentation](https://platform.openai.com/docs/models) for the latest available models.
    Popular models include:
    - `gpt-4o` - Latest GPT-4 Omni model
    - `gpt-4o-mini` - Faster, cost-effective version
    - `gpt-3.5-turbo` - Fast and affordable
    
    ### Groq Models
    Check [Groq Models Documentation](https://console.groq.com/docs/models) for available models.
    Popular models include:
    - `llama-3.1-70b-versatile` - Large, powerful model
    - `llama-3.1-8b-instant` - Fast, smaller model
    - `mixtral-8x7b-32768` - Good balance of speed and capability
    
    ### Google Gemini Models
    Check [Gemini Models Documentation](https://ai.google.dev/gemini-api/docs/models/gemini) for available models.
    Popular models include:
    - `gemini-1.5-pro` - Most capable model
    - `gemini-1.5-flash` - Fast and efficient
    - `gemini-pro` - Standard model
    
    ## How to Use
    
    1. **Go to the Chat page** (use the navigation in the sidebar)
    2. **Start chatting** once everything is configured!
    
    ## Tips
    
    - **System Prompts**: Customize the AI's personality and behavior
    - **Model Selection**: Different models have different capabilities and costs
    - **API Keys**: Can be entered in the app or set as environment variables
    - **Chat History**: Persists during your session but resets when you refresh
    
    ## Troubleshooting
    
    - **API Key Issues**: Make sure your API key is valid and has sufficient credits
    - **Model Not Found**: Check the provider's documentation for correct model names
    - **Connection Errors**: Verify your internet connection and API service status
    
    ---
    
    Ready to start chatting? Navigate to the **Chat** page using the sidebar! 
    """)

def chat_page():
    """Main chat interface page for the Art & Dining Assistant Chatbot."""
    st.title("🎨 Art & Dining Assistant Chatbot")
    
    # Initialize the chat model.
    try:
        chat_model = get_chat_model(provider="groq", model_name="llama3-8b-8192") # Default to Groq
    except RuntimeError as e:
        st.error(f"Failed to initialize chat model. Please check your API keys and configuration. Error: {e}")
        chat_model = None 

    # Add the response mode selector
    response_mode = st.radio(
        "Choose Response Mode:",
        ["Concise", "Detailed"],
        index=0, # Default to Concise
        horizontal=True # Display radio buttons horizontally
    )

    # Initialize chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display existing chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input section
    if chat_model: 
        if prompt := st.chat_input("Ask about our menu, events, and more..."):
            # Add user message to chat history and display it
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate and display bot response
            with st.chat_message("assistant"):
                with st.spinner("Getting response..."):
                    # Step 1: Retrieve relevant context from the RAG system
                    retrieved_context = get_rag_context(prompt)
                    web_search_results = "" # Initialize web search results

                    # Step 2: Decide whether to perform a web search
                    # Simple heuristic: If RAG provides no context OR keywords suggest live info
                    if not retrieved_context or \
                       any(keyword in prompt.lower() for keyword in ["popular", "busy", "reviews", "latest", "current", "what's new"]):
                        st.info("Searching the web for more information...")
                        web_search_results = perform_web_search(prompt)
                        # If perform_web_search returns an error string, it will be included in the context.

                    # Determine the mode prefix based on user selection
                    mode_prefix = ""
                    if response_mode == "Concise":
                        mode_prefix = "Provide a concise and short answer, summarizing key points. "
                    elif response_mode == "Detailed":
                        mode_prefix = "Provide a detailed and in-depth explanation, including all relevant information. "

                    # Step 3: Construct a dynamic system prompt with RAG, Web Search, and Mode context
                    rag_web_system_prompt = f"""
                    {mode_prefix}
                    You are the "Art & Dining Assistant Chatbot" for Paint The Town.
                    Your role is to help guests with questions about the venue, upcoming events,
                    the art menu, food menu, and wine list. You can also provide real-time information
                    by searching the web when necessary.
                    
                    Answer the user's question based on the provided CONTEXTS.
                    Prioritize information from the LOCAL KNOWLEDGE BASE if available and relevant.
                    Use WEB SEARCH RESULTS for current or dynamic information.
                    If the answer is not found in either context, politely state that
                    you don't have that specific information. Do not make up information.

                    LOCAL KNOWLEDGE BASE (from Paint The Town's documents):
                    {retrieved_context if retrieved_context else "No specific local context found for this query."}

                    WEB SEARCH RESULTS (from real-time web search):
                    {web_search_results if web_search_results else "No relevant web search results found."}

                    USER QUESTION:
                    {prompt}
                    """

                    # Step 4: Get the final response from the chat model using the enhanced system prompt
                    response = get_chat_response(chat_model, st.session_state.messages, rag_web_system_prompt)
                    st.markdown(response)
            
            # Add bot response to chat history
            st.session_state.messages.append({"role": "assistant", "content": response})
    else:
        # Display a message if no API keys are found or model initialization failed
        st.info("🔧 No API keys found or chat model failed to initialize. Please check the Instructions page to set up your API keys.")

def main():
    """Main function to run the Streamlit application."""
    st.set_page_config(
        page_title="Paint The Town Assistant", 
        page_icon="🎨", 
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Navigation sidebar
    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Go to:",
            ["Chat", "Instructions"],
            index=0
        )
        
        # Add clear chat history button for the Chat page
        if page == "Chat":
            st.divider()
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
    
    # Route to the appropriate page based on user selection
    if page == "Instructions":
        instructions_page()
    elif page == "Chat": 
        chat_page()

if __name__ == "__main__":
    main()

