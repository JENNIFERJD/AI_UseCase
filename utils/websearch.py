from langchain_community.tools import DuckDuckGoSearchRun

def perform_web_search(query: str) -> str:
    """
    Performs a real-time web search using DuckDuckGo.

    Args:
        query: The search query string.

    Returns:
        A string containing the summarized search results.
        Returns an error message if the search fails.
    """
    try:
        # Initialize DuckDuckGoSearchRun tool
        search = DuckDuckGoSearchRun()
        
        # Perform the search
        result = search.run(query)
        
        return result

    except Exception as e:
        print(f"Error performing web search: {e}")
        return f"An error occurred during web search: {str(e)}"

# Example usage (for testing)
if __name__ == "__main__":
    print("Searching for 'Paint The Town current popularity':")
    search_result = perform_web_search("Paint The Town current popularity")
    print(search_result)

    print("\nSearching for 'Paint The Town latest reviews':")
    search_result = perform_web_search("Paint The Town latest reviews")
    print(search_result)
