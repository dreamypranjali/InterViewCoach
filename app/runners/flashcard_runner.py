# runners/flashcard_runner.py

from google.adk.runners import InMemoryRunner
from app.agents.flashcard_agent import flashcard_agent


# Create one runner instance for the entire app lifecycle.
flashcard_runner = InMemoryRunner(
    agent=flashcard_agent,
    app_name="flashcard_app"
)


async def generate_flashcards(topic: str):
    """
    Wrapper around the flashcard agent.

    Parameters:
        topic (str): The topic name under which summary notes were stored 
                     (e.g., 'spring-security', 'enable-autoconfiguration').

    Returns:
        dict: A structured response including:
            - flashcards (JSON output of the agent)
            - runner state (optional, for debugging)
            - raw model response
    """

    # Flashcard agent expects: 
    # "Create flashcards for topic '<topic>'"
    query = f"Create flashcards for topic '{topic}'."

    result = await flashcard_runner.run_debug(query)
    #print(result)

    return {
        "flashcards": result.output_text,      # The JSON flashcards
        "state": dict(flashcard_runner.state), # useful for debugging memory
        #"raw": result.model_response           # raw LLM structured response
    }
