# runners/smoke_runner.py

from google.adk.runners import InMemoryRunner
from app.agents.rag_smoke_agent import rag_smoke_agent
from google.adk.agents.run_config import RunConfig


smoke_runner = InMemoryRunner(
    agent=rag_smoke_agent,
    app_name="smoke_app",
    
)


async def run_smoke_test(input_text: str = "run the smoke test"):
    """
    Runs the rag_smoke_agent via InMemoryRunner.
    This is ONLY to verify whether rag_add_note_tool is callable.
    """
    cfg = RunConfig(
        max_llm_calls=10,
        # support_cfc=True,   # include only if your RunConfig in this version has it
    )
    result = await smoke_runner.run_debug(input_text, verbose=True, run_config=cfg)

    # run_debug returns a DebugResult object, not a string
    print("\n=== SMOKE TEST RESULT ===\n")
    print(result.output_text)

    return {
        "output_text": result.output_text,
        "raw_model_response": result.model_response,
        "state": dict(smoke_runner.state),
    }
