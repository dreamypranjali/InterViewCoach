from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.planners import PlanReActPlanner
from app.tools.rag_tools import rag_add_note_tool
from google.adk.models.lite_llm import LiteLlm

model = LiteLlm(model="openai/gpt-4o-mini")  # or openai/gpt-4o
rag_smoke_agent = LlmAgent(
    name="rag_smoke",
    model=model,
    instruction=(
        "Call rag_add_note_tool exactly once with text='ping' and agent_name='rag_smoke'. "
        "After the tool call, reply with 'done'."
    ),
    tools=[rag_add_note_tool],
)
