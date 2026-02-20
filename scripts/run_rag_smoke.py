import asyncio
from google.adk.runners import InMemoryRunner
from app.agents.rag_smoke_agent import rag_smoke_agent

async def main():
    runner = InMemoryRunner(agent=rag_smoke_agent, app_name="smoke_app")

    result = await runner.run_debug("run the smoke test", verbose=True)

    print("\n=== OUTPUT TEXT ===\n")
    print(result.output_text)

if __name__ == "__main__":
    asyncio.run(main())
