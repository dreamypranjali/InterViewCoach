"""Run the summary flow through the Python env (no server)."""
import asyncio
from app.runners.summary_runner import summarize_content

# Short test doc so the run is quick and stays in single-run path
TEST_INPUT = (
    "Caching is a key pattern in system design. "
    "It stores frequently accessed data in fast storage (e.g. RAM) to reduce latency and load on the backend. "
    "Common strategies include write-through, write-back, and cache-aside. "
    "Trade-offs involve consistency vs availability and cache invalidation."
)


async def main():
    print("Running summary flow (single chunk)...")
    result = await summarize_content(TEST_INPUT)
    print("\n--- Summary ---\n")
    print(result["summary"])
    print("\n--- Done ---")


if __name__ == "__main__":
    asyncio.run(main())
