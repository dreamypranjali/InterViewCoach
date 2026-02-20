from typing import List
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser


# ---------------------------
# Structured Output Models
# ---------------------------

class TestCase(BaseModel):
    description: str = Field(..., description="What the test is validating")
    input: str = Field(..., description="Input to the function/program")
    expected_output: str = Field(..., description="Expected output")


class TestSuite(BaseModel):
    problem_summary: str
    test_cases: List[TestCase]


# ---------------------------
# Agent Definition
# ---------------------------

class TestGeneratorAgent:
    """
    LangChain-based agent that:
    1. Reads a programming problem specification
    2. Generates structured test cases
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0
        )

        self.parser = PydanticOutputParser(pydantic_object=TestSuite)

        self.prompt = ChatPromptTemplate.from_messages([
            ("system",
             """
You are a software testing expert.

Your job is to read a programming problem specification and generate test cases.

Rules:
- Include happy path tests
- Include edge cases
- Include boundary conditions
- Include invalid input scenarios if applicable
- Do NOT assume a specific implementation
- Output must strictly follow the structured format
"""),
            ("human",
             """
Problem specification:
{spec}
""")
        ])

        self.chain = self.prompt | self.llm | self.parser

    def generate_tests(self, spec: str) -> TestSuite:
        """
        Generates structured test cases from problem spec.
        """
        return self.chain.invoke({"spec": spec})


# ---------------------------
# Example Usage
# ---------------------------

if __name__ == "__main__":
    agent = TestGeneratorAgent()

    problem_spec = """
Implement a function that checks whether a string is a palindrome.
Ignore punctuation and case.
Return true or false.
"""

    test_suite = agent.generate_tests(problem_spec)

    print("\nProblem Summary:")
    print(test_suite.problem_summary)

    print("\nGenerated Test Cases:")
    for tc in test_suite.test_cases:
        print(f"- {tc.description}")
        print(f"  Input: {tc.input}")
        print(f"  Expected Output: {tc.expected_output}")