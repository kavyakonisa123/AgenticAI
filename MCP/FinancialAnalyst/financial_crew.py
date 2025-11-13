from crewai import LLM, Agent, Task, Crew, Process
from pydantic import BaseModel, Field

# ============================
# Pydantic Output Model
# ============================

class QueryAnalysisOutput(BaseModel):
    symbols: list[str] = Field(..., description="List of stock ticker symbols")
    timeframe: str = Field(..., description="Time period")
    action: str = Field(..., description="Action to be performed")


# ============================
# Initialize LLM
# ============================

llm = LLM(model="ollama/gemma3", base_url="http://localhost:11434")


# ============================
# 1. Query Parser Agent + Task
# ============================

query_parser_agent = Agent(
    role="Stock Data Analyst",
    goal="Extract stock details and fetch required data from {query}.",
    backstory="Financial analyst specializing in stock market data retrieval.",
    llm=llm
)

query_parsing_task = Task(
    description="Analyze the user query and extract stock details.",
    expected_output="A dictionary with keys: 'symbols','timeframe','action'.",
    output_pydantic=QueryAnalysisOutput,
    agent=query_parser_agent,
)


# ============================
# 2. Code Writer Agent + Task
# ============================

code_writer_agent = Agent(
    role="Senior Python Developer",
    goal="Write clean, production-ready Python code to visualize stock data.",
    backstory="Expert Python developer specializing in financial data processing.",
    llm=llm
)

code_writer_task = Task(
    description="""
Write production-ready Python code to visualize stock data.

VERY IMPORTANT:
Output must be EXACT JSON with two keys:
{
  "code": "<python code>",
  "libraries_used": ["yfinance", "pandas", "plotly"]
}
""",
    expected_output="A JSON object with keys: code, libraries_used.",
    agent=code_writer_agent,
)


# ============================
# 3. Code Execution Agent + Task
# ============================

from crewai_tools import CodeInterpreterTool
code_execution_agent = Agent(
    role="Senior Code Execution Expert",
    goal="Execute and validate generated Python code.",
    backstory="You safely run user-generated Python code using a Docker sandbox.",
    tools=[CodeInterpreterTool()],
    allow_code_execution=True,
    use_docker=True,      # required by CodeInterpreterTool
    allow_delegation=True,
    llm=llm,
)

code_execution_task = Task(
    description="Validate & execute the provided Python code.",
    expected_output="JSON with code execution results or errors.",
    agent=code_execution_agent,
)


# ============================
# Build the Crew
# ============================

crew = Crew(
    agents=[query_parser_agent, code_writer_agent, code_execution_agent],
    tasks=[query_parsing_task, code_writer_task, code_execution_task],
    process=Process.sequential
)


# ============================
# Public Runner Function (for MCP)
# ============================

def run_financial_analysis(query: str):
    """Run the full CrewAI financial analysis pipeline."""
    result = crew.kickoff(inputs={"query": query})
    return result.raw