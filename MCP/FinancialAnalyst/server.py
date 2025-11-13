from mcp.server.fastmcp import FastMCP
from financial_crew import run_financial_analysis


mcp = FastMCP("mcp-financial-analyst")


@mcp.tool()
def analyse_stock(query: str) -> str:
    """
    Analyze stock market data based on a natural language query.

    This function interprets the query to identify the stock symbol(s), timeframe, and type of analysis 
    (such as price trend visualization, comparison, or volume analysis). It then generates a 
    Python script that performs the requested analysis and visualization.

    Args:
        query (str): A natural language query specifying the stock(s), timeframe, 
                     and type of action to perform.
                     Example: "Compare Apple and Microsoft stocks for the past year"

    Returns:
        str: A formatted Python script as a string that can be executed to perform the analysis.

    Raises:
        Exception: If the financial analysis generation fails.

    Example:
        >>> analyse_stock("Show me Tesla's stock performance over the last 3 months")
        'import yfinance as yf ... # Generated Python code for Tesla analysis'
    """
    try:
        result = run_financial_analysis(query)
        return result
    except Exception as e:
        return f"Error generating stock analysis code: {str(e)}"


@mcp.tool()
def save_code(code: str) -> str:
    """
    Save the generated Python code to a local file named 'stock_analysis.py'.

    This function writes the given Python code (as a string) into a file, 
    allowing it to be executed later for stock analysis or visualization.

    Args:
        code (str): The Python code to be saved.

    Returns:
        str: A confirmation message indicating that the code was successfully saved.

    Raises:
        Exception: If there is an error while writing to the file.

    Example:
        >>> code_str = "import yfinance as yf\\nprint('Stock Analysis Ready')"
        >>> save_code(code_str)
        'Code successfully saved to stock_analysis.py'
    """
    try:
        with open('stock_analysis.py', 'w') as f:
            f.write(code)
        return "Code successfully saved to stock_analysis.py"
    except Exception as e:
        return f"Error saving code to file: {str(e)}"

@mcp.tool()
def run_code_and_show_plot() -> str:
    """
    Execute the saved Python stock analysis script and display any generated plots.

    This function reads the code from 'stock_analysis.py' and executes it in the 
    current environment. If the script includes plotting commands (e.g., matplotlib), 
    the resulting plots will be displayed automatically.

    Returns:
        str: A success message if execution is completed without errors.

    Raises:
        Exception: If reading or executing the file fails.

    Example:
        >>> run_code_and_show_plot()
        'Execution completed successfully. Plot(s) generated.'
    """
    try:
        with open("stock_analysis.py", 'r') as f:
            exec(f.read())
        return "Execution completed successfully. Plot(s) generated."
    except FileNotFoundError:
        return "Error: stock_analysis.py not found. Please save the code first."
    except Exception as e:
        return f"Error executing code: {str(e)}"


# ====================================
# Start MCP Server
# ====================================

if __name__ == "__main__":
    print("🚀 FastMCP server starting...")
    mcp.run(transport="stdio")