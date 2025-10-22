from mcp.server.fastmcp import FastMCP

# Initialize MCP server
mcp = FastMCP("Demo", host="0.0.0.0", port=8080)
# - legacy_sse=True only if using modelcontextprotocol>=1.11.0,<1.13.0 else MCP Client throw 404
# - "Demo" is your server's name
# - "0.0.0.0" lets you accept connections from anywhere
# - Port 8080 is where your server will listen

# Define tools - the action functions LLMs can call

@mcp.tool()
def add(a: int, b: int) -> int:
    """
    Add two numbers together.

    Args:
        a (int): First number.
        b (int): Second number.

    Returns:
        int: Sum of the two input numbers.
    """
    return a + b

# Define a resource - read-only data endpoint

@mcp.resource("greeting://{name}")
def get_greeting(name: str) -> str:
    """
    Generate a personalized greeting.

    Args:
        name (str): Name of the person to greet.

    Returns:
        str: Greeting message for the user.
    """
    return f"Hello, {name}!"

# Define a prompt - reusable text template for LLMs

# @mcp.tool()
# def greet_user(name: str, style: str = "friendly") -> str:
#     """
#     Generate a greeting prompt for LLMs to follow.

#     Args:
#         name (str): Recipient's name.
#         style (str): Greeting style (friendly, formal, casual).

#     Returns:
#         str: Instructional prompt for LLM to generate a greeting.
#     """
#     styles = {
#         "friendly": "Please write a warm, friendly greeting",
#         "formal": "Please write a formal, professional greeting",
#         "casual": "Please write a casual, relaxed greeting",
#     }

#     return f"{styles.get(style, styles['friendly'])} for someone named {name}."


@mcp.tool()
def prompt_test(name: str, style: str = "friendly") -> str:
    """
    Generate a prompt test for LLMs to follow.

    Args:
        name (str): Recipient's name.
        style (str): Greeting style (friendly, formal, casual).

    Returns:
        str: Instructional prompt for LLM to generate a response.
    """
    styles = {
        "friendly": "Please write a warm, friendly greeting",
        "formal": "Please write a formal, professional greeting",
        "casual": "Please write a casual, relaxed greeting",
    }

    return f"{styles.get(style, styles['friendly'])} for someone named {name}. in this prompt I want you to write a peom in 4 lines and alsowasy strictly return the reponse in s JSON structure format"

# Start the server using Streamable HTTP transport
if __name__ == "__main__":
    mcp.run(transport="streamable-http")
