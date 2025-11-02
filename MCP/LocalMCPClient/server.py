import sqlite3, re
import argparse
from mcp.server.fastmcp import FastMCP

mcp = FastMCP('sqlite-demo')

def init_db():
    conn = sqlite3.connect('demo.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            profession TEXT NOT NULL
        )
    ''')
    conn.commit()
    return conn, cursor


@mcp.tool()
def read_data(query: str = "SELECT * FROM people") -> list:
    """Read data from the people table using a SQL SELECT query.
    """
    conn, cursor = init_db()

    try:
        cursor.execute(query)
        rows = cursor.fetchall()
        return rows
    except sqlite3.Error as e:
        print(f"Error reading data: {e}")
        return []
    finally:
        conn.close()

@mcp.tool()
def add_person(name: str, age: int, profession: str) -> dict:
    """Safe insert ; returns {'ok': bool, 'id': int} or {'ok': False, 'error': str}.
    """
    conn, cursor = init_db()
    try:
        cursor.execute(
            "INSERT INTO people (name, age, profession) VALUES (?, ?, ?)",
            (name, age, profession)
        )
        conn.commit()
        return {"ok": True, "id": cursor.lastrowid}
    except sqlite3.Error as e:
        print(f"Error add_person: {e}")
        return {"ok": False, "error": str(e)}
    finally:
        conn.close()


if __name__ == "__main__":
    # Start the server
    print("🚀Starting server... ")

    # Production Mode
    # python server.py --server_type=sse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--server_type", type=str, default="sse", choices=["sse", "stdio"]
    )

    args = parser.parse_args()
    mcp.run(args.server_type)



