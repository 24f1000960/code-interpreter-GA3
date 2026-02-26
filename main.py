import os
import sys
import json
import traceback
from io import StringIO
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

# --- App Setup ---
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Request & Response Models ---
class CodeRequest(BaseModel):
    code: str

class CodeResponse(BaseModel):
    error: List[int]
    result: str

# --- Tool Function: Run the Python Code ---
def execute_python_code(code: str) -> dict:
    old_stdout = sys.stdout
    sys.stdout = StringIO()

    try:
        exec(code, {})
        output = sys.stdout.getvalue()
        return {"success": True, "output": output}

    except Exception:
        output = traceback.format_exc()
        return {"success": False, "output": output}

    finally:
        sys.stdout = old_stdout

# --- AI Function: Analyze the Error via AI Pipe ---
def analyze_error_with_ai(code: str, traceback_str: str) -> List[int]:
    client = OpenAI(
        api_key=os.environ.get("AIPIPE_API_KEY"),
        base_url="https://aipipe.org/openai/v1"
    )

    # Number each line so AI can reference them accurately
    numbered_code = "\n".join(f"{i+1}: {line}" for i, line in enumerate(code.splitlines()))

    prompt = f"""
You are a Python error analyzer. Given the code and traceback below, identify which line number(s) in the ORIGINAL CODE contain the error.

IMPORTANT RULES:
- Lines are numbered starting from 1
- Return the line number where the bug actually EXISTS in the code
- For NameError: return the line where the undefined variable is used
- For SyntaxError: return the line with the syntax mistake
- For TypeError/ValueError/ZeroDivisionError: return the line that caused the issue
- For IndexError/KeyError: return the line that accessed the invalid index/key
- Do NOT just copy the line number from the traceback blindly — verify it matches the actual code

CODE (with line numbers):
{numbered_code}

TRACEBACK:
{traceback_str}

Return ONLY a JSON object like this (no explanation, no markdown):
{{"error_lines": [1]}}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )

    result = json.loads(response.choices[0].message.content)
    return result.get("error_lines", [])

# --- The Endpoint ---
@app.post("/code-interpreter")
def code_interpreter(request: CodeRequest):
    # Step 1: Run the code
    execution = execute_python_code(request.code)

    # Step 2: If it worked, return immediately
    if execution["success"]:
        return CodeResponse(error=[], result=execution["output"])

    # Step 3: If it failed, ask AI to find the error lines
    error_lines = analyze_error_with_ai(request.code, execution["output"])

    return CodeResponse(error=error_lines, result=execution["output"])