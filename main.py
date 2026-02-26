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

    prompt = f"""
Analyze this Python code and its error traceback.
Identify the line number(s) where the error occurred.

CODE:
{code}

TRACEBACK:
{traceback_str}

Return ONLY a JSON object in this exact format:
{{"error_lines": [3]}}

No explanation, no markdown, just the JSON object.
"""

    response = client.chat.completions.create(
        model="gemini-2.0-flash",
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