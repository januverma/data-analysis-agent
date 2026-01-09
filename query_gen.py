"""
Query Generation Pipeline
Generates training queries with ground truth answers from CSV datasets.
"""

import pandas as pd
import json
import re
import io
from contextlib import redirect_stdout
from typing import Dict, List, Any, Callable, Tuple


# ============================================================
# SCHEMA EXTRACTOR
# ============================================================

def extract_schema(csv_paths: Dict[str, str], sample_rows: int = 3) -> str:
    """Extract schema info from CSVs for LLM prompt."""
    parts = []
    all_cols = {}
    
    for name, path in csv_paths.items():
        df = pd.read_csv(path, nrows=100)
        parts.append(f"Table: {name}\nPath: {path}\nColumns: {list(df.columns)}\nSample:\n{df.head(sample_rows).to_string()}")
        for col in df.columns:
            all_cols.setdefault(col, []).append(name)
    
    # Detect join columns
    joins = [col for col, tables in all_cols.items() if len(tables) > 1]
    if joins:
        parts.append(f"Potential join columns (appear in multiple tables): {joins}")
    
    return "\n\n".join(parts)


# ============================================================
# QUERY GENERATOR
# ============================================================

PROMPT_TEMPLATE = """You are generating analytical questions for a pandas data analysis task.

DATASET SCHEMA:
{schema}

Generate {n_queries} diverse questions. Mix these categories and difficulties:

Categories:
- single_table: Basic aggregation on one table
- multi_table: Requires joining tables  
- conditional: Has filtering conditions
- comparative: Compares groups
- multi_step: Requires 2+ sequential operations

Difficulties: easy, medium, hard

Output format (strict - follow exactly):

---
QUESTION: <natural language question that includes file paths>
CATEGORY: <category>
DIFFICULTY: <difficulty>
CODE:
```python
<complete pandas code that prints the answer>
```
---

Repeat this block {n_queries} times with diverse questions.

Rules:
1. Use pd.read_csv() with exact paths from schema
2. IMPORTANT: The QUESTION must include the file paths so someone reading only the question knows where the data is. Examples:
   - "Using the employee data in /path/to/employees.csv, what is the average salary by department?"
   - "Using /path/to/orders.csv and /path/to/products.csv, find the top 5 products by revenue."
3. Make questions sound natural, like a real analyst would ask
4. Vary the categories and difficulties across the batch
5. CRITICAL - ANSWER FORMAT: The code must print a SIMPLE answer that can be easily compared:
   - For single values: print just the value (e.g., print(85000.50) or print("Engineering"))
   - For "which X has highest Y": print just the name (e.g., print("California"))
   - For "top N" questions: print a simple list (e.g., print(["Product_A", "Product_B", "Product_C"]))
   - For "value by category": print a dict (e.g., print({{"Engineering": 85000, "Sales": 72000}}))
   - NEVER print raw DataFrames or Series with index - convert to simple Python types first
   - Use .to_dict(), .tolist(), .item(), or .values[0] as needed
"""

def generate_query_batch(
    schema: str,
    llm_fn: Callable[[str], str],
    n_queries: int = 10
) -> List[Tuple[str, str, str, str]]:
    """Generate a batch of queries. Returns list of (question, code, category, difficulty)."""
    prompt = PROMPT_TEMPLATE.format(schema=schema, n_queries=n_queries)
    response = llm_fn(prompt)
    
    # Parse multiple queries from response
    queries = []
    
    # Split by --- delimiter or find all QUESTION blocks
    blocks = re.split(r'\n---+\n', response)
    
    for block in blocks:
        q_match = re.search(r'QUESTION:\s*(.+?)(?=\nCATEGORY:|\nCODE:)', block, re.DOTALL)
        cat_match = re.search(r'CATEGORY:\s*(\w+)', block)
        diff_match = re.search(r'DIFFICULTY:\s*(\w+)', block)
        code_match = re.search(r'```python\s*(.+?)\s*```', block, re.DOTALL)
        
        if q_match and code_match:
            question = q_match.group(1).strip()
            code = code_match.group(1).strip()
            category = cat_match.group(1).strip().lower() if cat_match else "single_table"
            difficulty = diff_match.group(1).strip().lower() if diff_match else "medium"
            queries.append((question, code, category, difficulty))
    
    return queries


# ============================================================
# ANSWER GENERATOR
# ============================================================

def execute_code(code: str) -> Tuple[bool, Any, str]:
    """Execute pandas code and capture result. Returns (success, answer, error)."""
    stdout = io.StringIO()
    namespace = {'pd': pd, 'np': __import__('numpy')}
    
    try:
        with redirect_stdout(stdout):
            exec(code, namespace)
        output = stdout.getvalue().strip()
        # Try to parse as Python literal, else return string
        try:
            answer = eval(output) if output else None
        except:
            answer = output
        return True, answer, ""
    except Exception as e:
        return False, None, str(e)


def normalize_answer(answer: Any) -> Any:
    """
    Normalize answer to simple Python types for easier comparison.
    Call this on ground_truth before saving.
    """
    if answer is None:
        return None
    
    # Already simple type
    if isinstance(answer, (int, float, bool)):
        # Round floats for cleaner comparison
        if isinstance(answer, float):
            return round(answer, 2)
        return answer
    
    if isinstance(answer, str):
        return answer.strip()
    
    # Convert numpy types
    if hasattr(answer, 'item'):  # numpy scalar
        val = answer.item()
        if isinstance(val, float):
            return round(val, 2)
        return val
    
    # Dict - normalize values recursively
    if isinstance(answer, dict):
        return {str(k): normalize_answer(v) for k, v in answer.items()}
    
    # List/tuple - normalize elements
    if isinstance(answer, (list, tuple)):
        return [normalize_answer(x) for x in answer]
    
    # Pandas Series - convert to dict
    if hasattr(answer, 'to_dict') and hasattr(answer, 'index'):
        return normalize_answer(answer.to_dict())
    
    # Pandas DataFrame - convert to records or dict
    if hasattr(answer, 'to_dict') and hasattr(answer, 'columns'):
        # For single-column results, just return values
        if len(answer.columns) == 1:
            return normalize_answer(answer.iloc[:, 0].tolist())
        return answer.to_dict('records')
    
    # Fallback: convert to string
    return str(answer).strip()


# ============================================================
# VALIDATOR
# ============================================================

UNSAFE_PATTERNS = ['import os', 'import sys', 'subprocess', 'open(', '__', '.to_csv', 'exec(', 'eval(']

def validate_query(question: str, code: str, n_runs: int = 2) -> Tuple[bool, Any, str]:
    """Validate query: safe code, deterministic answer. Returns (valid, answer, reason)."""
    
    # Check safety
    for pattern in UNSAFE_PATTERNS:
        if pattern in code:
            return False, None, f"Unsafe: {pattern}"
    
    # Check question not trivial
    if len(question) < 20:
        return False, None, "Question too short"
    
    # Execute and check determinism
    success, answer, error = execute_code(code)
    if not success:
        return False, None, f"Execution failed: {error}"
    
    if answer is None or answer == "" or answer == {}:
        return False, None, "Empty answer"
    
    # Re-run to check determinism
    for _ in range(n_runs - 1):
        _, answer2, _ = execute_code(code)
        if str(answer) != str(answer2):
            return False, None, "Non-deterministic"
    
    return True, answer, ""


# ============================================================
# PIPELINE
# ============================================================

def generate_dataset(
    csv_paths: Dict[str, str],
    llm_fn: Callable[[str], str],
    n_queries: int = 100,
    batch_size: int = 10
) -> List[Dict]:
    """Generate validated query dataset using batched LLM calls."""
    
    schema = extract_schema(csv_paths)
    validated = []
    rejected = 0
    
    n_batches = 0
    max_batches = (n_queries * 3) // batch_size  # Allow 3x attempts
    
    while len(validated) < n_queries and n_batches < max_batches:
        n_batches += 1
        print(f"Batch {n_batches}: requesting {batch_size} queries...")
        
        try:
            batch = generate_query_batch(schema, llm_fn, batch_size)
            print(f"  Received {len(batch)} queries, validating...")
        except Exception as e:
            print(f"  Batch failed: {e}")
            continue
        
        for question, code, category, difficulty in batch:
            if len(validated) >= n_queries:
                break
                
            valid, answer, reason = validate_query(question, code)
            
            if valid:
                validated.append({
                    "id": f"q_{len(validated):04d}",
                    "query": question,
                    "code": code,
                    "ground_truth": normalize_answer(answer),
                    "category": category,
                    "difficulty": difficulty
                })
                print(f"  ✓ {len(validated)}/{n_queries}: {question[:50]}...")
            else:
                rejected += 1
                print(f"  ✗ Rejected ({reason}): {question[:30]}...")
    
    print(f"\nDone: {len(validated)} validated, {rejected} rejected, {n_batches} API calls")
    return validated


def save_queries(queries: List[Dict], path: str):
    """Save to JSON array."""
    with open(path, 'w') as f:
        json.dump(queries, f, indent=2, default=str)
    print(f"Saved {len(queries)} queries to {path}")


# ============================================================
# USAGE EXAMPLE
# ============================================================

"""
# In Colab:

from google.colab import userdata
from openai import OpenAI
from query_gen import generate_dataset, save_queries

# Setup LLM
client = OpenAI(api_key=userdata.get('OPENAI_API_KEY'))

def llm(prompt):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=4000  # Larger for batch output
    )
    return response.choices[0].message.content

# Define CSVs
csv_paths = {
    "employees": "/content/data/employees.csv",
    "sales": "/content/data/sales.csv",
}

# Generate (10 batches of 10 = ~100 queries, ~10 API calls instead of ~100)
queries = generate_dataset(csv_paths, llm, n_queries=100, batch_size=10)
save_queries(queries, "training_queries.json")
"""
