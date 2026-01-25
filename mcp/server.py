import pandas as pd
import numpy as np
from mcp.server.fastmcp import FastMCP

# --- Initialize MCP Server ---
mcp = FastMCP("data-analysis")

# --- Shared State ---
state = {
    "dataframes": {},
    "variables": {},
}

# --- Safe Execution ---
SAFE_BUILTINS = {
    'len': len, 'sum': sum, 'min': min, 'max': max, 'abs': abs,
    'round': round, 'sorted': sorted, 'list': list, 'dict': dict,
    'str': str, 'int': int, 'float': float, 'bool': bool,
    'range': range, 'enumerate': enumerate, 'zip': zip,
    'print': print, 'True': True, 'False': False, 'None': None,
    'set': set, 'tuple': tuple, 'type': type, 'isinstance': isinstance,
}

DANGEROUS_PATTERNS = ['import os', 'import subprocess', 'open(', 'exec(', 'eval(', '__', 'import sys']

# --- Helper ---
def _get_schema_info(df: pd.DataFrame) -> str:
    lines = []
    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_numeric_dtype(dtype):
            stats = df[col].describe()
            lines.append(f"  {col} ({dtype}): min={stats['min']:.2f}, max={stats['max']:.2f}, mean={stats['mean']:.2f}")
        elif df[col].nunique() <= 10:
            values = df[col].value_counts().head(5)
            value_str = ", ".join(f"{v}({c})" for v, c in values.items())
            lines.append(f"  {col} ({dtype}): {value_str}")
        else:
            lines.append(f"  {col} ({dtype}): {df[col].nunique()} unique values")
    return "\n".join(lines)

# --- Tools (decorated functions become MCP tools) ---

@mcp.tool()
def load_csv(file_path: str, name: str) -> str:
    """Load a CSV file into a named DataFrame for analysis.
    
    Args:
        file_path: Path to the CSV file
        name: Name to reference this DataFrame (e.g., 'sales', 'employees')
    """
    try:
        df = pd.read_csv(file_path)
        state["dataframes"][name] = df
        return f"Loaded '{name}': {len(df)} rows, columns: {list(df.columns)}"
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def schema(name: str) -> str:
    """Get the schema of a loaded DataFrame: column names, types, and sample values.
    
    Args:
        name: Name of the DataFrame to inspect
    """
    if name not in state["dataframes"]:
        available = list(state["dataframes"].keys())
        return f"Error: DataFrame '{name}' not found. Available: {available}"
    
    df = state["dataframes"][name]
    schema_info = _get_schema_info(df)
    return f"Schema for '{name}' ({len(df)} rows):\n{schema_info}"


@mcp.tool()
def run_code(code: str) -> str:
    """Execute Python code for data analysis. 
    
    All loaded DataFrames are available by name. Variables persist between calls.
    Set 'result = ...' to output results.
    
    Args:
        code: Python code to execute. Set 'result = ...' to return output.
    """
    code = code.strip()
    if not code:
        return "Error: 'code' required"
    
    if not state["dataframes"]:
        return "Error: No data loaded. Use load_csv first."
    
    if any(p in code for p in DANGEROUS_PATTERNS):
        return "Error: Unsafe code pattern detected"
    
    local_env = {
        'pd': pd,
        'np': np,
        'result': None,
    }
    
    for df_name, df in state["dataframes"].items():
        local_env[df_name] = df.copy()
    
    local_env.update(state["variables"])
    
    try:
        exec(code, {"__builtins__": SAFE_BUILTINS}, local_env)
        
        exclude_keys = {'pd', 'np', 'result'} | set(state["dataframes"].keys())
        for key, value in local_env.items():
            if key not in exclude_keys and not key.startswith('_'):
                if isinstance(value, (int, float, str, bool, list, dict, pd.DataFrame, pd.Series, np.ndarray)):
                    state["variables"][key] = value
        
        result = local_env.get('result')
        if result is None:
            new_vars = [k for k in local_env.keys() if k not in exclude_keys and not k.startswith('_')]
            if new_vars:
                return f"Code executed. Variables created: {new_vars}. Set 'result = ...' to return a value."
            return "Code executed (set 'result = ...' to return a value)"
        
        result_str = str(result)
        if len(result_str) > 2000:
            result_str = result_str[:1000] + "\n...[truncated]...\n" + result_str[-500:]
        return f"Result:\n{result_str}"
        
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


@mcp.tool()
def reset() -> str:
    """Reset all loaded data and variables. Use this to start fresh."""
    state["dataframes"] = {}
    state["variables"] = {}
    return "State reset. All DataFrames and variables cleared."


# --- Run Server ---
if __name__ == "__main__":
    mcp.run()
