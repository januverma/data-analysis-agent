import pandas as pd
import numpy as np

# --- Shared State ---
state = {
    "dataframes": {},
    "variables": {},
}

def reset_state():
    state["dataframes"] = {}
    state["variables"] = {}

# --- Safe Builtins ---
SAFE_BUILTINS = {
    'len': len, 'sum': sum, 'min': min, 'max': max, 'abs': abs,
    'round': round, 'sorted': sorted, 'list': list, 'dict': dict,
    'str': str, 'int': int, 'float': float, 'bool': bool,
    'range': range, 'enumerate': enumerate, 'zip': zip,
    'print': print, 'True': True, 'False': False, 'None': None,
    'set': set, 'tuple': tuple, 'type': type, 'isinstance': isinstance,
}

DANGEROUS_PATTERNS = ['import os', 'import subprocess', 'open(', 'exec(', 'eval(', '__', 'import sys']

# --- Tool Definitions ---
TOOL_DEFINITIONS = [
    {
        "name": "load_csv",
        "description": "Load a CSV file into a named DataFrame for analysis.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the CSV file"
                },
                "name": {
                    "type": "string", 
                    "description": "Name to reference this DataFrame (e.g., 'sales', 'employees')"
                }
            },
            "required": ["file_path", "name"]
        }
    },
    {
        "name": "schema",
        "description": "Get the schema of a loaded DataFrame: column names, types, and sample values.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name of the DataFrame to inspect"
                }
            },
            "required": ["name"]
        }
    },
    {
        "name": "run_code",
        "description": "Execute Python code for data analysis. All loaded DataFrames are available by name. Variables persist between calls. Set 'result = ...' to output results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute. Set 'result = ...' to return output."
                }
            },
            "required": ["code"]
        }
    }
]

# --- Tool Implementations ---
def _get_schema_info(df: pd.DataFrame) -> str:
    """Generate schema info for a DataFrame."""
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


def execute_tool(name: str, args: dict) -> str:
    """Execute a tool and return the result."""
    
    if name == "load_csv":
        try:
            df = pd.read_csv(args["file_path"])
            state["dataframes"][args["name"]] = df
            return f"Loaded '{args['name']}': {len(df)} rows, columns: {list(df.columns)}"
        except Exception as e:
            return f"Error: {e}"
    
    elif name == "schema":
        df_name = args["name"]
        if df_name not in state["dataframes"]:
            available = list(state["dataframes"].keys())
            return f"Error: DataFrame '{df_name}' not found. Available: {available}"
        
        df = state["dataframes"][df_name]
        schema = _get_schema_info(df)
        return f"Schema for '{df_name}' ({len(df)} rows):\n{schema}"
    
    elif name == "run_code":
        code = args.get("code", "").strip()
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
    
    return f"Unknown tool: {name}"
