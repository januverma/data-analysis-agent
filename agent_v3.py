"""
Data Analysis Agent v3 - Multi-Table & Complex Reasoning

Key changes from v2:
1. Multi-table DataContext - stores multiple named dataframes
2. Persistent compute environment - variables persist across compute calls
3. Plan tool - explicit planning for complex tasks
4. Increased max_steps - supports longer trajectories
5. Better schema info for multiple tables

Usage:
    config = AgentConfig(max_steps=20)
    llm = QwenLLM(config)
    agent = DataAnalysisAgent(llm, config)
    answer, trajectory = agent.run("Complex multi-table query...")
"""

import json
import re
import time
import random
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import numpy as np


# =============================================================================
# Logging
# =============================================================================

def log(msg: str, end: str = "\n"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", end=end, flush=True)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class AgentConfig:
    """Configuration for the Data Analysis Agent."""
    
    # Model settings
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    temperature: float = 0.4
    max_tokens: int = 500  # Increase for complex responses
    
    # Agent settings
    max_steps: int = 20  
    max_errors: int = 3
    max_retries_per_step: int = 2
    
    # Memory settings
    max_memory_entries: int = 30
    max_context_tokens: int = 4000

    # Compute settings
    compute_timeout_seconds: int = 60
    max_result_length: int = 2000
    
    # Reproducibility
    seed: Optional[int] = None
    
    # Output settings
    verbose: bool = True
    trajectory_dir: Optional[str] = None
    
    def __post_init__(self):
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)


# =============================================================================
# Tool Abstraction
# =============================================================================

@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[[Dict[str, Any], Any], str]
    parameters: Dict[str, Any]


class ToolRegistry:
    def __init__(self, tools: List[Tool]):
        self._tools = {t.name: t for t in tools}

    def call(self, name: str, args: Dict[str, Any], context: Any = None) -> str:
        if name not in self._tools:
            return f"Error: Unknown tool '{name}'"
        try:
            return self._tools[name].fn(args, context)
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def describe(self) -> str:
        lines = []
        for t in self._tools.values():
            lines.append(f"• {t.name}: {t.description}")
        return "\n".join(lines)


# =============================================================================
# Multi-Table DataContext
# =============================================================================

class DataContext:
    """
    Supports multiple named dataframes and persistent variables.

    - self.dataframes: Dict[str, pd.DataFrame] - named dataframes
    - self.variables: Dict[str, Any] - persistent variables across compute calls
    """
    
    def __init__(self):
        self.dataframes: Dict[str, pd.DataFrame] = {}
        self.variables: Dict[str, Any] = {}  # Persistent compute variables
        self.config: Optional[AgentConfig] = None
    
    def reset(self):
        self.dataframes.clear()
        self.variables.clear()
    
    def add_dataframe(self, name: str, df: pd.DataFrame):
        """Add a named dataframe."""
        self.dataframes[name] = df
    
    def get_dataframe(self, name: str) -> Optional[pd.DataFrame]:
        """Get a dataframe by name."""
        return self.dataframes.get(name)
    
    def list_dataframes(self) -> List[str]:
        """List all loaded dataframe names."""
        return list(self.dataframes.keys())
    
    def get_default_df(self) -> Optional[pd.DataFrame]:
        """Get the default (first or only) dataframe for backwards compatibility."""
        if not self.dataframes:
            return None
        # Return first loaded, or 'df' if exists
        if 'df' in self.dataframes:
            return self.dataframes['df']
        return next(iter(self.dataframes.values()))


# =============================================================================
# Schema Info
# =============================================================================

def _get_schema_info(df: pd.DataFrame, max_categories: int = 10) -> str:
    """Returns detailed schema with dtypes, stats, and categorical values."""
    lines = []
    
    for col in df.columns:
        dtype = df[col].dtype
        
        try:
            # Boolean columns - check first
            if dtype == 'bool' or (df[col].dropna().isin([True, False, 0, 1]).all() and df[col].nunique() <= 2):
                true_count = df[col].sum() if dtype == 'bool' else (df[col] == True).sum()
                false_count = len(df) - true_count
                lines.append(f"    • {col} (bool): True({true_count}), False({false_count})")
            
            # Numeric columns
            elif pd.api.types.is_numeric_dtype(dtype):
                stats = df[col].describe()
                if 'min' in stats and 'max' in stats:
                    lines.append(
                        f"    • {col} ({dtype}): "
                        f"min={stats['min']:.2f}, max={stats['max']:.2f}, "
                        f"mean={stats['mean']:.2f}"
                    )
                else:
                    lines.append(f"    • {col} ({dtype}): {df[col].nunique()} unique values")
            
            # Categorical / low cardinality
            elif isinstance(dtype, pd.CategoricalDtype) or df[col].nunique() <= max_categories:
                values = df[col].value_counts().head(5)  # Top 5 only
                value_str = ", ".join(f"{v}({c})" for v, c in values.items())
                lines.append(f"    • {col} ({dtype}): {value_str}")
            
            # High cardinality
            else:
                lines.append(f"    • {col} ({dtype}): {df[col].nunique()} unique values")
        
        except Exception:
            lines.append(f"    • {col} ({dtype}): [stats unavailable]")
    
    return "\n".join(lines)


def _truncate_result(result: str, max_length: int = 2000) -> str:
    """Truncates large outputs with a summary."""
    if len(result) <= max_length:
        return result
    
    keep_each = (max_length - 100) // 2
    return (
        result[:keep_each] +
        f"\n\n... [TRUNCATED: {len(result) - max_length} chars omitted] ...\n\n" +
        result[-keep_each:]
    )


# =============================================================================
#  Tools
# =============================================================================

def load_data(args: Dict[str, Any], context: DataContext) -> str:
    """
    Supports naming dataframes.
    
    Args:
        path: CSV file path
        name: Optional name for the dataframe (default: derived from filename)
    """
    path = args.get("path", "").strip()
    if not path:
        return "Error: 'path' required"
    
    # Derive name from path if not provided
    name = args.get("name", "").strip()
    if not name:
        name = Path(path).stem  # e.g., "sales" from "/path/to/sales.csv"
    
    try:
        df = pd.read_csv(path)
        context.add_dataframe(name, df)
        
        schema_info = _get_schema_info(df)
        
        # Show all loaded dataframes
        loaded = context.list_dataframes()
        loaded_str = ", ".join(loaded) if len(loaded) > 1 else name
        
        return (
            f"✓ Loaded '{path}' as '{name}'\n"
            f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns\n"
            f"  Available dataframes: [{loaded_str}]\n\n"
            f"Schema:\n{schema_info}\n\n"
            f"Preview (first 3 rows):\n{df.head(3).to_string(index=False)}"
        )
    except FileNotFoundError:
        return f"Error: File '{path}' not found"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def compute(args: Dict[str, Any], context: DataContext) -> str:
    """
    Supports multiple dataframes and persistent variables.

    Available in code:
        - All loaded dataframes by name (e.g., sales, hr, etc.)
        - 'df' as alias for the first/default dataframe
        - 'pd' and 'np' for pandas/numpy
        - Any variables from previous compute calls
        - Set 'result = ...' to return output
    """
    code = args.get("code", "").strip()
    if not code:
        return "Error: 'code' required"
    
    if not context.dataframes:
        return "Error: No data loaded. Use load_data first."
    
    config = context.config
    timeout = config.compute_timeout_seconds if config else 60
    max_length = config.max_result_length if config else 2000
    
    # Build execution environment with all dataframes
    local_env = {
        'pd': pd,
        'np': np,
        'result': None,
    }
    
    # Add all named dataframes
    for name, df in context.dataframes.items():
        local_env[name] = df.copy()
    
    # Add default 'df' alias
    if 'df' not in local_env:
        local_env['df'] = context.get_default_df().copy()
    
    # Add persistent variables from previous computes
    local_env.update(context.variables)
    
    # Check for dangerous patterns
    dangerous = ['import os', 'import subprocess', 'open(', 'exec(', 'eval(', '__', 'import sys']
    use_subprocess = any(p in code for p in ['while ', 'for ']) or any(p in code for p in dangerous)
    
    if any(p in code for p in dangerous):
        return "Error: Unsafe code pattern detected"
    
    try:
        # Execute code
        exec(code, {"__builtins__": {
            'len': len, 'sum': sum, 'min': min, 'max': max, 'abs': abs,
            'round': round, 'sorted': sorted, 'list': list, 'dict': dict,
            'str': str, 'int': int, 'float': float, 'bool': bool,
            'range': range, 'enumerate': enumerate, 'zip': zip,
            'print': print, 'True': True, 'False': False, 'None': None,
            'set': set, 'tuple': tuple, 'type': type, 'isinstance': isinstance,
        }}, local_env)

        # Persist new variables for future compute calls
        # (exclude builtins and dataframes)
        exclude_keys = {'pd', 'np', 'result', 'df'} | set(context.dataframes.keys())
        for key, value in local_env.items():
            if key not in exclude_keys and not key.startswith('_'):
                # Only persist simple types and dataframes
                if isinstance(value, (int, float, str, bool, list, dict, pd.DataFrame, pd.Series, np.ndarray)):
                    context.variables[key] = value
        
        result = local_env.get('result')
        if result is None:
            # Show what variables were created
            new_vars = [k for k in local_env.keys() if k not in exclude_keys and not k.startswith('_')]
            if new_vars:
                return f"Code executed. Variables created: {new_vars}. Set 'result = ...' to return a value."
            return "Code executed (set 'result = ...' to return a value)"
        
        return _truncate_result(f"Result:\n{result}", max_length)
    
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def plan(args: Dict[str, Any], context: DataContext) -> str:
    """
    Tool for explicit planning.

    Use this to outline your approach for complex multi-step tasks.
    """
    plan_text = args.get("plan", "").strip()
    if not plan_text:
        return "Error: 'plan' required"
    
    # Just acknowledge the plan - it's mainly for the model's reasoning
    steps = plan_text.count('\n') + 1
    return f"Plan recorded ({steps} steps). Proceed with execution."


def finish(args: Dict[str, Any], context: DataContext) -> str:
    """Complete with final answer."""
    answer = args.get("answer", "").strip()
    if not answer:
        return "Error: 'answer' required"
    return f"__FINISH__:{answer}"


def create_tools(config: AgentConfig) -> ToolRegistry:
    """Create tool registry with all tools."""
    
    return ToolRegistry([
        Tool(
            name="load_data",
            description="Load a CSV file as a named dataframe. Args: path (required), name (optional, defaults to filename). Multiple files can be loaded with different names.",
            fn=load_data,
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "CSV file path"},
                    "name": {"type": "string", "description": "Name for the dataframe (optional)"}
                },
                "required": ["path"],
            },
        ),
        Tool(
            name="compute",
            description="Run Python code. All loaded dataframes are available by name (e.g., sales, hr). 'df' is an alias for the first loaded dataframe. 'pd' and 'np' are available. Variables persist between compute calls. Set 'result = ...' to return output.",
            fn=compute,
            parameters={
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python code"}},
                "required": ["code"],
            },
        ),
        Tool(
            name="plan",
            description="Create an execution plan for complex multi-step tasks. Use this before starting a complex analysis to outline your approach.",
            fn=plan,
            parameters={
                "type": "object",
                "properties": {"plan": {"type": "string", "description": "Step-by-step plan"}},
                "required": ["plan"],
            },
        ),
        Tool(
            name="finish",
            description="Complete the task with a final answer. Use when you have gathered enough information to fully answer the question.",
            fn=finish,
            parameters={
                "type": "object",
                "properties": {"answer": {"type": "string", "description": "Complete answer"}},
                "required": ["answer"],
            },
        ),
    ])


# =============================================================================
# LLM (vLLM with HuggingFace fallback)
# =============================================================================

class QwenLLM:
    def __init__(self, config: AgentConfig):
        self.config = config
        self.use_vllm = False
        
        try:
            from vllm import LLM, SamplingParams
            log(f"Loading model with vLLM: {config.model_name}")
            
            self.llm = LLM(
                model=config.model_name,
                trust_remote_code=True,
                dtype="bfloat16",
                seed=config.seed if config.seed else 0,
                max_model_len=8192,
                gpu_memory_utilization=0.90,
            )
            self.tokenizer = self.llm.get_tokenizer()
            self.use_vllm = True
            log(f"✓ vLLM model ready")
            
        except ImportError:
            log("vLLM not available, falling back to HuggingFace Transformers")
            self._init_hf(config)
    
    def _init_hf(self, config: AgentConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        log(f"Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        log(f"Loading model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        log(f"✓ HF model ready on {self.device}")

    def generate(self, messages: List[Dict[str, str]], max_tokens: int = None, temperature: float = None) -> str:
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature if temperature is not None else self.config.temperature
        
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        if self.use_vllm:
            return self._generate_vllm(text, max_tokens, temperature)
        else:
            return self._generate_hf(text, max_tokens, temperature)
    
    def _generate_vllm(self, text: str, max_tokens: int, temperature: float) -> str:
        from vllm import SamplingParams
        
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature if temperature > 0 else 0.0,
            top_p=0.9 if temperature > 0 else 1.0,
        )
        
        start = time.time()
        outputs = self.llm.generate([text], sampling_params)
        elapsed = time.time() - start
        
        result = outputs[0].outputs[0].text.strip()
        tokens = len(outputs[0].outputs[0].token_ids)
        log(f"  Generated {tokens} tokens in {elapsed:.1f}s ({tokens/elapsed:.1f} tok/s)")
        
        return result
    
    def _generate_hf(self, text: str, max_tokens: int, temperature: float) -> str:
        import torch
        
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=4000).to(self.device)
        input_len = inputs["input_ids"].shape[1]

        start = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                top_p=0.9 if temperature > 0 else None,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        elapsed = time.time() - start
        new_tokens = outputs.shape[1] - input_len
        log(f"  Generated {new_tokens} tokens in {elapsed:.1f}s")

        return self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


# =============================================================================
# Trajectory Logging
# =============================================================================

@dataclass
class TrajectoryStep:
    step_num: int
    action_type: str
    action_content: Dict[str, Any]
    observation: Optional[str] = None
    reward: Optional[float] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass 
class Trajectory:
    task: str
    steps: List[TrajectoryStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    success: bool = False
    total_reward: Optional[float] = None
    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    end_time: Optional[str] = None
    config: Optional[Dict] = None
    
    def add_step(self, step: TrajectoryStep):
        self.steps.append(step)
    
    def finalize(self, answer: str, success: bool):
        self.final_answer = answer
        self.success = success
        self.end_time = datetime.now().isoformat()
        
        rewards = [s.reward for s in self.steps if s.reward is not None]
        if rewards:
            self.total_reward = sum(rewards)
    
    def to_dict(self) -> Dict:
        return {
            "task": self.task,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "success": self.success,
            "total_reward": self.total_reward,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "config": self.config,
        }
    
    def save(self, path: str):
        with open(path, "a") as f:
            f.write(json.dumps(self.to_dict()) + "\n")


# =============================================================================
# Action Parsing
# =============================================================================

@dataclass
class AgentAction:
    kind: str  # "think", "tool", "error"
    thought: Optional[str] = None
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    raw: str = ""


def parse_action(raw: str, tool_names: List[str]) -> AgentAction:
    raw = raw.strip()
    if not raw:
        return AgentAction(kind="error", thought="Empty response", raw=raw)

    json_objects = extract_all_json(raw)

    if json_objects:
        for obj in json_objects:
            action = json_to_action(obj, tool_names)
            if action.kind != "error":
                action.raw = raw
                return action
        first_action = json_to_action(json_objects[0], tool_names)
        first_action.raw = raw
        return first_action

    think_match = re.search(
        r'(?:Thought|Think|Reasoning):\s*(.+?)(?=\n(?:Action|Tool|Finish):|$)', 
        raw, re.DOTALL | re.IGNORECASE
    )
    if think_match:
        return AgentAction(kind="think", thought=think_match.group(1).strip(), raw=raw)

    return AgentAction(kind="error", thought="Cannot parse response", raw=raw)


def extract_all_json(text: str) -> List[dict]:
    objects = []

    for match in re.finditer(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL):
        parsed = _try_parse_json(match.group(1))
        if parsed:
            objects.append(parsed)

    depth = 0
    start = None
    for i, char in enumerate(text):
        if char == '{':
            if depth == 0:
                start = i
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0 and start is not None:
                parsed = _try_parse_json(text[start:i+1])
                if parsed:
                    objects.append(parsed)
                start = None

    return objects


def _try_parse_json(s: str) -> Optional[dict]:
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    
    def escape_newlines_in_strings(match):
        content = match.group(0)
        return content.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
    
    fixed = re.sub(r'"(?:[^"\\]|\\.)*"', escape_newlines_in_strings, s, flags=re.DOTALL)
    
    try:
        obj = json.loads(fixed)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    
    return None


def json_to_action(obj: dict, tool_names: List[str]) -> AgentAction:
    t = obj.get("type", "").lower()

    if t in ["think", "thought", "reasoning"]:
        content = obj.get("content") or obj.get("thought") or obj.get("reasoning") or ""
        return AgentAction(kind="think", thought=content)

    if t == "tool":
        name = obj.get("name", "")
        args = obj.get("args", {})
        if name in tool_names:
            return AgentAction(kind="tool", tool_name=name, tool_args=args)
        return AgentAction(kind="error", thought=f"Unknown tool: {name}")

    if t in [n.lower() for n in tool_names]:
        actual_name = next((n for n in tool_names if n.lower() == t), t)
        return AgentAction(kind="tool", tool_name=actual_name, tool_args=obj.get("args", {}))

    if t in ["answer", "final", "response", "finish"]:
        content = obj.get("content") or obj.get("answer") or obj.get("response") or ""
        return AgentAction(kind="tool", tool_name="finish", tool_args={"answer": content})

    return AgentAction(kind="error", thought=f"Unknown action type: {t}")


# =============================================================================
# Memory
# =============================================================================

@dataclass
class MemoryEntry:
    kind: str
    content: str
    token_estimate: int = 0


class Memory:
    def __init__(self, config: AgentConfig):
        self.entries: List[MemoryEntry] = []
        self.config = config
        self._total_tokens = 0
    
    def _estimate_tokens(self, text: str) -> int:
        return len(text) // 4

    def add_thought(self, thought: str):
        content = thought[:800]  # Increased
        tokens = self._estimate_tokens(content)
        self.entries.append(MemoryEntry(kind="thought", content=content, token_estimate=tokens))
        self._total_tokens += tokens
        self._maybe_summarize()

    def add_action(self, action: str):
        content = action[:600]  # Increased
        tokens = self._estimate_tokens(content)
        self.entries.append(MemoryEntry(kind="action", content=content, token_estimate=tokens))
        self._total_tokens += tokens
        self._maybe_summarize()

    def add_observation(self, observation: str):
        content = observation[:1000]  # Increased
        tokens = self._estimate_tokens(content)
        self.entries.append(MemoryEntry(kind="observation", content=content, token_estimate=tokens))
        self._total_tokens += tokens
        self._maybe_summarize()

    def _maybe_summarize(self):
        if self._total_tokens < self.config.max_context_tokens * 0.7:
            return
        
        if len(self.entries) < 8:
            return
        
        split_point = len(self.entries) // 3
        old_entries = self.entries[:split_point]
        
        actions = [e.content for e in old_entries if e.kind == "action"]
        observations = [e.content[:100] for e in old_entries if e.kind == "observation"]
        
        summary = f"[Earlier: {len(actions)} actions. Key results: {'; '.join(observations[:3])}...]"
        summary_tokens = self._estimate_tokens(summary)
        
        removed_tokens = sum(e.token_estimate for e in old_entries)
        self.entries = [MemoryEntry(kind="summary", content=summary, token_estimate=summary_tokens)] + self.entries[split_point:]
        self._total_tokens = self._total_tokens - removed_tokens + summary_tokens

    def format(self) -> str:
        lines = []
        for entry in self.entries:
            if entry.kind == "thought":
                lines.append(f"[Thought] {entry.content}")
            elif entry.kind == "action":
                lines.append(f"[Action] {entry.content}")
            elif entry.kind == "observation":
                lines.append(f"[Observation] {entry.content}")
            elif entry.kind == "summary":
                lines.append(f"[Summary] {entry.content}")
        return "\n".join(lines)

    def clear(self):
        self.entries.clear()
        self._total_tokens = 0

    def get_observations(self) -> List[str]:
        return [e.content for e in self.entries if e.kind == "observation"]


# =============================================================================
#  System Prompt
# =============================================================================

SYSTEM_PROMPT = """You are a data analysis assistant that handles complex multi-step analysis tasks.

## Available Tools
{tools}

## Response Format
Respond with ONE JSON object per turn:

### 1. THINK - Reason about the problem
{{"type": "think", "content": "Let me analyze what's needed..."}}

### 2. PLAN - Outline your approach (for complex tasks)
{{"type": "tool", "name": "plan", "args": {{"plan": "1. Load both datasets\\n2. Merge on key\\n3. Calculate metrics..."}}}}

### 3. TOOL - Call a tool
{{"type": "tool", "name": "load_data", "args": {{"path": "file.csv", "name": "sales"}}}}
{{"type": "tool", "name": "compute", "args": {{"code": "result = sales.merge(hr, on='id')"}}}}

### 4. FINISH - Complete with final answer
{{"type": "tool", "name": "finish", "args": {{"answer": "Based on my analysis..."}}}}

## Multi-Table Analysis
- Load multiple files with different names: load_data with name="sales", name="hr", etc.
- Access them in compute by name: sales, hr, etc.
- Variables persist between compute calls

## Guidelines
1. For complex tasks, start with a plan
2. Load all needed data first
3. Use descriptive variable names in compute
4. Variables persist between compute calls - build up analysis step by step
5. Finish with comprehensive answer including methodology

## IMPORTANT
- Respond with ONLY a JSON object, no other text
- For multi-step analysis, break down into smaller compute calls
- Always set 'result = ...' to see intermediate outputs"""


RETRY_PROMPT = """Your previous response was not valid JSON. Respond with ONLY a JSON object:

{"type": "think", "content": "your reasoning"}
{"type": "tool", "name": "tool_name", "args": {...}}
{"type": "tool", "name": "finish", "args": {"answer": "your answer"}}

Respond with only the JSON object:"""


def build_messages(request: str, memory: Memory, tools: ToolRegistry, retry: bool = False) -> List[Dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(tools=tools.describe())},
        {"role": "user", "content": request},
    ]

    history = memory.format()
    if history:
        messages.append({
            "role": "assistant",
            "content": f"Progress so far:\n{history}\n\nContinuing:"
        })
    
    if retry:
        messages.append({"role": "user", "content": RETRY_PROMPT})

    return messages


# =============================================================================
# Data Analysis Agent
# =============================================================================

class DataAnalysisAgent:
    """
    Agent with:
    - Multi-table support
    - Persistent compute variables
    - Plan tool for complex tasks
    """

    def __init__(self, llm: QwenLLM, config: AgentConfig = None):
        self.config = config or AgentConfig()
        self.llm = llm
        self.tools = create_tools(self.config)
    
    def run(self, request: str) -> Tuple[str, Trajectory]:
        log(f"Task: {request}")
        
        context = DataContext()
        context.config = self.config
        memory = Memory(self.config)
        
        trajectory = Trajectory(
            task=request,
            config=asdict(self.config)
        )
        
        errors = 0

        for step in range(self.config.max_steps):
            if self.config.verbose:
                print(f"\n{'─'*60}\nStep {step+1}/{self.config.max_steps}")

            action = self._get_action_with_retry(request, memory, context)

            if self.config.verbose:
                self._print_action(action)

            if action.kind == "error":
                errors += 1
                memory.add_thought(f"[Error] {action.thought}")
                
                trajectory.add_step(TrajectoryStep(
                    step_num=step,
                    action_type="error",
                    action_content={"error": action.thought},
                ))
                
                if errors >= self.config.max_errors:
                    answer = self._fallback_answer(request, memory, f"Too many errors: {action.thought}")
                    trajectory.finalize(answer, success=False)
                    return answer, trajectory
                continue

            errors = 0

            if action.kind == "think":
                memory.add_thought(action.thought or "")
                
                trajectory.add_step(TrajectoryStep(
                    step_num=step,
                    action_type="think",
                    action_content={"thought": action.thought},
                ))
                continue

            if action.kind == "tool":
                tool_name = action.tool_name or ""
                tool_args = action.tool_args or {}

                memory.add_action(f"{tool_name}({json.dumps(tool_args)})")
                result = self.tools.call(tool_name, tool_args, context)

                if self.config.verbose:
                    print(f"Result: {result[:300]}{'...' if len(result) > 300 else ''}")

                if result.startswith("__FINISH__:"):
                    answer = result[len("__FINISH__:"):]
                    
                    trajectory.add_step(TrajectoryStep(
                        step_num=step,
                        action_type="tool",
                        action_content={"name": tool_name, "args": tool_args},
                        observation=answer,
                    ))
                    
                    if self.config.verbose:
                        print(f"\n{'='*60}")
                        print("FINAL ANSWER:")
                        print(f"{'='*60}")
                        print(answer)
                    
                    trajectory.finalize(answer, success=True)
                    return answer, trajectory

                memory.add_observation(result)
                
                trajectory.add_step(TrajectoryStep(
                    step_num=step,
                    action_type="tool",
                    action_content={"name": tool_name, "args": tool_args},
                    observation=result,
                ))

        answer = self._fallback_answer(request, memory, "Reached maximum steps")
        trajectory.finalize(answer, success=False)
        return answer, trajectory

    def _get_action_with_retry(self, request: str, memory: Memory, context: DataContext) -> AgentAction:
        for attempt in range(self.config.max_retries_per_step + 1):
            retry = attempt > 0
            
            messages = build_messages(request, memory, self.tools, retry=retry)
            raw = self.llm.generate(messages)

            if self.config.verbose:
                prefix = "  [Retry] " if retry else "  "
                print(f"{prefix}Raw: {raw[:200]}{'...' if len(raw) > 200 else ''}")

            action = parse_action(raw, self.tools.names())
            
            if action.kind != "error":
                return action
            
            if attempt < self.config.max_retries_per_step:
                if self.config.verbose:
                    print(f" Parse failed, retrying ({attempt + 1}/{self.config.max_retries_per_step})...")
        
        return action

    def _print_action(self, action: AgentAction):
        if action.kind == "think":
            print(f"  💭 THINK: {action.thought[:150]}{'...' if action.thought and len(action.thought) > 150 else ''}")
        elif action.kind == "tool":
            args_str = json.dumps(action.tool_args)[:80]
            print(f"  🔧 TOOL: {action.tool_name}({args_str})")
        elif action.kind == "error":
            print(f"  ❌ ERROR: {action.thought}")

    def _fallback_answer(self, request: str, memory: Memory, reason: str) -> str:
        observations = memory.get_observations()
        if observations:
            return (
                f"I wasn't able to complete the full analysis ({reason}), "
                f"but here's what I found:\n\n" + 
                "\n".join(observations[-3:])
            )
        return f"I couldn't complete this request: {reason}"
