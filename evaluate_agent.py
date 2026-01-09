"""
Evaluation Script for Data Analysis Agent

Runs the agent on complex multi-table queries, evaluates against ground truth,
and saves trajectories for training.

Usage in notebook:
    from evaluate_agent import run_evaluation
    results, summary = run_evaluation(agent, queries_path="/content/complex_data/complex_queries.json")
"""

import json
import re
import argparse
import time
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

import pandas as pd
import numpy as np


# =============================================================================
# Evaluation Data Structures
# =============================================================================

@dataclass
class EvalResult:
    """Result of evaluating a single query."""
    query_id: str
    query: str
    difficulty: str
    category: str
    ground_truth: Any
    agent_answer: str
    extracted_answer: Any
    is_correct: bool
    success: bool  # Did agent complete without errors?
    num_steps: int
    time_seconds: float
    error: Optional[str] = None
    reasoning_steps: List[str] = field(default_factory=list)
    dataset: Optional[str] = None  # For v2 compatibility
    

@dataclass
class EvalSummary:
    """Summary statistics for evaluation run."""
    total_queries: int
    successful_runs: int
    correct_answers: int
    accuracy: float
    success_rate: float
    avg_steps: float
    avg_time: float
    by_difficulty: Dict[str, Dict[str, float]] = field(default_factory=dict)
    by_category: Dict[str, Dict[str, float]] = field(default_factory=dict)
    by_dataset: Dict[str, Dict[str, float]] = field(default_factory=dict)  # For v2


# =============================================================================
# Answer Extraction and Comparison (handles complex types)
# =============================================================================

def extract_answer_from_response(response: str, ground_truth: Any) -> Any:
    """
    Extract the answer from agent's response based on ground truth type.
    Handles: str, int, float, list, dict
    """
    response = response.strip()
    
    # Boolean
    if isinstance(ground_truth, bool):
        response_lower = response.lower()
        if 'yes' in response_lower or 'true' in response_lower:
            return True
        elif 'no' in response_lower or 'false' in response_lower:
            return False
        return None
    
    # Numeric
    elif isinstance(ground_truth, (int, float)):
        cleaned = response.replace('$', '').replace(',', '').replace('%', '')
        numbers = re.findall(r'-?\d+\.?\d*', cleaned)
        
        if numbers:
            for num_str in numbers:
                try:
                    num = float(num_str)
                    if ground_truth != 0:
                        if abs(num - ground_truth) / abs(ground_truth) < 0.05:
                            return num
                    elif abs(num - ground_truth) < 0.01:
                        return num
                except ValueError:
                    continue
            
            try:
                return float(numbers[0])
            except ValueError:
                pass
        return None
    
    # String (most common - department names, employee names, regions, etc.)
    elif isinstance(ground_truth, str):
        response_lower = response.lower()
        gt_lower = ground_truth.lower()
        
        if gt_lower in response_lower:
            return ground_truth
        
        # Look for quoted strings
        quoted = re.findall(r"['\"]([^'\"]+)['\"]", response)
        for q in quoted:
            if q.lower() == gt_lower:
                return ground_truth
        
        # Look for the ground truth as a word
        words = re.findall(r'\b\w+\b', response_lower)
        if gt_lower in words:
            return ground_truth
        
        return response  # Return raw for inspection
    
    # List (e.g., top 3 employees)
    elif isinstance(ground_truth, list):
        if len(ground_truth) == 0:
            return []
        
        found_items = []
        response_lower = response.lower()
        
        for item in ground_truth:
            if isinstance(item, str) and item.lower() in response_lower:
                found_items.append(item)
            elif str(item) in response:
                found_items.append(item)
        
        return found_items if found_items else response
    
    # Dict (e.g., regional breakdowns, comparisons)
    elif isinstance(ground_truth, dict):
        return response  # Return raw for dict comparison
    
    return response


def compare_answers(ground_truth: Any, agent_answer: Any, tolerance: float = 0.01) -> Tuple[bool, str]:
    """
    Compare ground truth (structured) with agent answer (natural language).
    Returns (is_correct, explanation).
    """
    if ground_truth is None:
        return False, "No ground truth"
    
    # Convert agent_answer to string
    agent_answer = str(agent_answer) if agent_answer is not None else ""
    agent_lower = agent_answer.lower().replace(",", "").replace("$", "")
    
    def number_in_text(num, text, tol=tolerance):
        if isinstance(num, float):
            num_rounded = round(num, 2)
            patterns = [
                str(num_rounded),
                f"{num_rounded:.2f}",
                f"{num_rounded:.1f}",
                f"{num_rounded:.0f}",
                f"{int(num_rounded)}" if num_rounded == int(num_rounded) else None,
            ]
            text_clean = text.replace(",", "")
            for p in patterns:
                if p and p in text_clean:
                    return True
            # Fuzzy check for close numbers
            numbers_in_text = re.findall(r'[\d.]+', text_clean)
            for n in numbers_in_text:
                try:
                    if abs(float(n) - num) / max(abs(num), 1) < tol:
                        return True
                except:
                    pass
            return False
        else:
            return str(num) in text
    
    def string_in_text(s, text):
        return s.lower() in text.lower()
    
    # Single value
    if isinstance(ground_truth, (int, float)):
        if number_in_text(ground_truth, agent_lower):
            return True, "Value found in answer"
        return False, f"Expected {ground_truth}, not found"
    
    if isinstance(ground_truth, str):
        if string_in_text(ground_truth, agent_answer):
            return True, "String found in answer"
        return False, f"Expected '{ground_truth}', not found"
    
    # Dict - check key-value pairs
    if isinstance(ground_truth, dict):
        found_keys = 0
        found_values = 0
        for k, v in ground_truth.items():
            if string_in_text(str(k), agent_answer):
                found_keys += 1
            if isinstance(v, (int, float)):
                if number_in_text(v, agent_lower):
                    found_values += 1
            elif string_in_text(str(v), agent_answer):
                found_values += 1
        
        total = len(ground_truth)
        if found_keys >= total * 0.8 and found_values >= total * 0.8:
            return True, f"Found {found_keys}/{total} keys, {found_values}/{total} values"
        return False, f"Found {found_keys}/{total} keys, {found_values}/{total} values"
    
    # List - check items
    if isinstance(ground_truth, list):
        found = 0
        for item in ground_truth:
            if isinstance(item, (int, float)):
                if number_in_text(item, agent_lower):
                    found += 1
            elif isinstance(item, dict):
                for v in item.values():
                    if string_in_text(str(v), agent_answer):
                        found += 1
                        break
            elif string_in_text(str(item), agent_answer):
                found += 1
        
        total = len(ground_truth)
        if found >= total * 0.8:
            return True, f"Found {found}/{total} items"
        return False, f"Found {found}/{total} items"
    
    # Fallback
    gt_str = str(ground_truth).lower()
    if gt_str in agent_lower or agent_lower in gt_str:
        return True, "String match"
    return False, "No match found"


def compute_reward(result: EvalResult, max_steps: int = 20) -> float:
    """
    Compute reward for a trajectory based on evaluation result.
    
    Reward scheme:
    - Correct answer: +1.0 + efficiency bonus
    - Successful but wrong: +0.1 (at least it ran)
    - Failed: -0.5
    """
    if not result.success:
        return -0.5
    
    if result.is_correct:
        efficiency_bonus = 0.2 * (1 - result.num_steps / max_steps)
        return 1.0 + efficiency_bonus
    else:
        return 0.1


# =============================================================================
# Evaluation Runner
# =============================================================================

class AgentEvaluator:
    """Runs evaluation of agent on query set."""
    
    def __init__(self, agent, queries_path: str, output_dir: str, verbose: bool = True):
        self.agent = agent
        self.queries_path = Path(queries_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        
        # Load queries
        with open(self.queries_path) as f:
            self.queries = json.load(f)
        
        if self.verbose:
            print(f"Loaded {len(self.queries)} queries from {self.queries_path}")
            
            # Show distribution
            categories = defaultdict(int)
            difficulties = defaultdict(int)
            for q in self.queries:
                categories[q['category']] += 1
                difficulties[q['difficulty']] += 1
            print(f"Categories: {dict(categories)}")
            print(f"Difficulties: {dict(difficulties)}")
    
    def run_single_query(self, query: Dict) -> Tuple[EvalResult, Dict]:
        """Run agent on a single query and evaluate."""
        query_id = query['id']
        # Handle both 'query' and 'question' fields
        question = query.get('query') or query.get('question', '')
        ground_truth = query['ground_truth']
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Query: {query_id} ({query['category']}, {query['difficulty']})")
            print(f"Q: {question[:100]}...")
            print(f"Expected: {str(ground_truth)[:80]}...")
        
        start_time = time.time()
        error = None
        
        try:
            answer, trajectory = self.agent.run(question)
            success = trajectory.success
            num_steps = len(trajectory.steps)
        except Exception as e:
            answer = f"Error: {e}"
            success = False
            num_steps = 0
            error = str(e)
            trajectory = None
        
        elapsed = time.time() - start_time
        
        # Extract and compare answer
        extracted = extract_answer_from_response(answer, ground_truth)
        is_correct = compare_answers(extracted, ground_truth)
        
        result = EvalResult(
            query_id=query_id,
            query=question,
            difficulty=query['difficulty'],
            category=query['category'],
            ground_truth=ground_truth,
            agent_answer=answer,
            extracted_answer=extracted,
            is_correct=is_correct,
            success=success,
            num_steps=num_steps,
            time_seconds=round(elapsed, 2),
            error=error,
            reasoning_steps=query.get('reasoning_steps', []),
            dataset=query.get('dataset')  # For v2 compatibility
        )
        
        # Compute reward and add to trajectory
        reward = compute_reward(result)
        trajectory_dict = None
        if trajectory:
            trajectory_dict = trajectory.to_dict()
            trajectory_dict['reward'] = reward
            trajectory_dict['is_correct'] = is_correct
            trajectory_dict['ground_truth'] = ground_truth
            trajectory_dict['query_id'] = query_id
            
            # Add reward to final step
            if trajectory_dict['steps']:
                trajectory_dict['steps'][-1]['reward'] = reward
        
        if self.verbose:
            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            print(f"Answer: {answer[:150]}...")
            print(f"Extracted: {str(extracted)[:80]}...")
            print(f"Result: {status} | Steps: {num_steps} | Time: {elapsed:.1f}s | Reward: {reward:.2f}")
        
        return result, trajectory_dict
    
    def run_all(
        self, 
        filter_difficulty: Optional[str] = None,
        filter_category: Optional[str] = None,
        filter_dataset: Optional[str] = None,
        max_queries: Optional[int] = None
    ) -> Tuple[List[EvalResult], EvalSummary, List[Dict]]:
        """Run evaluation on all queries (with optional filters)."""
        
        # Filter queries
        queries = self.queries
        
        if filter_difficulty:
            queries = [q for q in queries if q['difficulty'] == filter_difficulty]
        if filter_category:
            queries = [q for q in queries if q['category'] == filter_category]
        if filter_dataset:
            queries = [q for q in queries if q.get('dataset') and filter_dataset in q['dataset']]
        if max_queries:
            queries = queries[:max_queries]
        
        print(f"\nRunning evaluation on {len(queries)} queries...")
        print("=" * 60)
        
        results = []
        trajectories = []
        
        for i, query in enumerate(queries):
            if self.verbose:
                print(f"\n[{i+1}/{len(queries)}]", end="")
            
            result, trajectory = self.run_single_query(query)
            results.append(result)
            if trajectory:
                trajectories.append(trajectory)
        
        # Compute summary
        summary = self._compute_summary(results)
        
        # Save results
        self._save_results(results, trajectories, summary)
        
        return results, summary, trajectories
    
    def _compute_summary(self, results: List[EvalResult]) -> EvalSummary:
        """Compute summary statistics."""
        total = len(results)
        successful = sum(1 for r in results if r.success)
        correct = sum(1 for r in results if r.is_correct)
        
        summary = EvalSummary(
            total_queries=total,
            successful_runs=successful,
            correct_answers=correct,
            accuracy=round(correct / total * 100, 1) if total > 0 else 0,
            success_rate=round(successful / total * 100, 1) if total > 0 else 0,
            avg_steps=round(np.mean([r.num_steps for r in results if r.success]), 1) if successful > 0 else 0,
            avg_time=round(np.mean([r.time_seconds for r in results]), 1),
        )
        
        # By difficulty
        for diff in ['easy', 'medium', 'hard']:
            diff_results = [r for r in results if r.difficulty == diff]
            if diff_results:
                diff_correct = sum(1 for r in diff_results if r.is_correct)
                summary.by_difficulty[diff] = {
                    'total': len(diff_results),
                    'correct': diff_correct,
                    'accuracy': round(diff_correct / len(diff_results) * 100, 1)
                }
        
        # By category
        categories = set(r.category for r in results)
        for cat in categories:
            cat_results = [r for r in results if r.category == cat]
            if cat_results:
                cat_correct = sum(1 for r in cat_results if r.is_correct)
                summary.by_category[cat] = {
                    'total': len(cat_results),
                    'correct': cat_correct,
                    'accuracy': round(cat_correct / len(cat_results) * 100, 1)
                }
        
        # By dataset (for v2 compatibility)
        datasets = set(Path(r.dataset).stem for r in results if r.dataset)
        for ds in datasets:
            ds_results = [r for r in results if r.dataset and ds in r.dataset]
            if ds_results:
                ds_correct = sum(1 for r in ds_results if r.is_correct)
                summary.by_dataset[ds] = {
                    'total': len(ds_results),
                    'correct': ds_correct,
                    'accuracy': round(ds_correct / len(ds_results) * 100, 1)
                }
        
        return summary
    
    def _save_results(
        self, 
        results: List[EvalResult], 
        trajectories: List[Dict],
        summary: EvalSummary
    ):
        """Save evaluation results and trajectories."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed results
        results_file = self.output_dir / f"eval_results_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump([asdict(r) for r in results], f, indent=2, default=str)
        
        # Save trajectories (for training)
        trajectories_file = self.output_dir / f"trajectories_{timestamp}.jsonl"
        with open(trajectories_file, 'w') as f:
            for traj in trajectories:
                f.write(json.dumps(traj, default=str) + '\n')
        
        # Save summary
        summary_file = self.output_dir / f"eval_summary_{timestamp}.json"
        with open(summary_file, 'w') as f:
            json.dump(asdict(summary), f, indent=2)
        
        # Print summary
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Total Queries: {summary.total_queries}")
        print(f"Successful Runs: {summary.successful_runs} ({summary.success_rate}%)")
        print(f"Correct Answers: {summary.correct_answers} ({summary.accuracy}%)")
        print(f"Avg Steps: {summary.avg_steps}")
        print(f"Avg Time: {summary.avg_time}s")
        
        print("\nBy Difficulty:")
        for diff, stats in summary.by_difficulty.items():
            print(f"  {diff}: {stats['correct']}/{stats['total']} ({stats['accuracy']}%)")
        
        print("\nBy Category:")
        for cat, stats in sorted(summary.by_category.items()):
            print(f"  {cat}: {stats['correct']}/{stats['total']} ({stats['accuracy']}%)")
        
        if summary.by_dataset:
            print("\nBy Dataset:")
            for ds, stats in sorted(summary.by_dataset.items()):
                print(f"  {ds}: {stats['correct']}/{stats['total']} ({stats['accuracy']}%)")
        
        print(f"\nResults saved to:")
        print(f"  Results: {results_file}")
        print(f"  Trajectories: {trajectories_file}")
        print(f"  Summary: {summary_file}")


# =============================================================================
# Convenience Function (same interface as before)
# =============================================================================

def run_evaluation(
    agent,  # Your DataAnalysisAgent instance
    queries_path: str = "/content/complex_data/complex_queries.json",
    output_dir: str = "/content/eval_results",
    filter_difficulty: Optional[str] = None,
    filter_category: Optional[str] = None,
    filter_dataset: Optional[str] = None, 
    max_queries: Optional[int] = None,
    verbose: bool = True
) -> Tuple[List[EvalResult], EvalSummary]:
    """
    Convenience function to run evaluation.
    
    Args:
        agent: Your DataAnalysisAgent instance
        queries_path: Path to complex_queries.json
        output_dir: Where to save results and trajectories
        filter_difficulty: Only run "medium" or "hard" queries
        filter_category: Only run specific category (multi_table, comparative, etc.)
        filter_dataset: Only run queries for specific dataset (v2 compatibility)
        max_queries: Limit number of queries (for testing)
        verbose: Print progress
    
    Returns:
        results: List of EvalResult for each query
        summary: EvalSummary with aggregate statistics
        
    Example:
        # Run all queries
        results, summary = run_evaluation(agent)
        
        # Run only multi_table queries
        results, summary = run_evaluation(agent, filter_category="multi_table")
        
        # Run first 5 queries only
        results, summary = run_evaluation(agent, max_queries=5)
    """
    evaluator = AgentEvaluator(agent, queries_path, output_dir, verbose)
    results, summary, trajectories = evaluator.run_all(
        filter_difficulty=filter_difficulty,
        filter_category=filter_category,
        filter_dataset=filter_dataset,
        max_queries=max_queries
    )
    return results, summary


def analyze_failures(results: List[EvalResult]) -> None:
    """Print analysis of failed queries."""
    failures = [r for r in results if not r.is_correct]
    
    print(f"\n{'='*60}")
    print(f"FAILED QUERIES: {len(failures)}/{len(results)}")
    print("=" * 60)
    
    for r in failures:
        print(f"\n[{r.query_id}] ({r.category}, {r.difficulty})")
        print(f"  Q: {r.query[:80]}...")
        print(f"  Expected: {str(r.ground_truth)[:60]}...")
        print(f"  Got: {str(r.extracted_answer)[:60]}...")
        print(f"  Success: {r.success}, Steps: {r.num_steps}")
        if r.error:
            print(f"  Error: {r.error}")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Data Analysis Agent v3")
    parser.add_argument("--queries_path", type=str, default="/content/complex_data/complex_queries.json",
                       help="Path to complex_queries.json")
    parser.add_argument("--output_dir", type=str, default="/content/eval_results",
                       help="Directory to save results")
    parser.add_argument("--difficulty", type=str, choices=["medium", "hard"],
                       help="Filter by difficulty")
    parser.add_argument("--category", type=str, 
                       help="Filter by category")
    parser.add_argument("--max_queries", type=int, help="Max queries to run")
    parser.add_argument("--quiet", action="store_true", help="Reduce output verbosity")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Data Analysis Agent v3 Evaluation")
    print("=" * 60)
    print(f"Queries: {args.queries_path}")
    print(f"Output: {args.output_dir}")
    print()
    print("Initialize your agent and call run_evaluation(agent)")
