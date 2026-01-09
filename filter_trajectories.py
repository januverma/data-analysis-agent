"""
Trajectory Filtering for Evaluation and Training Data

Simple filtering: exact match correctness + step limit + no loops
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class FilterConfig:
    max_steps: int = 10
    require_correct: bool = True
    check_loops: bool = True


@dataclass 
class TrajectoryQuality:
    query_id: str
    is_correct: bool
    step_count: int
    has_loops: bool
    is_high_quality: bool = False
    rejection_reasons: List[str] = field(default_factory=list)


def _detect_loops(traj_data: Dict) -> bool:
    """Detect if same action repeated >3 times."""
    trajectory = traj_data.get('steps', [])
    action_sigs = []
    for step in trajectory:
        if step.get('action_type') == 'tool':
            action = step.get('action_content', {})
            sig = f"{action.get('name', '')}:{str(action.get('args', {}))[:100]}"
            action_sigs.append(sig)
    
    if len(action_sigs) < 3:
        return False
    
    counts = Counter(action_sigs)
    return counts.most_common(1)[0][1] > 3 if counts else False


def filter_trajectories(
    results_path: str,
    trajectories_path: str,
    config: Optional[FilterConfig] = None
) -> Dict[str, Any]:
    if config is None:
        config = FilterConfig()
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    trajectories = []
    with open(trajectories_path, 'r') as f:
        for line in f:
            if line.strip():
                trajectories.append(json.loads(line))
    
    high_quality = []
    rejected = []
    
    for result, traj_data in zip(results, trajectories):
        trajectory = traj_data.get('steps', [])
        
        # Extract fields
        query_id = result.get('query_id', 'unknown')
        is_correct = result.get('is_correct', result.get('correct', False))
        step_count = result.get('num_steps', result.get('steps', len(trajectory)))
        has_loops = _detect_loops(traj_data) if config.check_loops else False
        
        # Build quality assessment
        rejection_reasons = []
        
        if config.require_correct and not is_correct:
            rejection_reasons.append("Incorrect")
        
        if step_count > config.max_steps:
            rejection_reasons.append(f"Steps: {step_count}")
        
        if has_loops:
            rejection_reasons.append("Loops")
        
        quality = TrajectoryQuality(
            query_id=query_id,
            is_correct=is_correct,
            step_count=step_count,
            has_loops=has_loops,
            is_high_quality=len(rejection_reasons) == 0,
            rejection_reasons=rejection_reasons,
        )
        
        item = {'result': result, 'trajectory': traj_data, 'quality': quality}
        if quality.is_high_quality:
            high_quality.append(item)
        else:
            rejected.append(item)
    
    return {'high_quality': high_quality, 'rejected': rejected}


def print_report(filtered: Dict[str, Any]):
    hq = filtered['high_quality']
    rj = filtered['rejected']
    total = len(hq) + len(rj)
    
    print("=" * 60)
    print("TRAJECTORY FILTERING REPORT")
    print("=" * 60)
    print(f"\nTotal: {total} | Accepted: {len(hq)} ({len(hq)/total:.0%}) | Rejected: {len(rj)}")
    
    print("\n✓ ACCEPTED:")
    for item in hq:
        q = item['quality']
        print(f"  {q.query_id}: {q.step_count} steps")
    
    print("\n✗ REJECTED:")
    for item in rj:
        q = item['quality']
        print(f"  {q.query_id}: {', '.join(q.rejection_reasons)}")
    
    # Category breakdown
    print("\n📊 BY CATEGORY:")
    cats = {}
    for item in hq + rj:
        cat = item['result'].get('category', '?')
        if cat not in cats:
            cats[cat] = {'accepted': 0, 'total': 0}
        cats[cat]['total'] += 1
        if item in hq:
            cats[cat]['accepted'] += 1
    
    for cat, stats in sorted(cats.items()):
        rate = stats['accepted'] / stats['total'] if stats['total'] > 0 else 0
        bar = "█" * int(rate * 10) + "░" * (10 - int(rate * 10))
        print(f"  {cat:15} {bar} {stats['accepted']}/{stats['total']}")


def export_training_data(filtered: Dict[str, Any], output_path: str):
    with open(output_path, 'w') as f:
        for item in filtered['high_quality']:
            r = item['result']
            q = item['quality']
            
            # Your format uses 'steps'
            traj_data = item['trajectory']
            trajectory = traj_data.get('steps', [])
            
            example = {
                'query_id': q.query_id,
                'query': r.get('query', ''),
                'category': r.get('category', ''),
                'ground_truth': r.get('ground_truth', r.get('expected', '')),
                'agent_answer': r.get('extracted_answer', r.get('agent_answer', '')),
                'trajectory': trajectory,
                'num_steps': q.step_count,
            }
            f.write(json.dumps(example) + '\n')
    print(f"\n Exported {len(filtered['high_quality'])} examples to {output_path}")
