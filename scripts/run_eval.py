#!/usr/bin/env python3
"""
Run evaluation pipeline against an indexed repo.

Usage:
    python -m scripts.run_eval --repo-id <REPO_ID> [--dataset tests/eval_dataset.json]
"""

import argparse
import json
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.qa_agent import query_codebase_sync
from app.core.vector_store import get_vector_store


def run_eval(repo_id: str, dataset_path: str = "tests/eval_dataset.json"):
    # Verify repo exists
    store = get_vector_store()
    stats = store.get_stats(repo_id)
    if stats["vectors"] == 0:
        print(f"❌ Repo '{repo_id}' has no indexed vectors. Index a repo first.")
        sys.exit(1)

    print(f"📊 Running eval on repo '{repo_id}' ({stats['vectors']} vectors)")
    print(f"   Dataset: {dataset_path}")
    print("=" * 60)

    with open(dataset_path) as f:
        dataset = json.load(f)

    results = []
    correct = 0

    for i, item in enumerate(dataset, 1):
        question = item["question"]
        expected = item.get("expected_keywords", [])

        print(f"\n[{i}/{len(dataset)}] {question}")

        try:
            answer = query_codebase_sync(question=question, repo_ids=[repo_id])
        except Exception as e:
            print(f"   ❌ Error: {e}")
            results.append({"question": question, "correct": False, "error": str(e)})
            continue

        # Check keywords
        matched = [kw for kw in expected if kw.lower() in answer.lower()]
        missed = [kw for kw in expected if kw.lower() not in answer.lower()]
        is_correct = len(matched) >= len(expected) * 0.5 if expected else True

        if is_correct:
            correct += 1
            print(f"   ✅ PASS ({len(matched)}/{len(expected)} keywords)")
        else:
            print(f"   ❌ FAIL ({len(matched)}/{len(expected)} keywords)")
            if missed:
                print(f"   Missing: {', '.join(missed)}")

        print(f"   Answer preview: {answer[:120]}...")

        results.append({
            "question": question,
            "correct": is_correct,
            "matched": len(matched),
            "total_keywords": len(expected),
        })

    # Summary
    total = len(dataset)
    accuracy = (correct / total * 100) if total > 0 else 0

    print("\n" + "=" * 60)
    print(f"📊 RESULTS: {correct}/{total} correct ({accuracy:.1f}% accuracy)")
    print("=" * 60)

    # Save results
    output_path = "eval_results.json"
    with open(output_path, "w") as f:
        json.dump({
            "repo_id": repo_id,
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
            "results": results,
        }, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run eval pipeline")
    parser.add_argument("--repo-id", required=True, help="Repo ID to evaluate against")
    parser.add_argument("--dataset", default="tests/eval_dataset.json", help="Path to eval dataset")
    args = parser.parse_args()

    run_eval(args.repo_id, args.dataset)
