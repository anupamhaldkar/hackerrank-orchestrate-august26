"""
Evaluation script for the Message Notification Router.

Compares predictions in output.csv against ground-truth labels in sample_messages.csv.
Computes per-field accuracy, set-based Jaccard similarity for evidence, and overall scores.

Usage:
    python3 evaluation/main.py --predictions ../dataset/output.csv --ground-truth ../dataset/sample_messages.csv
"""

import csv
import sys
import os
from pathlib import Path
from typing import List, Dict, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_csv(path: str) -> List[Dict[str, str]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def parse_evidence_ids(raw: str) -> set:
    if not raw or raw.strip().lower() == "none":
        return set()
    return set(e.strip() for e in raw.split(";") if e.strip())


def evaluate(predictions_path: str, ground_truth_path: str):
    preds = load_csv(predictions_path)
    truths = load_csv(ground_truth_path)

    # Index truths by message_id
    truth_map = {}
    for t in truths:
        mid = t.get("message_id", "")
        if mid:
            truth_map[mid] = t

    if not truth_map:
        print("ERROR: No ground truth rows found.")
        return

    # Metrics
    total = 0
    action_correct = 0
    type_correct = 0
    evidence_jaccard_sum = 0.0
    confidence_error_sum = 0.0
    missing = 0

    results = []

    for pred in preds:
        mid = pred.get("message_id", "")
        if mid not in truth_map:
            continue

        truth = truth_map[mid]
        total += 1

        # Action accuracy
        pred_action = pred.get("action", "").strip().lower()
        true_action = truth.get("action", "").strip().lower()
        action_match = pred_action == true_action
        if action_match:
            action_correct += 1

        # Message type accuracy
        pred_type = pred.get("message_type", "").strip().lower()
        true_type = truth.get("message_type", "").strip().lower()
        type_match = pred_type == true_type
        if type_match:
            type_correct += 1

        # Evidence Jaccard
        pred_evidence = parse_evidence_ids(pred.get("evidence_message_ids", ""))
        true_evidence = parse_evidence_ids(truth.get("evidence_message_ids", ""))
        evidence_jacc = jaccard_similarity(pred_evidence, true_evidence)
        evidence_jaccard_sum += evidence_jacc

        # Confidence calibration (distance from truth)
        try:
            pred_conf = float(pred.get("confidence", 0.5))
        except ValueError:
            pred_conf = 0.5
        try:
            true_conf = float(truth.get("confidence", 0.5))
        except ValueError:
            true_conf = 0.5
        confidence_error_sum += abs(pred_conf - true_conf)

        results.append({
            "message_id": mid,
            "action_match": action_match,
            "type_match": type_match,
            "evidence_jaccard": round(evidence_jacc, 3),
            "confidence_error": round(abs(pred_conf - true_conf), 3),
            "pred_action": pred_action,
            "true_action": true_action,
            "pred_type": pred_type,
            "true_type": true_type,
        })

    # Check for missing predictions
    for mid in truth_map:
        if not any(p.get("message_id") == mid for p in preds):
            missing += 1

    if total == 0:
        print("ERROR: No matching rows found between predictions and ground truth.")
        return

    action_acc = action_correct / total
    type_acc = type_correct / total
    avg_evidence_jacc = evidence_jaccard_sum / total
    avg_conf_error = confidence_error_sum / total

    # Composite score (weighted)
    composite = (0.35 * action_acc) + (0.25 * type_acc) + (0.20 * avg_evidence_jacc) + (0.20 * (1 - avg_conf_error))

    print("=" * 60)
    print("  MESSAGE NOTIFICATION ROUTER — EVALUATION REPORT")
    print("=" * 60)
    print(f"  Total evaluated:        {total}")
    print(f"  Missing predictions:    {missing}")
    print(f"")
    print(f"  Action Accuracy:        {action_acc:.1%}  ({action_correct}/{total})")
    print(f"  Message Type Accuracy:  {type_acc:.1%}  ({type_correct}/{total})")
    print(f"  Evidence Jaccard (avg): {avg_evidence_jacc:.3f}")
    print(f"  Confidence Error (avg): {avg_conf_error:.3f}")
    print(f"")
    print(f"  Composite Score:        {composite:.3f}")
    print("=" * 60)

    # Print per-row details for mismatches
    mismatches = [r for r in results if not r["action_match"] or not r["type_match"]]
    if mismatches:
        print(f"\n  MISMATCHES ({len(mismatches)}):")
        for r in mismatches:
            issues = []
            if not r["action_match"]:
                issues.append(f"action: {r['pred_action']} vs {r['true_action']}")
            if not r["type_match"]:
                issues.append(f"type: {r['pred_type']} vs {r['true_type']}")
            print(f"    {r['message_id']}: {'; '.join(issues)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate Message Notification Router predictions.")
    parser.add_argument("--predictions", type=str, default="../dataset/output.csv")
    parser.add_argument("--ground-truth", type=str, default="../dataset/sample_messages.csv")
    args = parser.parse_args()

    # Resolve relative to the code/ directory (parent of evaluation/)
    code_dir = Path(__file__).parent.parent

    pred_path = Path(args.predictions)
    gt_path = Path(args.ground_truth)

    if not pred_path.is_absolute():
        pred_path = code_dir / args.predictions
    if not gt_path.is_absolute():
        gt_path = code_dir / args.ground_truth

    evaluate(str(pred_path.resolve()), str(gt_path.resolve()))
