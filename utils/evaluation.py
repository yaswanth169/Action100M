# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Dict, List, Tuple, Optional
from collections import defaultdict
import json


def temporal_iou(pred_start, pred_end, gt_start, gt_end):
    """
    Compute temporal Intersection over Union between two segments.
    
    Returns value between 0.0 (no overlap) and 1.0 (perfect overlap).
    """
    intersection_start = max(pred_start, gt_start)
    intersection_end = min(pred_end, gt_end)
    intersection = max(0, intersection_end - intersection_start)
    
    union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
    
    if union <= 0:
        return 0.0
    
    return intersection / union


def compute_average_precision(scores, labels):
    """
    Compute Average Precision from confidence scores and binary labels.
    
    Uses 11-point interpolation method.
    """
    if not scores or not labels or sum(labels) == 0:
        return 0.0
    
    # Sort by score descending
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    sorted_labels = [labels[i] for i in sorted_indices]
    
    # Compute precision at each recall point
    tp = 0
    fp = 0
    precisions = []
    recalls = []
    total_positives = sum(labels)
    
    for label in sorted_labels:
        if label:
            tp += 1
        else:
            fp += 1
        
        precision = tp / (tp + fp)
        recall = tp / total_positives
        precisions.append(precision)
        recalls.append(recall)
    
    # 11-point interpolation
    ap = 0.0
    for t in [i / 10.0 for i in range(11)]:
        p_interp = 0.0
        for p, r in zip(precisions, recalls):
            if r >= t:
                p_interp = max(p_interp, p)
        ap += p_interp / 11.0
    
    return ap


def match_predictions_to_ground_truth(predictions, ground_truth, tiou_threshold=0.5):
    """
    Match predicted segments to ground truth segments.
    
    Args:
        predictions: List of dicts with 'start', 'end', 'label', 'score'
        ground_truth: List of dicts with 'start', 'end', 'label'
        tiou_threshold: Minimum tIoU for a match
    
    Returns:
        List of (is_match, score, label) tuples
    """
    if not predictions or not ground_truth:
        return []
    
    # Track which GT segments are already matched
    gt_matched = [False] * len(ground_truth)
    results = []
    
    # Sort predictions by score
    sorted_preds = sorted(predictions, key=lambda x: x.get('score', 0), reverse=True)
    
    for pred in sorted_preds:
        pred_label = pred.get('label', '')
        pred_start = pred.get('start', 0)
        pred_end = pred.get('end', 0)
        pred_score = pred.get('score', 1.0)
        
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(ground_truth):
            if gt_matched[gt_idx]:
                continue
            if gt.get('label', '') != pred_label:
                continue
            
            iou = temporal_iou(pred_start, pred_end, gt.get('start', 0), gt.get('end', 0))
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        is_tp = best_iou >= tiou_threshold
        if is_tp and best_gt_idx >= 0:
            gt_matched[best_gt_idx] = True
        
        results.append({
            'is_tp': is_tp,
            'score': pred_score,
            'label': pred_label,
            'iou': best_iou,
        })
    
    return results


def compute_map_at_tiou(predictions, ground_truth, tiou_threshold=0.5):
    """
    Compute mean Average Precision at a single tIoU threshold.
    
    Args:
        predictions: List of dicts with 'start', 'end', 'label', 'score'
        ground_truth: List of dicts with 'start', 'end', 'label'
        tiou_threshold: tIoU threshold for matching
    
    Returns:
        Dict with 'mAP' and 'per_class_ap'
    """
    # Group by label
    pred_by_label = defaultdict(list)
    gt_by_label = defaultdict(list)
    
    for p in predictions:
        pred_by_label[p.get('label', '')].append(p)
    for g in ground_truth:
        gt_by_label[g.get('label', '')].append(g)
    
    # Get all labels
    all_labels = set(pred_by_label.keys()) | set(gt_by_label.keys())
    
    per_class_ap = {}
    
    for label in all_labels:
        preds = pred_by_label.get(label, [])
        gts = gt_by_label.get(label, [])
        
        if not gts:
            per_class_ap[label] = 0.0
            continue
        
        if not preds:
            per_class_ap[label] = 0.0
            continue
        
        # Match predictions
        matches = match_predictions_to_ground_truth(preds, gts, tiou_threshold)
        
        scores = [m['score'] for m in matches]
        labels = [1 if m['is_tp'] else 0 for m in matches]
        
        ap = compute_average_precision(scores, labels)
        per_class_ap[label] = round(ap * 100, 2)
    
    if not per_class_ap:
        return {'mAP': 0.0, 'per_class_ap': {}}
    
    mAP = sum(per_class_ap.values()) / len(per_class_ap)
    
    return {
        'mAP': round(mAP, 2),
        'per_class_ap': per_class_ap,
    }


def evaluate_predictions(predictions, ground_truth, tiou_thresholds=None):
    """
    Full evaluation pipeline with multiple tIoU thresholds.
    
    Args:
        predictions: List of dicts with 'start', 'end', 'label', 'score'
        ground_truth: List of dicts with 'start', 'end', 'label'
        tiou_thresholds: List of thresholds (default: [0.3, 0.5, 0.7])
    
    Returns:
        Dict with mAP at each threshold and average
    """
    if tiou_thresholds is None:
        tiou_thresholds = [0.3, 0.5, 0.7]
    
    results = {
        'tiou_thresholds': tiou_thresholds,
        'num_predictions': len(predictions),
        'num_ground_truth': len(ground_truth),
    }
    
    maps = []
    for thresh in tiou_thresholds:
        eval_result = compute_map_at_tiou(predictions, ground_truth, thresh)
        key = f'mAP@{thresh}'
        results[key] = eval_result['mAP']
        results[f'per_class_ap@{thresh}'] = eval_result['per_class_ap']
        maps.append(eval_result['mAP'])
    
    results['mAP_average'] = round(sum(maps) / len(maps), 2) if maps else 0.0
    
    return results


def nodes_to_predictions(nodes, score_field='confidence'):
    """
    Convert Action100M nodes to prediction format for evaluation.
    
    Extracts action labels from GPT annotations.
    """
    predictions = []
    
    for node in nodes:
        gpt = node.get('gpt')
        if gpt is None:
            continue
        
        action = gpt.get('action', {})
        label = action.get('brief', '')
        
        if not label or label.lower() in ['n/a', 'na', 'none']:
            continue
        
        predictions.append({
            'start': node.get('start', 0),
            'end': node.get('end', 0),
            'label': label.strip().lower(),
            'score': node.get(score_field, 1.0),
        })
    
    return predictions


def to_activitynet_format(samples):
    """
    Convert Action100M samples to ActivityNet JSON format.
    
    ActivityNet format:
    {
        "version": "VERSION 1.3",
        "database": {
            "video_id": {
                "annotations": [{"segment": [start, end], "label": "action"}],
                "duration": seconds,
                "subset": "validation"
            }
        }
    }
    """
    database = {}
    
    for sample in samples:
        video_uid = sample.get('video_uid', '')
        if isinstance(video_uid, list):
            video_uid = video_uid[0] if video_uid else ''
        
        metadata = sample.get('metadata', {})
        if isinstance(metadata, list) and metadata:
            metadata = metadata[0]
        
        nodes = sample.get('nodes', [])
        if isinstance(nodes, list) and nodes and isinstance(nodes[0], list):
            nodes = nodes[0]
        
        annotations = []
        for node in nodes:
            gpt = node.get('gpt')
            if gpt is None:
                continue
            
            action = gpt.get('action', {})
            label = action.get('brief', '')
            
            if not label or label.lower() in ['n/a', 'na', 'none']:
                continue
            
            annotations.append({
                'segment': [node.get('start', 0), node.get('end', 0)],
                'label': label,
            })
        
        database[video_uid] = {
            'annotations': annotations,
            'duration': metadata.get('duration', 0),
            'subset': 'validation',
        }
    
    return {
        'version': 'ACTION100M EXPORT',
        'database': database,
    }


def to_thumos_format(samples):
    """
    Convert Action100M samples to THUMOS14-style format.
    
    THUMOS format: List of dicts with video_id, t_start, t_end, label
    """
    results = []
    
    for sample in samples:
        video_uid = sample.get('video_uid', '')
        if isinstance(video_uid, list):
            video_uid = video_uid[0] if video_uid else ''
        
        nodes = sample.get('nodes', [])
        if isinstance(nodes, list) and nodes and isinstance(nodes[0], list):
            nodes = nodes[0]
        
        for node in nodes:
            gpt = node.get('gpt')
            if gpt is None:
                continue
            
            action = gpt.get('action', {})
            label = action.get('brief', '')
            
            if not label or label.lower() in ['n/a', 'na', 'none']:
                continue
            
            results.append({
                'video_id': video_uid,
                't_start': node.get('start', 0),
                't_end': node.get('end', 0),
                'label': label,
            })
    
    return results


def generate_evaluation_report(results, output_format='markdown'):
    """Generate formatted evaluation report."""
    if output_format == 'markdown':
        lines = [
            '# Evaluation Report\n',
            f"Predictions: {results.get('num_predictions', 0)}",
            f"Ground Truth: {results.get('num_ground_truth', 0)}",
            '',
            '## Results\n',
            '| Metric | Value |',
            '|--------|-------|',
        ]
        
        for thresh in results.get('tiou_thresholds', []):
            key = f'mAP@{thresh}'
            lines.append(f"| {key} | {results.get(key, 0)}% |")
        
        lines.append(f"| **mAP (avg)** | **{results.get('mAP_average', 0)}%** |")
        
        return '\n'.join(lines)
    
    return str(results)
