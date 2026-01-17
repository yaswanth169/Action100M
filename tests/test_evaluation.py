# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.evaluation import (
    temporal_iou,
    compute_average_precision,
    match_predictions_to_ground_truth,
    compute_map_at_tiou,
    evaluate_predictions,
    nodes_to_predictions,
    to_activitynet_format,
    to_thumos_format,
    generate_evaluation_report,
)


class TestTemporalIoU:
    def test_perfect_overlap(self):
        assert temporal_iou(0, 10, 0, 10) == 1.0
    
    def test_no_overlap(self):
        assert temporal_iou(0, 5, 10, 15) == 0.0
    
    def test_half_overlap(self):
        iou = temporal_iou(0, 10, 5, 15)
        assert abs(iou - 0.333) < 0.01
    
    def test_contained(self):
        iou = temporal_iou(2, 8, 0, 10)
        assert abs(iou - 0.6) < 0.01
    
    def test_zero_duration(self):
        assert temporal_iou(5, 5, 0, 10) == 0.0


class TestComputeAveragePrecision:
    def test_perfect_predictions(self):
        scores = [0.9, 0.8, 0.7]
        labels = [1, 1, 1]
        ap = compute_average_precision(scores, labels)
        assert ap > 0.9
    
    def test_all_wrong(self):
        scores = [0.9, 0.8, 0.7]
        labels = [0, 0, 0]
        ap = compute_average_precision(scores, labels)
        assert ap == 0.0
    
    def test_empty(self):
        assert compute_average_precision([], []) == 0.0
    
    def test_mixed(self):
        scores = [0.9, 0.8, 0.7, 0.6]
        labels = [1, 0, 1, 0]
        ap = compute_average_precision(scores, labels)
        assert 0 < ap < 1


class TestMatchPredictions:
    def test_basic_match(self):
        preds = [{'start': 0, 'end': 10, 'label': 'walk', 'score': 0.9}]
        gts = [{'start': 0, 'end': 10, 'label': 'walk'}]
        matches = match_predictions_to_ground_truth(preds, gts, 0.5)
        assert len(matches) == 1
        assert matches[0]['is_tp'] == True
    
    def test_no_match_wrong_label(self):
        preds = [{'start': 0, 'end': 10, 'label': 'walk', 'score': 0.9}]
        gts = [{'start': 0, 'end': 10, 'label': 'run'}]
        matches = match_predictions_to_ground_truth(preds, gts, 0.5)
        assert matches[0]['is_tp'] == False
    
    def test_no_match_low_iou(self):
        preds = [{'start': 0, 'end': 5, 'label': 'walk', 'score': 0.9}]
        gts = [{'start': 10, 'end': 20, 'label': 'walk'}]
        matches = match_predictions_to_ground_truth(preds, gts, 0.5)
        assert matches[0]['is_tp'] == False
    
    def test_empty(self):
        assert match_predictions_to_ground_truth([], []) == []


class TestComputeMapAtTiou:
    def test_perfect_predictions(self):
        preds = [
            {'start': 0, 'end': 10, 'label': 'walk', 'score': 0.9},
            {'start': 10, 'end': 20, 'label': 'run', 'score': 0.8},
        ]
        gts = [
            {'start': 0, 'end': 10, 'label': 'walk'},
            {'start': 10, 'end': 20, 'label': 'run'},
        ]
        result = compute_map_at_tiou(preds, gts, 0.5)
        assert result['mAP'] > 90
    
    def test_empty(self):
        result = compute_map_at_tiou([], [])
        assert result['mAP'] == 0.0


class TestEvaluatePredictions:
    def test_full_pipeline(self):
        preds = [
            {'start': 0, 'end': 10, 'label': 'walk', 'score': 0.9},
        ]
        gts = [
            {'start': 0, 'end': 10, 'label': 'walk'},
        ]
        result = evaluate_predictions(preds, gts)
        assert 'mAP@0.3' in result
        assert 'mAP@0.5' in result
        assert 'mAP@0.7' in result
        assert 'mAP_average' in result
    
    def test_custom_thresholds(self):
        preds = [{'start': 0, 'end': 10, 'label': 'walk', 'score': 0.9}]
        gts = [{'start': 0, 'end': 10, 'label': 'walk'}]
        result = evaluate_predictions(preds, gts, tiou_thresholds=[0.5])
        assert 'mAP@0.5' in result


class TestNodesToPredictions:
    def test_conversion(self):
        nodes = [
            {
                'start': 0, 'end': 10, 'level': 1,
                'gpt': {'action': {'brief': 'walk forward'}},
            },
            {
                'start': 10, 'end': 20, 'level': 1,
                'gpt': None,
            },
        ]
        preds = nodes_to_predictions(nodes)
        assert len(preds) == 1
        assert preds[0]['label'] == 'walk forward'
    
    def test_skip_na(self):
        nodes = [
            {'start': 0, 'end': 10, 'gpt': {'action': {'brief': 'N/A'}}},
        ]
        preds = nodes_to_predictions(nodes)
        assert len(preds) == 0


class TestToActivityNetFormat:
    def test_conversion(self):
        samples = [{
            'video_uid': 'vid001',
            'metadata': {'duration': 100},
            'nodes': [
                {'start': 0, 'end': 10, 'gpt': {'action': {'brief': 'walk'}}},
            ],
        }]
        result = to_activitynet_format(samples)
        assert 'database' in result
        assert 'vid001' in result['database']
        assert len(result['database']['vid001']['annotations']) == 1


class TestToThumosFormat:
    def test_conversion(self):
        samples = [{
            'video_uid': 'vid001',
            'nodes': [
                {'start': 0, 'end': 10, 'gpt': {'action': {'brief': 'walk'}}},
            ],
        }]
        result = to_thumos_format(samples)
        assert len(result) == 1
        assert result[0]['video_id'] == 'vid001'
        assert result[0]['t_start'] == 0


class TestGenerateReport:
    def test_markdown(self):
        results = {
            'num_predictions': 10,
            'num_ground_truth': 10,
            'tiou_thresholds': [0.5],
            'mAP@0.5': 75.0,
            'mAP_average': 75.0,
        }
        report = generate_evaluation_report(results)
        assert '# Evaluation Report' in report
        assert 'mAP@0.5' in report


class TestIntegration:
    def test_real_data(self):
        import json
        json_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'data', 'hySSAAw4t24.json'
        )
        if not os.path.exists(json_path):
            pytest.skip('Sample JSON not found')
        
        with open(json_path, 'r', encoding='utf-8') as f:
            sample = json.load(f)
        
        # Convert to predictions
        nodes = sample.get('nodes', [])
        if isinstance(nodes, list) and nodes and isinstance(nodes[0], list):
            nodes = nodes[0]
        
        preds = nodes_to_predictions(nodes)
        assert len(preds) > 0
        
        # Self-evaluation (predictions = ground truth)
        gts = [{'start': p['start'], 'end': p['end'], 'label': p['label']} for p in preds]
        result = evaluate_predictions(preds, gts)
        assert result['mAP_average'] > 90
        
        # Export formats
        activitynet = to_activitynet_format([sample])
        assert len(activitynet['database']) > 0
        
        thumos = to_thumos_format([sample])
        assert len(thumos) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
