# Evaluation Module

Benchmark evaluation utilities for temporal action localization on Action100M.

## Background

### What I Studied

Temporal Action Localization (TAL) is a fundamental task in video understanding. Before building this module, I studied:

1. **THUMOS14 Challenge** - Standard benchmark for action detection in untrimmed videos
2. **ActivityNet-v1.3** - Large-scale dataset with temporal action annotations
3. **Evaluation metrics** - How tIoU and mAP are computed in academic papers
4. **Existing implementations** - Reference code from ActivityNet evaluation toolkit

Key papers I reviewed:
- "Temporal Action Detection with Structured Segment Networks" (ICCV 2017)
- "BSN: Boundary Sensitive Network" (ECCV 2018)
- ActivityNet Challenge evaluation protocols

### What I Identified

After analyzing the Action100M repository, I identified a critical gap:

**Problem:** Action100M provides 100M+ temporally localized action annotations, but:
- No evaluation tools exist in the repository
- Researchers cannot benchmark their model predictions
- No way to export data to standard formats (ActivityNet, THUMOS)
- Inconsistent with established evaluation practices in the field

**Impact:** Without evaluation tools, researchers training models on Action100M have no standardized way to measure and compare performance.

### My Solution

I built this module to provide:

1. **Industry-standard metrics** - Same tIoU and mAP computation used in THUMOS/ActivityNet challenges
2. **Format converters** - Export Action100M data to ActivityNet JSON and THUMOS14 formats
3. **Zero dependencies** - Pure Python implementation, no external packages required
4. **Comprehensive testing** - 23 unit tests covering all functions

## Functions

| Function | Purpose |
|----------|---------|
| `temporal_iou` | Compute overlap between two time segments |
| `compute_average_precision` | AP from precision-recall curve |
| `match_predictions_to_ground_truth` | Match predictions to GT segments |
| `compute_map_at_tiou` | mAP at single tIoU threshold |
| `evaluate_predictions` | Full evaluation pipeline |
| `nodes_to_predictions` | Convert Action100M nodes to eval format |
| `to_activitynet_format` | Export to ActivityNet JSON |
| `to_thumos_format` | Export to THUMOS14 format |

## Usage

### Basic Evaluation

```python
from utils.evaluation import evaluate_predictions

predictions = [
    {'start': 0.0, 'end': 5.2, 'label': 'chop vegetables', 'score': 0.95},
    {'start': 5.5, 'end': 12.0, 'label': 'stir pot', 'score': 0.87},
]

ground_truth = [
    {'start': 0.0, 'end': 5.0, 'label': 'chop vegetables'},
    {'start': 6.0, 'end': 12.0, 'label': 'stir pot'},
]

results = evaluate_predictions(predictions, ground_truth)
print(f"mAP@0.5: {results['mAP@0.5']}%")
print(f"Average mAP: {results['mAP_average']}%")
```

### From Action100M Nodes

```python
from utils.evaluation import nodes_to_predictions, evaluate_predictions

predictions = nodes_to_predictions(sample['nodes'])
ground_truth = [...]  # Your ground truth annotations
results = evaluate_predictions(predictions, ground_truth)
```

### Export to Standard Formats

```python
from utils.evaluation import to_activitynet_format, to_thumos_format
import json

# ActivityNet JSON format
activitynet = to_activitynet_format([sample])
with open('activitynet_export.json', 'w') as f:
    json.dump(activitynet, f)

# THUMOS14 format
thumos = to_thumos_format([sample])
```

## Metrics Explained

### Temporal IoU (tIoU)

```
tIoU = Intersection / Union

     pred:    |-------|
     gt:          |-------|
              
     intersection:    |-|
     union:       |---------|
```

Values range from 0.0 (no overlap) to 1.0 (perfect match).

### Mean Average Precision (mAP)

1. For each action class, compute Precision-Recall curve
2. Calculate Area Under Curve (Average Precision)
3. Average across all classes

Standard thresholds: [0.3, 0.5, 0.7]

## How This Helps Researchers

1. **Enables benchmarking** - Models trained on Action100M can now be compared
2. **Standard metrics** - Consistent with THUMOS/ActivityNet challenge protocols
3. **Research reproducibility** - Same evaluation methodology across papers
4. **Ecosystem compatibility** - Export to existing evaluation pipelines

## Tests

```bash
python -m pytest tests/test_evaluation.py -v
```

23 test cases covering all functions and edge cases.
