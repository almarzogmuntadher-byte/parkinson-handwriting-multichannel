# Multi-Channel ResNet for Parkinson's Disease Detection from Handwriting

Code for the paper "Proposing a Deep ResNet with Multi-Channel Input Enhancement
for Parkinson's Handwriting Detection".

## Setup
    pip install -r requirements.txt
Prepare the data as described in `data/README.md`. Paths can be overridden with
the environment variables `PD_CSV` and `PD_EXTERNAL_CSV`.

## Reproduce the 12 configurations (3 seeds)
    python pd_multiseed_train.py --seeds 29 101 202 --depths 18 34
    python pd_multiseed_analysis.py

## Dataset statistics
    python pd_data_report.py

## Files
- `pd_model_zoo_and_innovations.py`: channels, datasets, architectures, training loop
- `pd_channels_vs_attention_experiment.py`: experiment configurations
- `pd_multiseed_train.py`: multi-seed training and prediction export
- `pd_multiseed_analysis.py`: metrics, statistical tests, figures
- `results/`: per-run log (model, seed, accuracy, time)
