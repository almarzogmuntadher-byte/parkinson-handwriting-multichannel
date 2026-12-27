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

## Datasets

### Training and internal evaluation
[Parkinson's Disease Augmented Data of Handdrawings](https://www.kaggle.com/datasets/banilkumar20phd7071/handwritten-parkinsons-disease-augmented-data)
(3,264 augmented images: 1,632 healthy, 1,632 patient)

![Samples from the training dataset](data/samples_primary.png)

### External test
[NewHandPD (Kaggle copy)](https://www.kaggle.com/datasets/rajraunakkumar3301/newhandpd),
originally published by [UNESP](https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd)

![Samples from NewHandPD](data/samples_external.png)

The sample images belong to the respective dataset authors and are not covered
by this repository's code licence.

## Files
- `pd_model_zoo_and_innovations.py`: channels, datasets, architectures, training loop
- `pd_channels_vs_attention_experiment.py`: experiment configurations
- `pd_multiseed_train.py`: multi-seed training and prediction export
- `pd_multiseed_analysis.py`: metrics, statistical tests, figures
- `results/`: per-run log (model, seed, accuracy, time)

## Results: external test (NewHandPD)

Accuracy (%), mean ± SD over 3 seeds.

| Configuration | ResNet-18 | ResNet-34 |
|---|---|---|
| Baseline (RGB) | 48.41 ± 0.89 | 61.48 ± 8.58 |
| MorphChannels | 69.63 ± 1.36 | **70.41 ± 0.26** |
| MorphChannels + MSA | 62.59 ± 6.95 | 67.56 ± 2.19 |
| MSA only | 50.08 ± 1.81 | 49.97 ± 1.71 |
| GradientChannels | 55.61 ± 1.48 | 58.62 ± 3.60 |
| GradientChannels + MSA | 57.68 ± 2.23 | 57.79 ± 4.64 |

### Confusion matrices
![ResNet-18](results/ResNet18_mean_grid.png)

![ResNet-34](results/ResNet34_mean_grid.png)
