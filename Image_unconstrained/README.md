# Unconstrained Rice Classification

Deep learning-based rice grain classification using
fine-tuned convolutional neural networks.

## Models

- Fine-tuned ResNet-50
- Fine-tuned ConvNeXt-Tiny
- Ensemble with the constrained ML pipeline

## Methodology

- Image augmentation using rotations, flips and shifts.
- Five-fold model training.
- Test-time augmentation.
- Ensemble-based probability averaging.

## Results

- Public leaderboard accuracy: 99.32%
- Final ensemble: Constrained v4 + two ResNet-50
  models + ConvNeXt-Tiny.
