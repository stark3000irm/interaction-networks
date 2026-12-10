# Interaction Networks: Learning Physical Dynamics

An educational implementation inspired by [Interaction Networks for Learning about Objects, Relations and Physics](https://arxiv.org/abs/1612.00222) (Battaglia et al., 2016).

## Objective
Learn the acceleration of interacting particles from positions and velocities using a relation-based neural network. Compare against an object-only baseline.

## Method
- Generate synthetic 2D softened gravitational interactions.
- Encode directed pairwise relative positions and velocities.
- Aggregate learned messages at each receiver.
- Predict acceleration and evaluate on held-out configurations.

## Run
```bash
pip install -r requirements.txt
python train.py
```

## Status and limitations
Starter implementation; training and benchmark results have not yet been verified. This is a simplified educational experiment, not a reproduction of the full original paper. Code is AI-assisted and requires author review. No original upstream code is copied.
