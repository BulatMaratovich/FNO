#!/bin/bash

echo "==================================="
echo "Training all FFT-QAT models"
echo "==================================="

# Mixed Precision (lower LR for stability)
echo ""
echo "1/3: Training Mixed Precision QAT..."
python train_fft_qat.py \
    --fft_type mixed_precision \
    --config configs/base.yaml \
    --epochs 100 \
    --lr 5e-4 \
    --device cuda

# Frequency-Adaptive (lower LR for stability)
echo ""
echo "2/3: Training Frequency-Adaptive QAT..."
python train_fft_qat.py \
    --fft_type frequency_adaptive \
    --n_bands 4 \
    --config configs/base.yaml \
    --epochs 100 \
    --lr 5e-4 \
    --device cuda

# Logarithmic (can use higher LR, more stable)
echo ""
echo "3/3: Training Logarithmic QAT..."
python train_fft_qat.py \
    --fft_type logarithmic \
    --config configs/base.yaml \
    --epochs 100 \
    --lr 1e-3 \
    --device cuda

echo ""
echo "==================================="
echo "All models trained!"
echo "Results saved in runs/"
echo "==================================="
