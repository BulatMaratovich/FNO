#!/bin/bash

echo "==================================="
echo "Benchmarking all batch sizes"
echo "==================================="

for bs in 8 16 32 64; do
    echo ""
    echo "Batch size: $bs"
    echo "-----------------------------------"

    python benchmark_fft_qat.py \
        --batch_size $bs \
        --num_iterations 100 \
        --device cuda 2>&1 | tee benchmark_bs${bs}.log

    if [ $? -ne 0 ]; then
        echo "✗ Batch size $bs failed (likely OOM)"
        break
    fi
done

echo ""
echo "==================================="
echo "Benchmark complete!"
echo "Check benchmark_bs*.log files"
echo "==================================="
