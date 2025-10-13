#!/bin/bash

# GPU 1번과 3번만 사용하여 학습 실행
export CUDA_VISIBLE_DEVICES=2,3

echo "Using GPUs: $CUDA_VISIBLE_DEVICES"
echo "Available GPU count: $(python3 -c 'import torch; print(torch.cuda.device_count())')"

python3 main.py --config configs/lora.yaml