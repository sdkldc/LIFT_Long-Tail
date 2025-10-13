#!/usr/bin/env python3
"""
체크포인트를 로드하여 테스트 평가를 수행하는 스크립트
"""
import os
import sys
import argparse

# 현재 디렉토리를 Python path에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import _C as cfg_default
from trainer import Trainer

def main():
    # 설정 로드 (main.py와 동일한 방식)
    cfg = cfg_default.clone()
    cfg.set_new_allowed(True)
    
    # YAML 설정 로드
    config_path = "configs/lora.yaml"
    if os.path.isfile(config_path):
        cfg.merge_from_file(config_path)
    
    # 체크포인트 경로 설정
    checkpoint_dir = "./output/ImageNet/UsV_UV_PISSA/scale:0.1,lr:1e-2,cl_lr:1e-4,dim:48,wd:5.0e-3,batch_size:64,dp:0.25"
    
    # 테스트 전용 설정
    cfg.test_only = True
    cfg.model_dir = checkpoint_dir
    cfg.gpu = 2
    cfg.wandb_enabled = False  # 테스트 시에는 wandb 비활성화
    
    print(f"Loading checkpoint from: {checkpoint_dir}")
    print("=" * 50)
    
    # Trainer 생성
    trainer = Trainer(cfg)
    
    # 체크포인트 로드
    trainer.load_model(checkpoint_dir)
    
    # 테스트 실행
    print("Starting test evaluation...")
    trainer.test()
    print("Test evaluation completed!")

if __name__ == "__main__":
    main()