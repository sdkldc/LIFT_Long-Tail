import os
import re
import time
import random
import argparse
import numpy as np
import torch
import wandb
from utils.config import _C as cfg_default

from utils.logger import setup_logger

from trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", "-d", type=str, default="", help="data config file")
    parser.add_argument("--backbone", "-b", type=str, default="", help="backbone config file")
    parser.add_argument("--method", "-m", type=str, default="", help="fine-tuning method config file")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER,
                        help="modify config options using the command-line")
    parser.add_argument("--config", "-c", type=str, default=None, help="YAML config path")
    return parser.parse_args()


def main(args):
    # cfg 로드 및 병합
    cfg = cfg_default.clone() # 설정 default 복사
    cfg.set_new_allowed(True)
    if args.config: # yaml 파일이 전달된 경우 
        cfg.merge_from_file(args.config) # yaml 덮어쓰기

    # yaml 전달된 경우
    def _merge_optional(name, subdir, val):
        if not val:
            return # 없는 경우 건너 띔
        path = os.path.join(subdir, val + ".yaml")
        if os.path.isfile(path):
            cfg.merge_from_file(path)
        else:
            print(f"[warn] {name} config not found: {path}")

    _merge_optional("data", "./configs/data", args.data)
    _merge_optional("backbone", "./configs/backbone", args.backbone)
    _merge_optional("method", "./configs/method", args.method)

    if args.opts:
        cfg.merge_from_list(args.opts)

    # 출력 경로 없을 경우 ./output/data_backbone_method_opts 파일 생성
    #  os.path.join("폴더이름", "파일이름")
    if cfg.output_dir is None:
        cfg_name = "_".join([x for x in [args.data, args.backbone, args.method] if x])
        opts_name = "".join(["_" + item for item in (args.opts or [])])
        cfg.output_dir = os.path.join("./output", (cfg_name or "run") + opts_name)
    else:
        cfg.output_dir = os.path.join("./output", cfg.output_dir)

    # If exp_name is provided, use it as-is (no timestamp), and sync directory leaf name
    try:
        exp = getattr(cfg, "exp_name", None)
        exp_str = str(exp).strip() if exp is not None else ""
        if exp_str:
            cfg.exp_name = exp_str
            # Determine if CLI explicitly provided output_dir
            cli_overrode_output_dir = False
            try:
                cli_overrode_output_dir = any(tok == "output_dir" for tok in (args.opts or []))
            except Exception:
                cli_overrode_output_dir = False

            # If output_dir looks like a base path (trailing slash), place exp_name as the leaf
            out_str = str(cfg.output_dir)
            if out_str.endswith(os.sep) or os.path.basename(out_str) == "":
                cfg.output_dir = os.path.join(out_str, cfg.exp_name)
            # Otherwise, if CLI did not override and the leaf name differs, sync it to exp_name
            elif not cli_overrode_output_dir:
                base = out_str.rstrip(os.sep)
                parent = os.path.dirname(base)
                cfg.output_dir = os.path.join(parent if parent else "./output", cfg.exp_name)
    except Exception:
        pass
    # If the output directory already exists and is non-empty, avoid overwriting
    def _ensure_unique_dir(path):
        try:
            if (not os.path.exists(path)) or (len(os.listdir(path)) == 0):
                return path
        except Exception:
            return path
        # Append a short suffix (MMSS) to avoid clobbering previous results
        suffix = time.strftime("-%M%S")
        new_path = path + suffix
        print(f"[info] output_dir exists and non-empty; use {new_path}")
        return new_path
    cfg.output_dir = _ensure_unique_dir(cfg.output_dir)
    print(f"Output directory: {cfg.output_dir}")

    setup_logger(cfg.output_dir)

    print("** Config **")
    print(cfg) # 설정 출력
    print("************")

    # Initialize wandb
    wandb_project = getattr(cfg, "wandb_project", "LIFT-LongTail")
    # Prefer explicit wandb_name if provided; fallback to exp_name; else output_dir leaf
    _wn = getattr(cfg, "wandb_name", None)
    wandb_name = None
    try:
        if isinstance(_wn, str) and len(_wn.strip()) > 0:
            wandb_name = _wn.strip()
    except Exception:
        pass
    if not wandb_name:
        _en = getattr(cfg, "exp_name", None)
        if isinstance(_en, str) and len(str(_en).strip()) > 0:
            wandb_name = str(_en).strip()
        else:
            wandb_name = os.path.basename(cfg.output_dir)
    wandb_enabled = getattr(cfg, "wandb_enabled", True)
    
    if wandb_enabled:
        wandb.init(
            project=wandb_project,
            name=wandb_name,
            config=dict(cfg),
            dir=cfg.output_dir
        )
        print(f"[info] Wandb initialized - Project: {wandb_project}, Name: {wandb_name}")
    else:
        print("[info] Wandb disabled")

    # seed
    if cfg.seed is not None:
        seed = cfg.seed
        print(f"Setting fixed seed: {seed}")
        random.seed(seed)
        np.random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # cuDNN 설정
    if cfg.deterministic:
        print("Setting deterministic operations.")
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = False
        torch.utils.deterministic.fill_uninitialized_memory = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True

    # cfg : default + yaml + opts(parser) 병합된 설정
    trainer = Trainer(cfg)
    
    # checkpoint 로드
    # model_dir은 체크포인트가 저장된 폴더
    if cfg.model_dir is not None:
        trainer.load_model(cfg.model_dir)

    # test_only 모드
    if cfg.test_only is True:
        if cfg.model_dir is None:
            cfg.model_dir = cfg.output_dir[:cfg.output_dir.index("_test_only_True")]
            print(f"Model directory: {cfg.model_dir}")
        trainer.load_model(cfg.model_dir)
        trainer.test()
        return

    if cfg.zero_shot:
        trainer.test()
        return
    # 학습 및 테스트
    trainer.train()
    trainer.test()


if __name__ == "__main__":
    args = parse_args()
    main(args)
