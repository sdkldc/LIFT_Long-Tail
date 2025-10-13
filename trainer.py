import os
import sys
import time
import datetime
import math
import random
import numpy as np
from collections import OrderedDict
from sklearn.linear_model import LogisticRegression
from functools import partial
import torch.nn as nn
from tqdm import tqdm
import warnings

import torch
import torch.nn.functional as F  # 추가
from torch.cuda.amp import GradScaler  # GradScaler import 추가
# from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder  # ImageFolder import 추가
from torchvision.transforms import InterpolationMode  # InterpolationMode import 추가
from collections import defaultdict
import wandb

from clip import clip
from timm.models.vision_transformer import (
    vit_base_patch16_224, vit_base_patch16_384,
    vit_large_patch16_224, vit_large_patch16_384,
)
from timm.models.resnet import resnet50, resnet101, resnet152

from models import PEFT_Model, debug_check_base_trainable
from models.modules import MoELoRA, MoESVDLoRA
import datasets

from utils.evaluator import Evaluator
from utils.losses import *
from utils.meter import AverageMeter
from utils.samplers import DownSampler
from utils.transforms import *


# GroupBatchSampler를 Trainer 클래스 외부로 이동
class GroupBatchSampler:
    def __init__(self, labels, cls_to_group, batch_size: int, shuffle: bool = True, drop_last: bool = False,
                 balance_mode: str = "none", epoch_start_balance: int = 0):
        # labels: torch.LongTensor [N]
        self.labels = labels # 정수형 레이블 리스트
        self.cls_to_group = cls_to_group # "many" / "mid" / "few" 문자열 리스트
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle) # 배치 셔플 여부
        self.drop_last = bool(drop_last) # 마지막 배치 버림 여부
        self.balance_mode = str(balance_mode or "none").lower() # "none" / "tail_to_mid" / "tail_alone"
        self.epoch_start_balance = int(max(0, epoch_start_balance)) # 해당 epoch부터 오버샘플링 시작
        self._cur_epoch = 0
        # 그룹별 인덱스 사전 구성
        self.group2indices = {}
        # 인덱스를 리스트로 변환 후 그룹별로 인덱스 분류
        lbl_list = labels.tolist() if torch.is_tensor(labels) else list(labels)
        for i, y in enumerate(lbl_list):
            g = cls_to_group[int(y)] # 레이블에 해당하는 그룹, ex : cls_to_group = {0: "head", 1: "tail"}
            self.group2indices.setdefault(g, []).append(i) # 데이터 인덱스를 그룹별로 분류
        # ex) group2indices = {"head": [0,2,5,6,...], "tail": [1,3,4,7,...], "mid": [...]}
        
        # 기본(오버샘플링 전) 그룹별 배치 수 계산 저장
        self.base_group_counts = {}
        # g : 그룹 이름, idxs : 해당 그룹의 데이터 인덱스 리스트
        for g, idxs in self.group2indices.items():
            n_full, rem = divmod(len(idxs), self.batch_size)
            cnt = n_full
            if (not self.drop_last) and rem > 0:
                cnt += 1
            # base_group_counts : 그룹별 배치 수
            self.base_group_counts[g] = cnt

    def set_epoch(self, epoch_idx: int):
        self._cur_epoch = int(max(0, epoch_idx))

    def __iter__(self):
        # 그룹별로 셔플 후 동일 그룹 내에서만 배치를 생성, 그 뒤 전체 배치들을 셔플하여 반환
        all_batches = []

        # 1) 기본 청크 분할
        group_batches = {}
        for g, idxs in self.group2indices.items(): # 그룹별 배치 생성
            idxs = list(idxs)
            if self.shuffle: # 그룹 내에서 데이터 셔플
                random.shuffle(idxs)
            batches = []
            for s in range(0, len(idxs), self.batch_size):
                chunk = idxs[s:s + self.batch_size]
                if self.drop_last and len(chunk) < self.batch_size:
                    continue
                batches.append(chunk) # 배치 단위로 청크, [[], [], ...]
            group_batches[g] = (idxs, batches) # 그룹별 (인덱스 리스트, 배치 청크 리스트) 저장

        # 2) tail_alone 모드: Head와 Mid를 혼합하여 배치 생성, Tail은 단독 배치
        if self.balance_mode == "tail_alone":
            # Head와 Mid 인덱스를 합쳐서 혼합 배치 생성
            head_indices = self.group2indices.get("head", [])
            mid_indices = self.group2indices.get("mid", [])
            
            if head_indices or mid_indices:
                # Head + Mid 인덱스 합치기
                mixed_indices = list(head_indices) + list(mid_indices)
                if self.shuffle:
                    random.shuffle(mixed_indices)
                
                # 혼합 배치 생성
                mixed_batches = []
                for s in range(0, len(mixed_indices), self.batch_size):
                    chunk = mixed_indices[s:s + self.batch_size]
                    if self.drop_last and len(chunk) < self.batch_size:
                        continue
                    mixed_batches.append(chunk)
                
                # 기존 head, mid 배치를 혼합 배치로 교체
                if "head" in group_batches:
                    del group_batches["head"]
                if "mid" in group_batches:
                    del group_batches["mid"]
                group_batches["head_mid_mixed"] = (mixed_indices, mixed_batches)
        
        # 3) tail_to_mid 오버샘플링 옵션 (특정 에폭 이후부터 적용)
        elif self.balance_mode == "tail_to_mid" and self._cur_epoch >= self.epoch_start_balance:
            B = self.base_group_counts.get("mid", 0)
            C = self.base_group_counts.get("tail", 0)
            if "tail" in group_batches and C > 0 and B > C:
                n = B // C
                # 목표 최종 tail 배치 수 = n*C
                # 이미 C가 있으므로 추가해야 할 배치 수 = (n-1)*C (n>=1)
                add = max(0, (n - 1) * C)
                if add > 0:
                    idxs, batches = group_batches["tail"]
                    if len(idxs) > 0:
                        for _ in range(add):
                            extra = [idxs[random.randrange(len(idxs))] for __ in range(self.batch_size)]
                            if self.drop_last and len(extra) < self.batch_size:
                                continue
                            batches.append(extra)
                        group_batches["tail"] = (idxs, batches)

        # 4) 병합
        for g, (_, batches) in group_batches.items():
            all_batches.extend(batches)
        if self.shuffle: # 배치 순서 섞음
            random.shuffle(all_batches)
        for b in all_batches:
            yield b

    def __len__(self):
        # 기본 길이 계산
        group_counts = {}
        for g, idxs in self.group2indices.items():
            n_full, rem = divmod(len(idxs), self.batch_size)
            cnt = n_full
            if (not self.drop_last) and rem > 0:
                cnt += 1
            group_counts[g] = cnt
        
        # tail_alone 모드: Head와 Mid를 합쳐서 계산
        if self.balance_mode == "tail_alone":
            head_count = group_counts.get("head", 0)
            mid_count = group_counts.get("mid", 0)
            tail_count = group_counts.get("tail", 0)
            
            # Head + Mid 인덱스 총 개수로 혼합 배치 수 계산
            head_indices = len(self.group2indices.get("head", []))
            mid_indices = len(self.group2indices.get("mid", []))
            mixed_total = head_indices + mid_indices
            
            if mixed_total > 0:
                n_full, rem = divmod(mixed_total, self.batch_size)
                mixed_batches = n_full
                if (not self.drop_last) and rem > 0:
                    mixed_batches += 1
                
                # Head와 Mid 개별 카운트 대신 혼합 카운트 + Tail 카운트 반환
                return mixed_batches + tail_count
            else:
                return tail_count
            
        # tail_to_mid 오버샘플링 옵션 적용 시 길이 재계산
        elif self.balance_mode == "tail_to_mid" and self._cur_epoch >= self.epoch_start_balance:
            B = self.base_group_counts.get("mid", 0)
            C = self.base_group_counts.get("tail", 0)
            if C > 0 and B > C:
                n = B // C
                # 최종 tail 배치 수 = n*C
                group_counts["tail"] = C * n
                
        return sum(group_counts.values())


class Trainer:
    def __init__(self, cfg): # 처음 객체 생성 시 실행: trainer = Trainer(cfg) 에서 
        self.cfg = cfg
        # 디바이스 설정
        if not torch.cuda.is_available():
            self.device = torch.device("cpu")
        elif cfg.gpu is None:
            self.device = torch.device("cuda")
        else:
            torch.cuda.set_device(cfg.gpu)
            self.device = torch.device("cuda:{}".format(cfg.gpu))

        self.build_model() # 백본 모델 구축, PEFT_Model(model)
        self.build_data() # 데이터 로더 구축
        self.build_criterion() # 손실 함수 구축
        self.build_tuner() # 파인튜닝 준비 
        if not (cfg.zero_shot or cfg.test_only):
            self.build_optimizer() # 옵티마이저 구축

        device_count = torch.cuda.device_count()
        if device_count > 1 and cfg.gpu is None:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)
            # DataParallel 적용 후 다시 GPU로 이동
            self.model = self.model.to(self.device)
    
    def build_model(self):
        cfg = self.cfg
        if cfg.backbone is None:
            # cfg.backbone이 None이면 cfg.model.clip_model에서 백본 이름 추출
            # yaml 파일 내부
            # model:
            #   clip_model: "CLIP-ViT-B/16"
            # 일 경우 CLIP-ViT-B/16에서 CLIP- 접두어 제거 후 cfg.backbone에 CLIP-ViT-B/16 저장 
            clip_name = getattr(cfg.model, "clip_model", None)
            if clip_name:
                try: cfg.defrost()
                except Exception: pass
                # clip_model이 "CLIP-xxx"면 접두어 제거
                if clip_name.startswith("CLIP-"):
                    clip_name = clip_name[len("CLIP-"):]
                cfg.backbone = f"CLIP-{clip_name}"
                try: cfg.freeze()
                except Exception: pass
            else:
                raise ValueError("cfg.backbone must be set or model.clip_model provided.")
        # CLIP-, IN21K-, IN1K- 접두어로 시작할 경우 접두어 삭제
        if cfg.backbone.startswith("CLIP-"):
            backbone = cfg.backbone[5:]
            print(f"Loading CLIP (backbone: {backbone})")
            model = clip.load(backbone, device=self.device)[0]
        
        elif cfg.backbone.startswith("IN21K-"):
            backbone = cfg.backbone[6:]
            print(f"Loading IN21K pre-trained model (backbone: {backbone})")
            if backbone == "ViT-B/16":
                model = vit_base_patch16_224(pretrained=True).eval()
            elif backbone == "ViT-B/16@384px":
                model = vit_base_patch16_384(pretrained=True).eval()
            elif backbone == "ViT-L/16":
                model = vit_large_patch16_224(pretrained=True).eval()
            elif backbone == "ViT-L/16@384px":
                model = vit_large_patch16_384(pretrained=True).eval()
            else:
                raise ValueError
        
        elif cfg.backbone.startswith("IN1K-"):
            backbone = cfg.backbone[5:]
            print(f"Loading IN1K pre-trained model (backbone: {backbone})")
            if backbone == "RN50":
                model = resnet50(pretrained=True).eval()
            elif backbone == "RN101":
                model = resnet101(pretrained=True).eval()
            elif backbone == "RN152":
                model = resnet152(pretrained=True).eval()
            else:
                raise ValueError

        else:
            raise ValueError
        
        # 백본 모델에 파인튜닝 감쌈
        # Build PEFT model, ensure all newly attached tuner submodules end on target device
        self.model = PEFT_Model(model).to(self.device) # PEFT_Model의 __init__ 실행, 모델 forward시 PEFT_Model forward
        # Safety: some tuner components may be attached after base weights; enforce final placement
        self.model = self.model.to(self.device)

        prec = cfg.prec_train
        if prec == "fp16":
            self.model.half()
        elif prec in ["fp32", "amp"]:
            self.model.float()
        else:
            raise ValueError

        model_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model params: {model_params}")

    def build_data(self):
        cfg = self.cfg
        resolution = cfg.resolution
        mean = cfg.mean
        std = cfg.std

        print("Building data")

        # 기본값 보정
        if resolution is None:
            resolution = 224
            print("[warn] cfg.resolution=None → 224로 설정")
        if mean is None or std is None:
            mean = (0.48145466, 0.4578275, 0.40821073)
            std  = (0.26862954, 0.26130258, 0.27577711)
            print("[info] Normalize mean/std를 CLIP 기본값으로 설정")

        if cfg.mda:
            transform_train = transforms.Compose([
                MinimalistRandomResizedCrop(resolution, cfg.num_epochs, sched_func=cfg.mda_func, interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            transform_train = transforms.Compose([
                transforms.RandomResizedCrop(resolution, interpolation=InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

        transform_plain = transforms.Compose([
            transforms.Resize(resolution, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

        if cfg.tte:
            expand = cfg.expand if cfg.expand is not None else 24
            transform_test = transforms.Compose([
                transforms.Resize(resolution + expand, interpolation=InterpolationMode.BICUBIC),
                transforms.FiveCrop(resolution),
                transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(c) for c in crops])),
                transforms.Normalize(mean, std),
            ])
        else:
            expand = cfg.expand if cfg.expand is not None else resolution // 7
            transform_test = transforms.Compose([
                transforms.Resize(resolution + expand, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

        # 데이터셋 생성: 등록된 datasets.* 사용 또는 ImageFolder 폴백
        if getattr(cfg, "dataset", None):
            train_dataset = getattr(datasets, cfg.dataset)(cfg.root, split="train", transform=transform_train)
            test_dataset  = getattr(datasets, cfg.dataset)(cfg.root, split="val",   transform=transform_test)
            init_dataset  = getattr(datasets, cfg.dataset)(cfg.root, split="train", transform=transform_plain)
        else:
            train_root = getattr(cfg.data, "train", None)
            val_root   = getattr(cfg.data, "val", None)
            if not train_root or not val_root:
                raise ValueError("cfg.dataset 또는 cfg.data.train/val 중 하나는 반드시 설정되어야 합니다.")
            train_dataset = ImageFolder(train_root, transform=transform_train)
            test_dataset  = ImageFolder(val_root,   transform=transform_test)
            init_dataset  = ImageFolder(train_root, transform=transform_plain)

            # ImageFolder 메타 부착
            def _attach_meta(ds):
                ds.classnames = ds.classes
                ds.num_classes = len(ds.classes)
                labels = getattr(ds, "targets", None)
                if labels is None and hasattr(ds, "samples"):
                    labels = [y for (_, y) in ds.samples]
                labels = torch.as_tensor(labels, dtype=torch.long)
                ds.labels = labels
                ds.cls_num_list = torch.bincount(labels, minlength=ds.num_classes).tolist()
                return ds
            train_dataset = _attach_meta(train_dataset)
            init_dataset  = _attach_meta(init_dataset)
            # test는 학습셋 메타를 공유
            test_dataset.classnames = train_dataset.classnames
            test_dataset.num_classes = train_dataset.num_classes
            test_dataset.cls_num_list = train_dataset.cls_num_list

        self.num_classes = train_dataset.num_classes
        self.cls_num_list = train_dataset.cls_num_list
        self.classnames = train_dataset.classnames

        # ------ 그룹 정책 구성 ------
        self._build_group_policies()

        self.many_classes = (torch.tensor(self.cls_num_list) > 100).nonzero().squeeze()
        self.med_classes = ((torch.tensor(self.cls_num_list) >= 20) & (torch.tensor(self.cls_num_list) < 100)).nonzero().squeeze()
        self.few_classes = (torch.tensor(self.cls_num_list) < 20).nonzero().squeeze()

        # 초기 통계 출력: head/mid/tail 클래스 개수
        def _count_indices(x):
            try:
                return int(x.numel())
            except Exception:
                try:
                    return len(x)
                except Exception:
                    return 0
        n_head = _count_indices(self.many_classes)
        n_mid  = _count_indices(self.med_classes)
        n_tail = _count_indices(self.few_classes)
        print(f"[info] class frequency buckets: tail={n_tail} (<20), mid={n_mid} (>=20,<100), head={n_head} (>=100)")

        assert cfg.batch_size % cfg.accum_step == 0, "batch_size must be divisible by accum_step"
        micro_batch_size = cfg.batch_size // cfg.accum_step

        # 그룹 배치 사용 여부 결정
        use_group_batch = self._should_use_group_batch()
    
        if use_group_batch:
            balance_mode = self._get_group_batch_balance_mode()
            balance_start = self._get_group_batch_balance_start()
        
            if balance_mode == "tail_alone":
                print(f"[INFO] Using GroupBatchSampler: Tail 개별 배치, Head+Mid 혼합 배치")
            elif balance_mode == "none":
                print(f"[INFO] Using GroupBatchSampler: 모든 그룹 개별 배치")
            else:
                print(f"[INFO] Using GroupBatchSampler for group-based batching")
                
            if balance_mode != "none" and balance_start > 0:
                print(f"[INFO] Balance mode starts from epoch {balance_start}")
            
            batch_sampler = GroupBatchSampler(
                train_dataset.labels, self.cls_to_group,
                batch_size=micro_batch_size, shuffle=True, drop_last=False,
                balance_mode=balance_mode, epoch_start_balance=balance_start,
            )
            self.train_loader = DataLoader(train_dataset,
                batch_sampler=batch_sampler,
                num_workers=cfg.num_workers, pin_memory=True)
        else:
            print("[INFO] Using standard DataLoader with random shuffling")
            self.train_loader = DataLoader(train_dataset,
                batch_size=micro_batch_size, shuffle=True,
                num_workers=cfg.num_workers, pin_memory=True)

        self.init_loader = DataLoader(init_dataset,
            batch_size=64, shuffle=False,
            sampler=DownSampler(init_dataset.labels, n_max=100),
            num_workers=cfg.num_workers, pin_memory=True)
    
        self.test_loader = DataLoader(test_dataset,
            batch_size=64, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True)

        print("Total training points:", sum(self.cls_num_list))
        print("Class frequencies:", self.cls_num_list)

    def _should_use_group_batch(self) -> bool:
        """그룹 배치 사용 여부 결정"""
        cfg = self.cfg
    
        # 1. 명시적 설정 확인 (group_batch.enable)
        if hasattr(cfg, "group_batch") and isinstance(cfg.group_batch, dict):
            enable_value = cfg.group_batch.get("enable", False)
            # true 또는 "tail_alone"이면 그룹 배치 사용
            return enable_value is True or enable_value == "tail_alone"
    
        # 2. 단순 플래그 확인 (use_group_batch)
        if hasattr(cfg, "use_group_batch"):
            return bool(cfg.use_group_batch)
    
        # 3. 기존 로직 (자동 판단) - 기본값을 True로 설정
        try:
            if hasattr(self, 'cls_to_group'):
                uniq_groups = set(self.cls_to_group)
                has_labels = hasattr(self, 'cls_num_list') and len(self.cls_num_list) > 0
                auto_enable = len(uniq_groups) >= 2 and has_labels
                print(f"[INFO] Auto-detected group batch: {auto_enable} (groups={len(uniq_groups)}, has_labels={has_labels})")
                return auto_enable
            else:
                print("[WARN] cls_to_group not found, using standard batching")
                return False
        except Exception as e:
            print(f"[WARN] Failed to auto-detect group batch: {e}")
            return False

    def _get_group_batch_balance_mode(self) -> str:
        """그룹 배치 밸런싱 모드 반환 - enable 값으로 결정"""
        cfg = self.cfg
        
        # group_batch.enable 값으로 모드 결정
        if hasattr(cfg, "group_batch") and isinstance(cfg.group_batch, dict):
            enable_value = cfg.group_batch.get("enable", False)
            
            if enable_value is True:
                return "none"  # 모든 그룹 개별 배치 (기본 GroupBatchSampler 동작)
            elif enable_value == "tail_alone":
                return "tail_alone"  # tail만 개별, head+mid 혼합
            else:  # False
                return "mixed"  # 완전 혼합 (표준 DataLoader)
        
        # 기존 설정 폴백
        if hasattr(cfg, "group_batch_balance"):
            return str(cfg.group_batch_balance).lower()
        
        return "none"

    def _get_group_batch_balance_start(self) -> int:
        """그룹 배치 밸런싱 시작 에폭 반환"""
        cfg = self.cfg
        
        # group_batch.balance_start_epoch 우선
        if hasattr(cfg, "group_batch") and isinstance(cfg.group_batch, dict):
            start = cfg.group_batch.get("balance_start_epoch")
            if start is not None:
                return int(start)
        
        # 기존 설정 폴백
        if hasattr(cfg, "group_balance_start_epoch"):
            return int(cfg.group_balance_start_epoch)
        
        return 0





    def build_criterion(self):
        cfg = self.cfg
        cls_num_list = torch.Tensor(self.cls_num_list).to(self.device)

        if cfg.loss_type == "CE":
            self.criterion = nn.CrossEntropyLoss()
        elif cfg.loss_type == "Focal":
            self.criterion = FocalLoss()
        elif cfg.loss_type == "LDAM":
            self.criterion = LDAMLoss(cls_num_list=cls_num_list, s=cfg.classifier_scale)
        elif cfg.loss_type == "CB":
            self.criterion = ClassBalancedLoss(cls_num_list=cls_num_list)
        elif cfg.loss_type == "GRW":
            self.criterion = GeneralizedReweightLoss(cls_num_list=cls_num_list)
        elif cfg.loss_type == "BS":
            self.criterion = BalancedSoftmaxLoss(cls_num_list=cls_num_list)
        elif cfg.loss_type == "LA":
            self.criterion = LogitAdjustedLoss(cls_num_list=cls_num_list)
        elif cfg.loss_type == "LADE":
            self.criterion = LADELoss(cls_num_list=cls_num_list)
        else:
            raise ValueError
    
    def build_tuner(self):
        cfg = self.cfg
        print("Building tuner")

        if cfg.coop: # 프롬프트 다양한 위치에 삽입 가능하게
            if cfg.coop_init is None:
                ctx_len = cfg.coop_ctx_len
                cls_pos = cfg.coop_cls_pos

                if cls_pos == "front":
                    self.template = "{}" + " X" * ctx_len + "."
                    ctx_loc = list(range(-ctx_len - 1, -1))

                elif cls_pos == "middle":
                    ctx_len_left, ctx_len_right = (ctx_len // 2), (ctx_len + 1) // 2
                    self.template = "X " * ctx_len_left + "{}" + " X" * ctx_len_right + "."
                    ctx_loc = list(range(ctx_len_left)) + list(range(-ctx_len_right - 1, -1))

                elif cls_pos == "end":
                    self.template = "X " * ctx_len + "{}."
                    ctx_loc = list(range(ctx_len))
                
                else:
                    raise ValueError
                
                print("Add learnable context with template '{}'.".format(self.template))
                self.model.text_encoder.add_learnable_context(ctx_loc=ctx_loc)
            else:
                if cfg.coop_init == "photo":
                    self.template = "a photo of a {}."
                    ctx_loc = [0, 1, 2, 3, -1]
                else:
                    raise ValueError

                print("Note: Template '{}' is used to initialize the context.".format(self.template),
                      "The context length is {}, and `ctx_len` will be deprecated.".format(len(ctx_loc)))
                self.model.text_encoder.add_learnable_context(ctx_loc=ctx_loc, init_text=self.template)
        else:
            self.template = "a photo of a {}."
            print("Use template '{}' for prompt generation.".format(self.template))
        # cfg.v : vision encoder 파인튜닝 설정
        # cfg.l : language encoder 파인튜닝 설정
        for _name, _cfg in (("image_encoder", cfg.v), ("text_encoder", cfg.l)):
            if _cfg.lora:
                # lora_moe 여부 판단(impl 미정이므로 문자열로 처리)
                # lora_moe가 True이거나 lora_moe_experts, lora_moe_topk가 설정된 경우 -> True
                impl_str = getattr(_cfg, "lora_impl", "ab")
                use_moe = bool(getattr(_cfg, "lora_moe", False) or
                               getattr(_cfg, "lora_moe_experts", 0) > 0 or
                               getattr(_cfg, "lora_moe_topk", None) is not None or
                               impl_str.startswith("moe"))
                # 디버그 로그
                print(f"[build_tuner][{_name}] use_moe={use_moe} impl={impl_str}"
                       f" experts={getattr(_cfg,'lora_moe_experts',None)} top_k={getattr(_cfg,'lora_moe_topk',None)}"
                       f" svd_init={getattr(_cfg,'lora_svd_init',None)} diag_only={getattr(_cfg,'lora_svd_diag_only',None)}"
                       f" distribute={getattr(_cfg,'lora_svd_distribute','interleave')} targets={getattr(_cfg,'lora_targets',None)}")
            if not hasattr(self.model, _name):
                continue
            
            # PEFT_Model에 직접 정의하지 않더라도 getattr에 의해서 image_encoder 또는 text_encoder 에 정의된 메서드가 동적으로 호출
            _encoder = getattr(self.model, _name)
            
            def parse_layers(layers):
                n_layers = len(_encoder.blocks)
                if layers is None:
                    return list(range(n_layers))
                if isinstance(layers, int):
                    # last `layers` blocks
                    return list(range(max(0, n_layers - layers), n_layers))
                if isinstance(layers, (list, tuple)):
                    return [int(i) for i in layers]
                if isinstance(layers, str):
                    s = layers.strip().lower()
                    # all layers
                    if s == "all":
                        return list(range(n_layers))
                    # even/odd layers
                    if s in ("even", "odd"):
                        parity = 0 if s == "even" else 1
                        return [i for i in range(n_layers) if (i % 2) == parity]
                    # slice-like syntax: "start:end:step", with any part optional (e.g., "::2", "1::2", ":5", "-4:")
                    if ":" in s and all(ch in "0123456789:-+ " for ch in s):
                        parts = [p.strip() for p in s.split(":")]
                        if len(parts) in (2, 3):
                            def to_int_or_none(x):
                                return None if x == "" else int(x)
                            start = to_int_or_none(parts[0]) if len(parts) >= 1 else None
                            end = to_int_or_none(parts[1]) if len(parts) >= 2 else None
                            step = to_int_or_none(parts[2]) if len(parts) == 3 else None
                            if step is None:
                                step = 1
                            # Python slice semantics using a concrete list then slicing
                            seq = list(range(n_layers))
                            sl = slice(start, end, step)
                            out = seq[sl]
                            return list(out)
                    # range(...) syntax similar to Python range, clipped to [0, n_layers)
                    if s.startswith("range(") and s.endswith(")"):
                        inner = s[len("range("):-1]
                        nums = [int(x.strip()) for x in inner.split(",") if x.strip() != ""]
                        if len(nums) == 1:
                            it = range(0, nums[0])
                        elif len(nums) == 2:
                            it = range(nums[0], nums[1])
                        elif len(nums) == 3:
                            it = range(nums[0], nums[1], nums[2])
                        else:
                            raise ValueError(f"range() expects 1-3 integers, got: {inner}")
                        return [i for i in it if 0 <= i < n_layers]
                    # fallback: comma-separated integers
                    try:
                        return [int(x) for x in s.split(",") if x.strip() != ""]
                    except Exception:
                        pass
                raise ValueError(f"Invalid layers spec: {layers}")
            
            if _cfg.fft: # full fine-tuning
                layers = parse_layers(_cfg.fft_layers)
                print("Fine-tune all parameters in layers {}.".format(layers))
                _encoder.unfreeze_params(layers=layers)

            if _cfg.bitfit: # bias 파라미터만 튜닝
                layers = parse_layers(_cfg.bitfit_layers)
                print("Fine-tune bias parameters in layers {}.".format(layers))
                _encoder.unfreeze_bias(layers=layers)

            if _cfg.pt: # pt: True \n pt_layers: (적용할 리스트) \n pt_len: (프롬프트 길이) 와 같이 설정할 시 프롬프트 파인튜닝
                # 프롬프트 길이를 설정하고, 해당 레이어에 학습 가능한 프롬프트를 추가
                layers = parse_layers(_cfg.pt_layers)
                prompt_len = _cfg.pt_len or 2 ** max(0, int(math.log2(self.num_classes / (len(layers)))))
                print("Add learnable prompt with length {} to layers {}.".format(prompt_len, layers))
                # PEFT_Model에는 add_learnable_prompt 메서드가 직접 정의되지 않았는데, getattr를 사용하여 동적으로 호출
                getattr(_encoder, "add_learnable_prompt", lambda layers, prompt_len: None)(layers=layers, prompt_len=prompt_len)

            # 통합: lora 설정에 MoE 관련 키가 있으면 자동으로 MoE 경로 사용
            if _cfg.lora:
                # lora_layers: 튜닝할 레이어 인덱스 리스트
                layers = parse_layers(_cfg.lora_layers) 
                bottle_dim = _cfg.lora_dim or 8
                svd_init = getattr(_cfg, "lora_svd_init", False)
                svd_scale = getattr(_cfg, "lora_svd_scale", 1e-3)
                svd_diag_only = getattr(_cfg, "lora_svd_diag_only", False)
                impl = getattr(_cfg, "lora_impl", "ab")
                use_moe = bool(getattr(_cfg, "lora_moe", False) or
                               getattr(_cfg, "lora_moe_experts", 0) > 0 or
                               getattr(_cfg, "lora_moe_topk", None) is not None or
                               impl.startswith("moe"))
                targets = tuple(getattr(_cfg, "lora_targets", ("q","v")))
                # same_lora는 v: 블록에 둘 수도 있고, 전역(cfg.same_lora)에 둘 수도 있게 지원
                same_lora = getattr(_cfg, "same_lora", getattr(self.cfg, "same_lora", False))
                # Dropout 설정 추가
                lora_dropout = getattr(_cfg, "lora_dropout", 0.0)
                # Jitter for SVD diagonal init (prefer per-branch key, fallback to global or default)
                diag_jitter_std = (
                    getattr(_cfg, "lora_svd_diag_jitter", None)
                    if hasattr(_cfg, "lora_svd_diag_jitter") else None
                )
                if diag_jitter_std is None:
                    diag_jitter_std = getattr(self.cfg, "diag_jitter_std", 1e-4)
                svd_distribute = getattr(_cfg, "lora_svd_distribute", "interleave")  # ← 추가
                # LoRA alpha 설정 추가
                lora_alpha = getattr(_cfg, "lora_alpha", 1.0)

                if use_moe:
                    num_experts = getattr(_cfg, "lora_moe_experts", 4)
                    top_k = getattr(_cfg, "lora_moe_topk", None)
                    moe_impl = "svd" if impl in ("moe_svd", "svd") else "ab"
                    svd_noise_std = getattr(_cfg, "lora_svd_noise_std", 0.01)
                    expert_alphas = getattr(_cfg, "lora_moe_alphas", None)
                    expert_rs = getattr(_cfg, "lora_moe_ranks", None)
                    # If expert ranks are provided, set expert count to its length
                    try:
                        if isinstance(expert_rs, (list, tuple)) and len(expert_rs) > 0:
                            num_experts = int(len(expert_rs))
                    except Exception:
                        pass
                    # Clamp top_k to [0, num_experts]
                    try:
                        if top_k is not None:
                            top_k = int(top_k)
                            if top_k > num_experts:
                                top_k = num_experts
                            if top_k < 0:
                                top_k = 0
                    except Exception:
                        pass
                    # same_lora 특이값 선택 옵션(연속 top-r 대신 stride 간격 선택)
                    same_pick_stride = getattr(_cfg, "same_pick_stride", 1)
                    same_pick_offset = getattr(_cfg, "same_pick_offset", 0)
                    same_pick_wrap = getattr(_cfg, "same_pick_wrap", True)
                    subtract_strategy = getattr(_cfg, "subtract_strategy", getattr(self.cfg, "subtract_strategy", "mean"))
                    # Router options
                    router_type = getattr(_cfg, "lora_router_type", "linear")
                    router_scale = getattr(_cfg, "lora_router_scale", 1.0)
                    router_learn_scale = getattr(_cfg, "lora_router_learn_scale", False)
                    router_rank = getattr(_cfg, "lora_router_rank", None)
                    router_alpha = getattr(_cfg, "lora_router_alpha", 1.0)
                    router_bias = getattr(_cfg, "lora_router_bias", True)

                    print(f"Add LoRA-MoE impl={moe_impl} (experts={num_experts}, top_k={top_k}, "
                          f"svd_init={svd_init}, svd_scale={svd_scale}, diag_only={svd_diag_only}, targets={targets}, "
                          f"same_lora={same_lora}, diag_jitter_std={diag_jitter_std}, stride={same_pick_stride}, offset={same_pick_offset}, wrap={same_pick_wrap}, subtract={subtract_strategy}, expert_alphas={expert_alphas}, expert_ranks={expert_rs}, "
                          f"router={{type:{router_type}, rank:{router_rank}, alpha:{router_alpha}, scale:{router_scale}, learn_scale:{router_learn_scale}, bias:{router_bias}}}) "
                          f"with bottle_dim {bottle_dim} to layers {layers}")
                    # Attach router args explicitly
                    _encoder.add_lora_moe(
                        layers=layers, bottle_dim=bottle_dim,
                        num_experts=num_experts, top_k=top_k,
                        svd_init=svd_init, svd_scale=svd_scale,
                        impl=moe_impl, svd_diag_only=svd_diag_only,
                        svd_noise_std=svd_noise_std, targets=targets,
                        same_lora=same_lora, diag_jitter_std=diag_jitter_std,
                        svd_distribute=svd_distribute,
                        same_pick_stride=same_pick_stride,
                        same_pick_offset=same_pick_offset,
                        same_pick_wrap=same_pick_wrap,
                        expert_alphas=expert_alphas,
                        expert_rs=expert_rs,
                        subtract_strategy=subtract_strategy,
                        dropout=lora_dropout,  # 드롭아웃 추가
                        router_type=router_type,
                        router_scale=router_scale,
                        router_learn_scale=router_learn_scale,
                        router_rank=router_rank,
                        router_alpha=router_alpha,
                        router_bias=router_bias,
                    )
                else:
                    print(f"Add LoRA impl={impl} (svd_init={svd_init}, svd_scale={svd_scale}, "
                          f"diag_only={svd_diag_only}, targets={targets}, dropout={lora_dropout}, alpha={lora_alpha}) with bottle_dim {bottle_dim} to layers {layers}")
                    # Optional: subtract low-rank init from base for SVD-LoRA (single) controlled by config
                    subtract_base = bool(getattr(_cfg, "lora_svd_subtract_base", False))
                    subtract_with_alpha = bool(getattr(_cfg, "lora_svd_subtract_with_alpha", False))
                    _encoder.add_lora(
                        layers=layers,
                        bottle_dim=bottle_dim,
                        svd_init=svd_init,
                        svd_scale=svd_scale,
                        impl=impl,
                        svd_diag_only=svd_diag_only,
                        targets=targets,
                        dropout=lora_dropout,
                        alpha=lora_alpha,
                        subtract_base=subtract_base,
                        subtract_with_alpha=subtract_with_alpha,
                    )
            # ↓↓↓ 중복된 별도 MoE 블록은 제거하세요 (같은 걸 두 번 추가되는 문제 방지)
            # if getattr(_cfg, "lora_moe", False):
            #     layers = parse_layers(_cfg.lora_layers)
            #     bottle_dim = _cfg.lora_dim or 4
            #     num_experts = getattr(_cfg, "lora_moe_experts", 4) # expert
            #     top_k = getattr(_cfg, "lora_moe_topk", None) # top_k 설정
            #     svd_init = getattr(_cfg, "lora_svd_init", False)
            #     svd_scale = getattr(_cfg, "lora_svd_scale", 1e-3)
            #     print(f"Add LoRA-MoE (experts={num_experts}, top_k={top_k}, svd_init={svd_init}, svd_scale={svd_scale}) "
            #           f"with bottle_dim {bottle_dim} to layers {layers}")
            #     _encoder.add_lora_moe(layers=layers, bottle_dim=bottle_dim,
            #                           num_experts=num_experts, top_k=top_k,
            #                           svd_init=svd_init, svd_scale=svd_scale)
            
            if _cfg.adapter:
                layers = parse_layers(_cfg.adapter_layers)
                bottle_dim = _cfg.adapter_dim or 2 ** max(0, int(math.log2(self.num_classes / (len(layers) * 2))))
                print("Add Adapter with bottle dimension {} to layers {}.".format(bottle_dim, layers))
                _encoder.add_adapter(layers=layers, bottle_dim=bottle_dim)
            
            if _cfg.adaptformer:
                layers = parse_layers(_cfg.adaptformer_layers)
                bottle_dim = _cfg.adaptformer_dim or 2 ** max(0, int(math.log2(self.num_classes / (len(layers) * 2))))
                print("Add AdaptFormer with bottle dimension {} to layers {}.".format(bottle_dim, layers))
                _encoder.add_adaptformer(layers=layers, bottle_dim=bottle_dim)
            
            if _cfg.ssf: # 기존 CLIP 가중치에 scaling factor 추가
                layers = parse_layers(_cfg.ssf_layers)
                print("Add SSF to layers {}.".format(layers))
                _encoder.add_ssf(layers=layers)

        # 해당 부분은 기존 모델에서 어떤 파라미터를 랜덤으로 몇퍼센트 튜닝을 할것인지 정하는 부분 
            if _cfg.aft: # Arbitrary Lightweight FT 약자
                layers = parse_layers(_cfg.aft_layers)
                loc = _cfg.aft_loc
                seed = _cfg.aft_seed
                if _cfg.aft_ratio is not None:
                    ratio = float(_cfg.aft_ratio)
                elif loc == "attn":
                    ratio = self.num_classes / (len(layers) * (_encoder.embed_dim * 4 + 4))
                elif loc == "mlp":
                    ratio = self.num_classes / (len(layers) * (_encoder.embed_dim * 8 + 5))
                elif loc == "all": # Attention 내의 attn, mlp 의 일정 비율로 스케일링 팩터 (SSF) 생성
                    ratio = self.num_classes / (len(layers) * (_encoder.embed_dim * 12 + 9))
                else:
                    raise ValueError
                # 튜너에 등록된 일부 파라미터만 일정 비율로 학습한다.
                # PEFT_Transformer.add_aft 호출되어 각 블록에 aft 추가
                print("Fine-tune a random part of parameters in {} layers {}".format(loc, layers))
                _encoder.add_aft(layers=layers, ratio=ratio, loc=loc, seed=seed)
                
        if cfg.proj_tuning:
            print("Fine-tune the projections of both branches.")
            self.model.unfreeze_image_proj()
            self.model.unfreeze_text_proj()
        
        if cfg.clip_adapter:
            bottle_dim = cfg.clip_adapter_dim
            print("Add CLIP-Adapter with bottle dimension {}.".format(bottle_dim))
            self.model.add_clip_adapter(bottle_dim=bottle_dim)

        if cfg.classifier:
            print("Add classifier on top of the vision model.")
            self.model.add_classifier(cfg.classifier, self.num_classes, scale=cfg.classifier_scale)

            if not (cfg.zero_shot or cfg.test_only) and cfg.classifier_init is not None:
                classifier_init = cfg.classifier_init
                
                if classifier_init == "semantic":
                    print("Using semantic-aware initialization.")
                    with torch.no_grad():
                        class_features = self.compute_class_features(self.generate_class_prompts())
                    self.model.init_classifier_weight(class_features, feature_modality="text")

                elif classifier_init == "class_mean":
                    print("Using class mean feature for initialization.")
                    with torch.no_grad():
                        train_features, train_labels = self.compute_train_features()
                    # compute class means
                    sorted_index = train_labels.argsort()
                    train_features = train_features[sorted_index]
                    train_labels = train_labels[sorted_index]
                    _, label_counts = torch.unique(train_labels, return_counts=True)
                    class_means = torch.stack([x.mean(dim=0) for x in torch.split(train_features, label_counts.tolist())])
                    # initialize classifier
                    self.model.init_classifier_weight(class_means, feature_modality="image")

                elif classifier_init == "linear_probing":
                    print("Using linear probing for initialization.")
                    with torch.no_grad():
                        train_features, train_labels = self.compute_train_features()
                    # compute classifier weights
                    clf = LogisticRegression(solver="lbfgs", max_iter=100, penalty="l2", class_weight="balanced")
                    clf.fit(train_features.cpu(), train_labels.cpu())
                    class_weights = torch.from_numpy(clf.coef_).to(train_features.dtype).to(self.device)
                    class_weights = F.normalize(class_weights, dim=-1)
                    # initialize classifier
                    self.model.init_classifier_weight(class_weights, feature_modality="image")

                else:
                    raise ValueError
                
                torch.cuda.empty_cache()

       
        # tuner 핸들 연결(LoRA 장착 후 즉시)
    
        model_ref = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        self.tuner = getattr(model_ref, "tuner", None) # PEFT_Model의 tuner 속성
        # tuner가 None이면 image_encoder 내부에서 LoRA 모듈을 수집
        if self.tuner is None and hasattr(model_ref, "image_encoder"):
            loras = [m.lora for m in model_ref.image_encoder.modules() if hasattr(m, "lora")]
            if loras:
                self.tuner = nn.ModuleList(loras)
        if self.tuner is None:
            raise RuntimeError("tuner 모듈을 찾지 못했습니다. add_lora_moe가 정상 적용됐는지 확인하세요.")

    
    def build_optimizer(self):
        cfg = self.cfg

        print("Turning off gradients in the model.")
        for p in self.model.parameters():
            p.requires_grad_(False)

        print("Turning on gradients in the tuner.")
        for p in self.tuner.parameters():
            p.requires_grad_(True)

        # LoRA/Router 파라미터 수집(튜너에 들어간 classifier는 제외)
        lora_params = []
        router_params = []
        for n, p in self.tuner.named_parameters():
            if n.startswith("classifier."):
                continue
            if ".router." in n:
                router_params.append(p)
            else:
                lora_params.append(p)

        lr_lora = getattr(cfg, "lr_lora", None) or cfg.lr
        wd_lora = getattr(cfg, "wd_lora", 0.0)
        wd_router = getattr(cfg, "router_weight_decay", None)
        if wd_router is None:
            wd_router = wd_lora

        param_groups = []
        if lora_params:
            param_groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": wd_lora})
        if router_params:
            param_groups.append({"params": router_params, "lr": lr_lora, "weight_decay": wd_router})

        # 분류기 파라미터 그룹(옵션, tuner에 등록된 것을 우선 사용)
        clf_params = []
        if getattr(cfg, "classifier_train", False):
            if hasattr(self.tuner, "classifier"):
                for p in self.tuner.classifier.parameters():
                    p.requires_grad_(True)
                clf_params = list(self.tuner.classifier.parameters())
            else:
                # 폴백: 모델 경로에서 탐색
                model_ref = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
                if hasattr(model_ref, "classifier"):
                    for p in model_ref.classifier.parameters():
                        p.requires_grad_(True)
                    clf_params = list(model_ref.classifier.parameters())
                elif hasattr(model_ref, "image_encoder") and hasattr(model_ref.image_encoder, "classifier"):
                    for p in model_ref.image_encoder.classifier.parameters():
                        p.requires_grad_(True)
                    clf_params = list(model_ref.image_encoder.classifier.parameters())
            if clf_params:
                lr_cls = getattr(cfg, "lr_cls", None) or getattr(cfg, "classifier_lr", None) or cfg.lr
                wd_cls = getattr(cfg, "wd_cls", 0.0)
                param_groups.append({"params": clf_params, "lr": lr_cls, "weight_decay": wd_cls})
                n_cls_params = sum(p.numel() for p in clf_params)
                print(f"[info] classifier will be trained (n_params={n_cls_params}, lr={lr_cls}, weight_decay={wd_cls})")
            else:
                print("[warn] classifier 파라미터를 찾지 못했습니다. add_classifier 연결을 확인하세요.")
        else:
            print("[info] classifier_train=False: 분류기 파라미터는 학습하지 않습니다.")

        # Optimizer/Scheduler/Scaler
        self.optim = torch.optim.AdamW(param_groups)
        self.optim.zero_grad()
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim, cfg.num_epochs)
        self.scaler = GradScaler(enabled=(cfg.prec_train == "amp" and torch.cuda.is_available()))

        # 동결 상태 점검(임포트 시점이 아닌, 세팅 완료 후에 호출)
        debug_check_base_trainable(self.model)

    def generate_class_prompts(self):
        prompts = [self.template.format(name.replace("_", " ")) for name in self.classnames]
        prompts = clip.tokenize(prompts)  # [n_cls, seq_len]
        prompts = prompts.to(self.device)
        return prompts

    def compute_class_features(self, prompts):
        if len(prompts) <= 1000:
            class_features = self.model.text_encoder(prompts)
        else:
            # CUDA out of memory
            prompt_splits = torch.split(prompts, 1000)
            class_features = torch.cat([self.model.text_encoder(x) for x in prompt_splits])
        return class_features
    
    def compute_train_features(self):
        all_features = torch.Tensor([]).to(self.device)
        all_labels = torch.Tensor([]).to(self.device)

        print("Computing training features.")
        for image, label in tqdm(self.init_loader, ascii=True):
            image = image.to(self.device)
            label = label.to(self.device)

            feature = self.model(image, return_feature=True)

            all_features = torch.cat([all_features, feature])
            all_labels = torch.cat([all_labels, label])

        return all_features, all_labels
        # sorted_index = all_labels.argsort()
        # all_features = all_features[sorted_index]
        # all_labels = all_labels[sorted_index]
        # _, label_counts = torch.unique(all_labels, return_counts=True)
        # class_means = torch.stack([x.mean(dim=0) for x in torch.split(all_features, label_counts.tolist())])
        # return class_means

    def train(self):
        cfg = self.cfg

        # Initialize tensorboard summary writer
        # writer_dir = os.path.join(cfg.output_dir, "tensorboard")
        # os.makedirs(writer_dir, exist_ok=True)
        # print(f"Initialize tensorboard (log_dir={writer_dir})")
        # tb_writer = SummaryWriter(log_dir=writer_dir)
        
        # Initialize wandb model watching for weights/gradients logging
        wandb_enabled = getattr(cfg, "wandb_enabled", True)
        wandb_watch_freq = getattr(cfg, "wandb_watch_freq", 5)  # Every N epochs
        if wandb_enabled and wandb.run is not None:
            # Watch the tuner parameters (LoRA weights) for gradient/weight logging
            wandb.watch(self.tuner, log="all", log_freq=wandb_watch_freq * len(self.train_loader))
            print(f"[info] Wandb watching model - logging weights/gradients every {wandb_watch_freq} epochs")
            
            # Count and log trainable parameters to wandb config
            n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"Model trainable parameters: {n_params:,}")
            wandb.config.update({"trainable_params": n_params}, allow_val_change=True)
        
        # Initialize average meters
        batch_time = AverageMeter()          # 한 배치당 평균 시간
        loss_meter = AverageMeter(ema=True)  # 손실값 평균
        acc_meter = AverageMeter(ema=True)   # 정확도 평균 
        cls_meters = [AverageMeter(ema=True) for _ in range(self.num_classes)] # 클래스별 정확도 평균

        if cfg.classifier:
            model_args = {"use_classifier": True}
        else:
            print("Generating class prompts.")
            text = self.generate_class_prompts()
            model_args = {"text": text, "is_text_feature": False}
        
        print("Start training")
        # Record the starting time (for computing the elapsed time)
        time_start = time.time()

        # 학습 시작 시 그룹별 배치 수 출력 (오버샘플링 적용 전 기준)
        try:
            bs = getattr(self.train_loader, "batch_sampler", None)
            base_counts = getattr(bs, "base_group_counts", None)
            if isinstance(base_counts, dict):
                A = int(base_counts.get("head", 0))
                B = int(base_counts.get("mid", 0))
                C = int(base_counts.get("tail", 0))
                print(f"Head 배치수 : {A}, mid 배치수: {B}, Tail 배치 수: {C}")
        except Exception:
            pass

        # Validation history for plotting at the end
        val_hist = {
            "acc": [],
            "mean": [],
            "many": [],  # head
            "med": [],   # mid
            "few": [],   # tail
        }
        # Expose for later use (e.g., in test()) so the final saved
        # figure can reuse the epoch-wise curve style.
        self.val_hist = val_hist

        num_epochs = cfg.num_epochs
        for epoch_idx in range(num_epochs):
            self.tuner.train()
            # Oversampling on/off per epoch
            try:
                bs = getattr(self.train_loader, "batch_sampler", None)
                if hasattr(bs, "set_epoch"):
                    bs.set_epoch(epoch_idx)
            except Exception:
                pass

            # Optionally stop classifier training after a certain epoch (0-based)
            try:
                freeze_after = getattr(cfg, "classifier_freeze_after", None)
                # 음수면 동결 비활성화, 0 이상일 때 해당 에폭부터 동결
                if freeze_after is not None and int(freeze_after) >= 0 and int(epoch_idx) >= int(freeze_after):
                    if not getattr(self, "_classifier_frozen", False):
                        self._set_classifier_trainable(False)
                        self._classifier_frozen = True
                else:
                    # Re-enable if previously frozen and we're before threshold (e.g., resuming with different cfg)
                    if getattr(self, "_classifier_frozen", False):
                        self._set_classifier_trainable(True)
                        self._classifier_frozen = False
            except Exception:
                pass
            end = time.time()

            num_batches = len(self.train_loader)
            # 단일 그룹 누적창을 보장: 그룹이 바뀌면 즉시 플러시(step)하고 리셋
            prev_group = None
            accum_k = 0

            for batch_idx, (image, label) in enumerate(self.train_loader):
                image = image.to(self.device)
                label = label.to(self.device)

                # GroupBatchSampler 사용 여부 확인
                using_group_batch = (
                    hasattr(self.train_loader, 'batch_sampler') and 
                    isinstance(getattr(self.train_loader, 'batch_sampler', None), GroupBatchSampler)
                )

                # 현재 배치의 그룹 파악
                with torch.no_grad():
                    groups_in_batch = { self.cls_to_group[int(y.item())] for y in label.view(-1) }

                # GroupBatchSampler 사용 시 그룹 처리
                if using_group_batch:
                    # tail_alone 모드에서는 Head+Mid 혼합 배치 허용
                    balance_mode = self._get_group_batch_balance_mode()
                    if balance_mode == "tail_alone" and groups_in_batch == {"head", "mid"}:
                        cur_group = "head_mid_mixed"  # 혼합 그룹으로 처리
                    elif len(groups_in_batch) == 1:
                        cur_group = next(iter(groups_in_batch))
                    else:
                        # 예상치 못한 혼합 그룹
                        assert False, f"예상치 못한 그룹 혼합: {groups_in_batch} (balance_mode={balance_mode})"
                else:
                    # 표준 DataLoader 사용 시: 혼합 그룹을 더미 그룹으로 처리
                    cur_group = "__mixed__"
                
                cur_allowed = set(self.group_allowed_parts.get(cur_group, set()))

                # 누적창 도중 그룹이 바뀌면 조기 step (GroupBatchSampler 사용 시에만)
                if using_group_batch and prev_group is not None and cur_group != prev_group and accum_k > 0:
                    # 그룹 변경 감지: 즉시 step하여 누적창 마감
                    try:
                        gc = float(getattr(cfg, "grad_clip", 0.0) or 0.0)
                    except Exception:
                        gc = 0.0
                    if cfg.prec_train == "amp":
                        if gc > 0.0:
                            try:
                                self.scaler.unscale_(self.optim)
                                torch.nn.utils.clip_grad_norm_(self.tuner.parameters(), max_norm=gc)
                            except Exception:
                                pass
                        self.scaler.step(self.optim)
                        self.scaler.update()
                    else:
                        if gc > 0.0:
                            try:
                                torch.nn.utils.clip_grad_norm_(self.tuner.parameters(), max_norm=gc)
                            except Exception:
                                pass
                        self.optim.step()
                    self.optim.zero_grad(set_to_none=True)
                    accum_k = 0

                # 그룹 정보 업데이트
                prev_group = cur_group

                # Forward/Backward
                if cfg.prec_train == "amp":
                    with torch.autocast(device_type="cuda"):
                        logit = self.model(image=image, **model_args)
                        loss = self.criterion(logit, label)
                        aux_w = float(getattr(cfg, "router_aux_weight", 0.0) or 0.0)
                        if aux_w > 0:
                            aux_loss = self._compute_router_aux_loss(label)
                            loss = loss + aux_w * aux_loss
                        # Add orthogonal auxiliary loss
                        ortho_gamma = float(getattr(cfg.v, "lora_orthogonal_gamma", 0.0) or 0.0)
                        if ortho_gamma > 0:
                            ortho_loss = self._compute_orthogonal_aux_loss()
                            loss = loss + ortho_gamma * ortho_loss
                    self.scaler.scale(loss / cfg.accum_step).backward()
                    # 배치별 즉시 마스킹: 현재 배치 기준 비허용 파트 grad=0
                    self._mask_grads_for_group(cur_allowed)
                        
                else:
                    logit = self.model(image=image, **model_args)
                    loss = self.criterion(logit, label)
                    aux_w = float(getattr(cfg, "router_aux_weight", 0.0) or 0.0)
                    if aux_w > 0:
                        aux_loss = self._compute_router_aux_loss(label)
                        loss = loss + aux_w * aux_loss
                    # Add orthogonal auxiliary loss
                    ortho_gamma = float(getattr(cfg.v, "lora_orthogonal_gamma", 0.0) or 0.0)
                    if ortho_gamma > 0:
                        ortho_loss = self._compute_orthogonal_aux_loss()
                        loss = loss + ortho_gamma * ortho_loss
                    (loss / cfg.accum_step).backward()
                    self._mask_grads_for_group(cur_allowed)

                # Debug gradient norms right after masking (only at print frequency)
                if (batch_idx + 1) % cfg.print_freq == 0 or len(self.train_loader) < cfg.print_freq:
                    self._debug_grad_norms(cur_group)

                accum_k += 1

                # 누적창 종료 조건: accum_step 도달 또는 마지막 배치
                if (accum_k % cfg.accum_step == 0) or (batch_idx + 1 == num_batches):
                    # 배치별 즉시 마스킹을 이미 했으므로, 여기서는 step만 수행
                    try:
                        gc = float(getattr(cfg, "grad_clip", 0.0) or 0.0)
                    except Exception:
                        gc = 0.0
                    if cfg.prec_train == "amp":
                        if gc > 0.0:
                            try:
                                self.scaler.unscale_(self.optim)
                                torch.nn.utils.clip_grad_norm_(self.tuner.parameters(), max_norm=gc)
                            except Exception:
                                pass
                        self.scaler.step(self.optim)
                        self.scaler.update()
                    else:
                        if gc > 0.0:
                            try:
                                torch.nn.utils.clip_grad_norm_(self.tuner.parameters(), max_norm=gc)
                            except Exception:
                                pass
                        self.optim.step()
                    self.optim.zero_grad(set_to_none=True)
                    accum_k = 0

                with torch.no_grad():
                    pred = logit.argmax(dim=1)
                    correct = pred.eq(label)
                    acc = correct.float().mean().mul_(100.0)
                
                current_lr = self.optim.param_groups[0]["lr"] # 현재 학습률을 가져옴
                loss_meter.update(loss.item())                # 현재 배치 loss
                acc_meter.update(acc.item())                  # 현재 배치 정확도
                batch_time.update(time.time() - end)          # 한 배치에서 처리시간

                for _c, _y in zip(correct, label):
                    cls_meters[_y].update(_c.float().mul_(100.0).item(), n=1) # 클래스별 정확도 업데이트
                cls_accs = [cls_meters[i].avg for i in range(self.num_classes)]

                mean_acc = torch.mean(torch.Tensor(cls_accs))                    # 전체 클래스 평균
                many_acc = torch.mean(torch.Tensor(cls_accs)[self.many_classes]) # 샘플 수가 많은 클래스 평균 정확도
                med_acc = torch.mean(torch.Tensor(cls_accs)[self.med_classes])   # 샘플 수가 중간 클래스 평균 정확도
                few_acc = torch.mean(torch.Tensor(cls_accs)[self.few_classes])   # 샘플 수가 적은 클래스 평균 정확도

                meet_freq = (batch_idx + 1) % cfg.print_freq == 0 # 현재 배치가 출력 주기에 해당하는지 여부
                only_few_batches = num_batches < cfg.print_freq
                if meet_freq or only_few_batches:
                    nb_remain = 0
                    nb_remain += num_batches - batch_idx - 1
                    nb_remain += (
                        num_epochs - epoch_idx - 1
                    ) * num_batches
                    eta_seconds = batch_time.avg * nb_remain
                    eta = str(datetime.timedelta(seconds=int(eta_seconds)))
                    
                    # Build logging info split across two lines
                    line1 = []
                    line1 += [f"epoch [{epoch_idx + 1}/{num_epochs}]"]
                    line1 += [f"batch [{batch_idx + 1}/{num_batches}]"]
                    line1 += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                    line1 += [f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})"]
                    line1 += [f"acc {acc_meter.val:.2f} ({acc_meter.avg:.2f})"]

                    line2 = []
                    line2 += [
                        f"(mean {mean_acc:.2f} many {many_acc:.2f} med {med_acc:.2f} few {few_acc:.2f})"
                    ]
                    line2 += [f"lr {current_lr:.4e}"]
                    line2 += [f"eta {eta}"]

                    # Log MoE expert-group activation ratios (tail vs head), only when LoRA-MoE is active
                    moe_stats = self._collect_moe_activation_stats()
                    if moe_stats is not None:
                        tm = moe_stats.get("tail_mass", None)
                        ts = moe_stats.get("tail_sel", None)
                        if tm is not None and ts is not None:
                            line2 += [f"moe(tail_mass {tm:.3f} tail_sel {ts:.3f})"]

                    print(" ".join(line1))
                    print(" ".join(line2))
                    sys.stdout.flush()

                    # 그룹 정보 출력 (이미 위에서 계산된 using_group_batch 사용)
                    if using_group_batch:
                        # GroupBatchSampler 사용 시에만 단일 그룹 검증
                        if len(groups_in_batch) > 1:
                            print(f"[warn] Mixed groups in GroupBatchSampler at epoch={epoch_idx} batch={batch_idx}: {sorted(list(groups_in_batch))}")
                            print("")
                        else:
                            print(f"[chk] GroupBatch epoch={epoch_idx} batch={batch_idx} groups_in_batch={sorted(list(groups_in_batch))} → {cur_group}")
                            print("")
                    else:
                        # 표준 DataLoader 사용 시 - 혼합 그룹이 정상
                        print(f"[chk] StandardBatch epoch={epoch_idx} batch={batch_idx} groups_in_batch={sorted(list(groups_in_batch))} → {cur_group}")
                        print("")

                iter_idx = epoch_idx * num_batches + batch_idx
                # tb_writer.add_scalar("train/lr", current_lr, iter_idx)
                # tb_writer.add_scalar("train/loss.val", loss_meter.val, iter_idx)
                # tb_writer.add_scalar("train/loss.avg", loss_meter.avg, iter_idx)
                # tb_writer.add_scalar("train/acc.val", acc_meter.val, iter_idx)
                # tb_writer.add_scalar("train/acc.avg", acc_meter.avg, iter_idx)
                # tb_writer.add_scalar("train/mean_acc", mean_acc, iter_idx)
                # tb_writer.add_scalar("train/many_acc", many_acc, iter_idx)
                # tb_writer.add_scalar("train/med_acc", med_acc, iter_idx)
                # tb_writer.add_scalar("train/few_acc", few_acc, iter_idx)

                # TensorBoard: MoE activation ratios if available
                moe_stats = self._collect_moe_activation_stats()
                # if moe_stats is not None:
                #     if "tail_mass" in moe_stats:
                #         tb_writer.add_scalar("train/moe_tail_mass", moe_stats["tail_mass"], iter_idx)
                #     if "head_mass" in moe_stats:
                #         tb_writer.add_scalar("train/moe_head_mass", moe_stats["head_mass"], iter_idx)
                #     if "tail_sel" in moe_stats:
                #         tb_writer.add_scalar("train/moe_tail_sel", moe_stats["tail_sel"], iter_idx)
                #     if "head_sel" in moe_stats:
                #         tb_writer.add_scalar("train/moe_head_sel", moe_stats["head_sel"], iter_idx)

                # Wandb: Log training metrics with safe conversion
                if wandb_enabled and wandb.run is not None:
                    # Safe conversion to avoid half precision issues
                    def safe_item(tensor_or_val):
                        try:
                            if hasattr(tensor_or_val, 'item'):
                                val = float(tensor_or_val.item())
                            else:
                                val = float(tensor_or_val)
                            return val if torch.isfinite(torch.tensor(val)) else 0.0
                        except:
                            return 0.0
                    
                    wandb_log_dict = {
                        "train/lr": safe_item(current_lr),
                        "train/loss": safe_item(loss_meter.val),
                        "train/loss_avg": safe_item(loss_meter.avg),
                        "train/acc": safe_item(acc_meter.val),
                        "train/acc_avg": safe_item(acc_meter.avg),
                        "train/mean_acc": safe_item(mean_acc),
                        "train/many_acc": safe_item(many_acc),
                        "train/med_acc": safe_item(med_acc),
                        "train/few_acc": safe_item(few_acc),
                        "step": iter_idx
                    }
                    
                    # Add MoE stats to wandb if available
                    if moe_stats is not None:
                        for key, value in moe_stats.items():
                            wandb_log_dict[f"train/moe_{key}"] = value
                    
                    wandb.log(wandb_log_dict)

                end = time.time()
            
            self.sched.step()
            for t in self.train_loader.dataset.transform.transforms:
                if isinstance(t, MinimalistRandomResizedCrop):
                    t.step()
            # torch.cuda.empty_cache()

            # Optional: save checkpoint every cfg.save_every epochs
            try:
                save_every = int(getattr(self.cfg, "save_every", 0) or 0)
            except Exception:
                save_every = 0
            if save_every > 0 and ((epoch_idx + 1) % save_every == 0):
                fname = f"checkpoint_epoch{epoch_idx + 1:03d}.pth.tar"
                self.save_model(self.cfg.output_dir, filename=fname)

            # Log weights/gradients to wandb (optional, every N epochs)
            if wandb_enabled and wandb.run is not None:
                wandb_log_weights_freq = getattr(cfg, "wandb_log_weights_freq", 5)  # Every N epochs
                if (epoch_idx + 1) % wandb_log_weights_freq == 0:
                    self._log_weights_to_wandb(epoch_idx)

            # Run validation at epoch end (on val split) based on frequency settings
            val_freq = getattr(cfg, "val_freq", 1)  # Default: every epoch
            val_start_epoch = getattr(cfg, "val_start_epoch", 1)  # Default: start from epoch 1
            current_epoch = epoch_idx + 1
            
            should_validate = (
                current_epoch >= val_start_epoch and 
                (current_epoch - val_start_epoch) % val_freq == 0
            ) or (current_epoch == cfg.num_epochs)  # Always validate on last epoch
            
            if should_validate:
                try:
                    vm = self._validate_epoch(epoch_idx, None)  # tb_writer is disabled
                    if isinstance(vm, dict):
                        # accumulate for figure
                        val_hist["acc"].append(vm.get("acc", 0.0))
                        val_hist["mean"].append(vm.get("mean_acc", 0.0))
                        val_hist["many"].append(vm.get("many_acc", 0.0))
                        val_hist["med"].append(vm.get("med_acc", 0.0))
                        val_hist["few"].append(vm.get("few_acc", 0.0))
                        
                        # Log validation metrics to wandb with enhanced tracking
                        if wandb_enabled and wandb.run is not None:
                            # Basic validation metrics
                            wandb_val_dict = {
                                "val/acc": vm.get("acc", 0.0),
                                "val/mean_acc": vm.get("mean_acc", 0.0),
                                "val/many_acc": vm.get("many_acc", 0.0),
                                "val/med_acc": vm.get("med_acc", 0.0),
                                "val/few_acc": vm.get("few_acc", 0.0),
                                "epoch": epoch_idx + 1
                            }
                            
                            # Add performance gaps for long-tail analysis
                            head_tail_gap = vm.get("many_acc", 0.0) - vm.get("few_acc", 0.0)
                            overall_mean_gap = vm.get("acc", 0.0) - vm.get("mean_acc", 0.0)
                            wandb_val_dict.update({
                                "val/head_tail_gap": head_tail_gap,
                                "val/overall_mean_gap": overall_mean_gap,
                                "val/best_acc_so_far": max(val_hist["acc"]),
                                "val/best_mean_so_far": max(val_hist["mean"]),
                                "val/best_tail_so_far": max(val_hist["few"])
                            })
                            
                            # Track validation trends (if we have at least 2 epochs)
                            if len(val_hist["acc"]) >= 2:
                                acc_trend = val_hist["acc"][-1] - val_hist["acc"][-2]
                                mean_trend = val_hist["mean"][-1] - val_hist["mean"][-2]
                                tail_trend = val_hist["few"][-1] - val_hist["few"][-2]
                                wandb_val_dict.update({
                                    "val/acc_trend": acc_trend,
                                    "val/mean_trend": mean_trend,
                                    "val/tail_trend": tail_trend
                                })
                            
                            wandb.log(wandb_val_dict)
                except Exception as e:
                    warnings.warn(f"[val] epoch-end validation failed: {e}")
            else:
                print(f"[val] Skipping validation at epoch {current_epoch} (freq={val_freq}, start={val_start_epoch})")
        
        print("Finish training")
        # show elapsed time
        elapsed = round(time.time() - time_start)
        elapsed = str(datetime.timedelta(seconds=elapsed))
        print(f"Time elapsed: {elapsed}")
        
        # save model
        self.save_model(cfg.output_dir)

        # Save a figure of val head/mid/tail accuracies across epochs
        try:
            self._save_val_curve(val_hist, cfg.output_dir)
        except Exception as e:
            warnings.warn(f"[val-plot] failed to save validation accuracy figure: {e}")

        # close writer (only if tb_writer was initialized)
        # tb_writer.close()

    def test(self):
        cfg = self.cfg
        self.tuner.eval()

        prec = cfg.prec_test
        if prec == "fp16":
            self.model.half()
        elif prec == "fp32":
            self.model.float()
        else:
            raise ValueError

        print(f"Evaluate on the test set")

        evaluator = Evaluator()
        # Router accuracy accumulators (aggregated across MoE modules and batches)
        router_acc = {
            'tail': {'correct': 0, 'total': 0, 'sel_sum': 0.0, 'sel_items': 0},
            'mid':  {'correct': 0, 'total': 0, 'sel_sum': 0.0, 'sel_items': 0},
            'head': {'correct': 0, 'total': 0, 'sel_sum': 0.0, 'sel_items': 0},
        }

        if cfg.classifier:
            model_args = {"use_classifier": True}
        else:
            print("Pre-computing class features for testing.")
            text = self.generate_class_prompts()
            with torch.no_grad():
                text = self.compute_class_features(text)
            model_args = {"text": text, "is_text_feature": True}
        
        for image, label in tqdm(self.test_loader, ascii=True, desc="Testing"):
            image = image.to(self.device)
            label = label.to(self.device)

            with torch.no_grad():
                if cfg.tte:  # [bsz, ncrops, C, H, W] 
                    logit = torch.stack([self.model(image=x, **model_args) for x in image.unbind(dim=1)]).mean(dim=0)
                else:
                    logit = self.model(image=image, **model_args)

            evaluator.process(logit, label)

            # Accumulate router assignment accuracy for this batch
            try:
                batch_stats = self._collect_router_batch_accuracy(label)
                if isinstance(batch_stats, dict):
                    for g in ('tail','mid','head'):
                        for k in ('correct','total'):
                            router_acc[g][k] += int(batch_stats[g][k])
                        router_acc[g]['sel_sum'] += float(batch_stats[g]['sel_sum'])
                        router_acc[g]['sel_items'] += int(batch_stats[g]['sel_items'])
            except Exception:
                pass

        # Evaluate and optionally log to wandb
        vm = evaluator.evaluate(self.many_classes, self.med_classes, self.few_classes)
        try:
            wandb_enabled = getattr(self.cfg, "wandb_enabled", True)
        except Exception:
            wandb_enabled = True
        if wandb_enabled and wandb.run is not None and isinstance(vm, dict):
            # Prefix with test/ for clarity
            log_dict = {
                "test/acc": vm.get("acc", 0.0),
                "test/mean_acc": vm.get("mean_acc", 0.0),
            }
            if "many_acc" in vm:
                log_dict.update({
                    "test/many_acc": vm.get("many_acc", 0.0),
                    "test/med_acc": vm.get("med_acc", 0.0),
                    "test/few_acc": vm.get("few_acc", 0.0),
                })
            try:
                wandb.log(log_dict)
            except Exception:
                pass
        # Save final chart: prefer the epoch-wise validation curve.
        try:
            saved_any = False
            if hasattr(self, "val_hist"):
                vh = getattr(self, "val_hist", {}) or {}
                if isinstance(vh, dict) and len(vh.get("few", [])) > 0:
                    self._save_val_curve(vh, cfg.output_dir)
                    saved_any = True
                    # Also save to model_dir when running test_only for convenience
                    try:
                        if bool(getattr(self.cfg, "test_only", False)) and isinstance(getattr(self.cfg, "model_dir", None), str):
                            self._save_val_curve(vh, self.cfg.model_dir)
                    except Exception:
                        pass
            # Optionally save the separate test summary if explicitly requested
            if bool(getattr(self.cfg, "save_test_bar_plot", False)) and isinstance(vm, dict):
                self._save_test_group_accuracy(vm, cfg.output_dir)
                try:
                    if bool(getattr(self.cfg, "test_only", False)) and isinstance(getattr(self.cfg, "model_dir", None), str):
                        self._save_test_group_accuracy(vm, self.cfg.model_dir)
                except Exception:
                    pass
            # If we couldn't save any curve (e.g., no val history), still save a summary
            if not saved_any and isinstance(vm, dict):
                self._save_test_group_accuracy(vm, cfg.output_dir)
        except Exception as e:
            warnings.warn(f"[test-plot] failed to save final accuracy figure: {e}")

        # Report router assignment accuracy at the end of testing
        try:
            tail_k = int(getattr(self.cfg, "router_aux_tail_k", 0) or 0)
            def _pct(a, b):
                return (100.0 * float(a) / float(b)) if b > 0 else 0.0
            def _avg(a, b):
                return (float(a) / float(b)) if b > 0 else 0.0

            tail_acc = _pct(router_acc['tail']['correct'], router_acc['tail']['total'])
            mid_acc  = _pct(router_acc['mid']['correct'],  router_acc['mid']['total'])
            head_acc = _pct(router_acc['head']['correct'], router_acc['head']['total'])
            front_acc = _pct(router_acc['mid']['correct'] + router_acc['head']['correct'],
                             router_acc['mid']['total'] + router_acc['head']['total'])
            overall_acc = _pct(router_acc['tail']['correct'] + router_acc['mid']['correct'] + router_acc['head']['correct'],
                               router_acc['tail']['total'] + router_acc['mid']['total'] + router_acc['head']['total'])

            tail_sel = _avg(router_acc['tail']['sel_sum'], router_acc['tail']['sel_items'])
            mid_sel  = _avg(router_acc['mid']['sel_sum'],  router_acc['mid']['sel_items'])
            head_sel = _avg(router_acc['head']['sel_sum'], router_acc['head']['sel_items'])
            front_sel = _avg(router_acc['mid']['sel_sum'] + router_acc['head']['sel_sum'],
                             router_acc['mid']['sel_items'] + router_acc['head']['sel_items'])

            print(f"* Router assignment accuracy (majority of top-k, tail_k={tail_k})")
            print(f"  - Tail → back experts: {tail_acc:.2f}%  (avg sel ratio: {tail_sel:.3f})")
            print(f"  - Mid  → front experts: {mid_acc:.2f}%  (avg sel ratio: {mid_sel:.3f})")
            print(f"  - Head → front experts: {head_acc:.2f}%  (avg sel ratio: {head_sel:.3f})")
            print(f"  - Front (Head+Mid) acc: {front_acc:.2f}%  (avg sel ratio: {front_sel:.3f})")
            print(f"  - Overall router acc:   {overall_acc:.2f}%")

            # Also log router summary to wandb
            try:
                if wandb_enabled and wandb.run is not None:
                    wandb.log({
                        "router/tail_k": tail_k,
                        "router/tail_acc": tail_acc,
                        "router/mid_acc": mid_acc,
                        "router/head_acc": head_acc,
                        "router/front_acc": front_acc,
                        "router/overall_acc": overall_acc,
                        "router/tail_sel": tail_sel,
                        "router/mid_sel": mid_sel,
                        "router/head_sel": head_sel,
                        "router/front_sel": front_sel,
                    })
            except Exception:
                pass
            # (Removed) Router PNG summary saving per user request
        except Exception:
            pass

        # Final summary line with output directory and experiment name for quick identification
        try:
            out_dir = str(getattr(self.cfg, "output_dir", "")).strip()
            exp_name = str(getattr(self.cfg, "exp_name", "")).strip()
            if out_dir and exp_name:
                print(f"[done] output_dir={out_dir} exp_name={exp_name}")
            elif out_dir:
                print(f"[done] output_dir={out_dir}")
            elif exp_name:
                print(f"[done] exp_name={exp_name}")
        except Exception:
            pass

    def _validate_epoch(self, epoch_idx: int, tb_writer): # : SummaryWriter
        """Evaluate on validation (self.test_loader) and log to TensorBoard.
        Returns a dict with keys: acc, mean_acc, many_acc, med_acc, few_acc.
        """
        cfg = self.cfg
        was_training = self.tuner.training
        self.tuner.eval()

        # Build eval args
        if cfg.classifier:
            model_args = {"use_classifier": True}
        else:
            text = self.generate_class_prompts()
            with torch.no_grad():
                text = self.compute_class_features(text)
            model_args = {"text": text, "is_text_feature": True}

        num_classes = int(self.num_classes)
        per_correct = [0] * num_classes
        per_total = [0] * num_classes
        total_correct = 0
        total_seen = 0

        use_amp = (cfg.prec_train == "amp" and torch.cuda.is_available())

        with torch.no_grad():
            for image, label in tqdm(self.test_loader, ascii=True, desc=f"Val@{epoch_idx + 1}"):
                image = image.to(self.device)
                label = label.to(self.device)
                if use_amp:
                    with torch.autocast(device_type="cuda"):
                        if cfg.tte:
                            logit = torch.stack([self.model(image=x, **model_args) for x in image.unbind(dim=1)]).mean(dim=0)
                        else:
                            logit = self.model(image=image, **model_args)
                else:
                    if cfg.tte:
                        logit = torch.stack([self.model(image=x, **model_args) for x in image.unbind(dim=1)]).mean(dim=0)
                    else:
                        logit = self.model(image=image, **model_args)

                pred = logit.argmax(dim=1)
                total_correct += int(pred.eq(label).sum().item())
                total_seen += int(label.numel())
                for p, y in zip(pred, label):
                    yi = int(y.item())
                    per_total[yi] += 1
                    if int(p.item()) == yi:
                        per_correct[yi] += 1

        overall = 100.0 * float(total_correct) / float(max(1, total_seen))

        observed = [i for i in range(num_classes) if per_total[i] > 0]
        if observed:
            cls_accs = torch.tensor([100.0 * per_correct[i] / per_total[i] for i in observed], dtype=torch.float)
            mean_acc = float(cls_accs.mean().item())
        else:
            mean_acc = 0.0

        def _group_mean(idx_tensor):
            if idx_tensor is None:
                return 0.0
            idx_list = idx_tensor.view(-1).tolist() if torch.is_tensor(idx_tensor) else list(idx_tensor)
            idx_set = set(int(i) for i in idx_list)
            vals = [100.0 * per_correct[i] / per_total[i] for i in observed if i in idx_set]
            return float(sum(vals) / len(vals)) if len(vals) > 0 else 0.0

        many_acc = _group_mean(self.many_classes)
        med_acc  = _group_mean(self.med_classes)
        few_acc  = _group_mean(self.few_classes)

        print(f"[val] epoch {epoch_idx + 1}: acc {overall:.2f} mean {mean_acc:.2f} many {many_acc:.2f} med {med_acc:.2f} few {few_acc:.2f}")

        step = epoch_idx + 1
        # try:
        #     tb_writer.add_scalar("val/acc", overall, step)
        #     tb_writer.add_scalar("val/mean_acc", mean_acc, step)
        #     tb_writer.add_scalar("val/many_acc", many_acc, step)
        #     tb_writer.add_scalar("val/med_acc", med_acc, step)
        #     tb_writer.add_scalar("val/few_acc", few_acc, step)
        # except Exception:
        #     pass

        if was_training:
            self.tuner.train()

        return {"acc": overall, "mean_acc": mean_acc, "many_acc": many_acc, "med_acc": med_acc, "few_acc": few_acc}

    def _save_val_curve(self, val_hist: dict, out_dir: str, fname: str = "val_group_accuracy.png"):
        """Save a PNG figure of validation accuracies (head/mid/tail) over epochs."""
        try:
            import matplotlib
            matplotlib.use("Agg")  # headless backend
            import matplotlib.pyplot as plt
        except Exception as e:
            raise RuntimeError("matplotlib is required to save validation accuracy figure. Try: pip install matplotlib") from e

        xs = list(range(1, len(val_hist.get("few", [])) + 1))
        if len(xs) == 0:
            return

        # Create subplots for better visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Left plot: Group accuracies (Head/Mid/Tail)
        colors = {'many': '#1f77b4', 'med': '#ff7f0e', 'few': '#2ca02c', 'mean': '#d62728', 'acc': '#9467bd'}
        
        if len(val_hist.get("many", [])) == len(xs):
            ax1.plot(xs, val_hist["many"], label="Head", color=colors['many'], linewidth=2, marker='o', markersize=4)
        if len(val_hist.get("med", [])) == len(xs):
            ax1.plot(xs, val_hist["med"], label="Mid", color=colors['med'], linewidth=2, marker='s', markersize=4)
        if len(val_hist.get("few", [])) == len(xs):
            ax1.plot(xs, val_hist["few"], label="Tail", color=colors['few'], linewidth=2, marker='^', markersize=4)
        
        ax1.set_xlabel("Epoch", fontsize=12)
        ax1.set_ylabel("Accuracy (%)", fontsize=12)
        ax1.set_title("Group Accuracy", fontsize=14, fontweight='bold')
        ax1.grid(True, linestyle="--", alpha=0.3)
        ax1.legend(fontsize=11)
        
        # Set x-axis to show only integer ticks
        ax1.set_xticks(xs)
        ax1.set_xticklabels([str(x) for x in xs])
        
        # Dynamic y-axis for group accuracies
        if val_hist.get("many", []) or val_hist.get("med", []) or val_hist.get("few", []):
            all_vals = []
            for key in ["many", "med", "few"]:
                if val_hist.get(key, []):
                    all_vals.extend(val_hist[key])
            if all_vals:
                y_min = max(0, min(all_vals) - 5)
                y_max = min(100, max(all_vals) + 5)
                ax1.set_ylim(y_min, y_max)
        
        # Right plot: Overall and Mean accuracies
        if len(val_hist.get("acc", [])) == len(xs):
            ax2.plot(xs, val_hist["acc"], label="Overall Accuracy", color=colors['acc'], 
                    linewidth=2, marker='D', markersize=4)
        if len(val_hist.get("mean", [])) == len(xs):
            ax2.plot(xs, val_hist["mean"], label="Mean per-class", color=colors['mean'], 
                    linewidth=2, marker='v', markersize=4, linestyle='--')
        
        ax2.set_xlabel("Epoch", fontsize=12)
        ax2.set_ylabel("Accuracy (%)", fontsize=12)
        ax2.set_title("Overall vs Mean per-class Accuracy", fontsize=14, fontweight='bold')
        ax2.grid(True, linestyle="--", alpha=0.3)
        ax2.legend(fontsize=11)
        
        # Set x-axis to show only integer ticks
        ax2.set_xticks(xs)
        ax2.set_xticklabels([str(x) for x in xs])
        
        # Dynamic y-axis for overall/mean accuracies
        if val_hist.get("acc", []) or val_hist.get("mean", []):
            all_vals = []
            for key in ["acc", "mean"]:
                if val_hist.get(key, []):
                    all_vals.extend(val_hist[key])
            if all_vals:
                y_min = max(0, min(all_vals) - 5)
                y_max = min(100, max(all_vals) + 5)
                ax2.set_ylim(y_min, y_max)
        
        # Add experiment name as super title
        try:
            exp_title = getattr(self.cfg, "exp_name", None)
            if isinstance(exp_title, str) and len(exp_title.strip()) > 0:
                fig.suptitle(f"Validation Metrics: {exp_title}", fontsize=16, fontweight='bold')
            else:
                fig.suptitle("Validation Metrics Evolution", fontsize=16, fontweight='bold')
        except Exception:
            fig.suptitle("Validation Metrics Evolution", fontsize=16, fontweight='bold')
        
        plt.tight_layout()

        import os
        save_path = os.path.join(out_dir, fname)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"[val-plot] saved enhanced validation figure to {save_path}")
        
        # Also save a simple line plot for quick viewing
        self._save_simple_val_curve(val_hist, out_dir, "val_simple.png")

    def _save_simple_val_curve(self, val_hist: dict, out_dir: str, fname: str = "val_simple.png"):
        """Save a simple single-plot version of validation accuracies."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return

        xs = list(range(1, len(val_hist.get("few", [])) + 1))
        if len(xs) == 0:
            return

        plt.figure(figsize=(10, 6))
        
        # Plot all metrics on one graph
        if len(val_hist.get("many", [])) == len(xs):
            plt.plot(xs, val_hist["many"], label="Head", linewidth=2, marker='o', markersize=3)
        if len(val_hist.get("med", [])) == len(xs):
            plt.plot(xs, val_hist["med"], label="Mid", linewidth=2, marker='s', markersize=3)
        if len(val_hist.get("few", [])) == len(xs):
            plt.plot(xs, val_hist["few"], label="Tail", linewidth=2, marker='^', markersize=3)
        if len(val_hist.get("mean", [])) == len(xs):
            plt.plot(xs, val_hist["mean"], label="Mean per-class", linewidth=2, 
                    marker='v', markersize=3, linestyle='--')
        if len(val_hist.get("acc", [])) == len(xs):
            plt.plot(xs, val_hist["acc"], label="Overall", linewidth=2, 
                    marker='D', markersize=3, linestyle=':')
        
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Accuracy (%)", fontsize=12)
        
        try:
            exp_title = getattr(self.cfg, "exp_name", "Validation Accuracy")
            plt.title(f"{exp_title}", fontsize=14, fontweight='bold')
        except Exception:
            plt.title("Validation Accuracy Evolution", fontsize=14, fontweight='bold')
        
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.legend(fontsize=10)
        
        # Set x-axis to show only integer ticks
        plt.xticks(xs, [str(x) for x in xs])
        
        plt.tight_layout()

        import os
        save_path = os.path.join(out_dir, fname)
        plt.savefig(save_path, bbox_inches="tight", dpi=120)
        plt.close()
        print(f"[val-plot] saved simple validation figure to {save_path}")

    def _save_test_group_accuracy(self, metrics: dict, out_dir: str, fname: str = "test_group_accuracy.png"):
        """Save a PNG bar chart for test accuracies (overall/mean/head/mid/tail)."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:
            warnings.warn("matplotlib is required to save test accuracy figure. Try: pip install matplotlib")
            return

        # Collect values with graceful fallback
        labels = ["Overall", "Head", "Mid", "Tail"]
        vals = [
            float(metrics.get("acc", 0.0) or 0.0),
            float(metrics.get("many_acc", 0.0) or 0.0),
            float(metrics.get("med_acc", 0.0) or 0.0),
            float(metrics.get("few_acc", 0.0) or 0.0),
        ]

        # Render a compact line-style summary so the look
        # matches the validation curve chart.
        plt.figure(figsize=(7, 4))
        xs = [1, 2, 3, 4]
        # many/med/few
        plt.plot(xs, [vals[1]] * 4, label="Head")
        plt.plot(xs, [vals[2]] * 4, label="Mid")
        plt.plot(xs, [vals[3]] * 4, label="Tail")
        # mean (per-class) if available
        mean_val = float(metrics.get("mean_acc", 0.0) or 0.0)
        plt.plot(xs, [mean_val] * 4, label="Mean (per-class)", linestyle="--")
        # overall is not shown in the PNG plot per request

        # Hide x content; it's a snapshot
        plt.xlim(1, 4)
        plt.xticks([1, 2, 3, 4], ["", "", "", ""])  # no epoch axis here
        plt.ylabel("Accuracy (%)")
        # Consistent y-axis and grid to mirror validation chart
        plt.ylim(30, 90)
        plt.yticks([30, 40, 50, 60, 70, 80, 90])
        plt.grid(True, linestyle="--", alpha=0.4)
        for y_val in [40, 50, 60, 70, 80, 90]:
            plt.axhline(y=y_val, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
        # Title from exp_name if available
        try:
            exp_title = getattr(self.cfg, "exp_name", None)
            if isinstance(exp_title, str) and len(exp_title.strip()) > 0:
                plt.title(exp_title)
            else:
                plt.title("Test Accuracy Summary")
        except Exception:
            plt.title("Test Accuracy Summary")
        plt.legend()

        import os
        save_path = os.path.join(out_dir, fname)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"[test-plot] saved figure to {save_path}")

    

    def _debug_grad_norms(self, current_group=None):
        """Debug gradient norms for U/V, diagonal, and classifier parameters"""
        import math
        norms = {"uv":0.0, "diag":0.0, "classifier":0.0, "router":0.0}
        param_details = []
        
        for n, p in self.tuner.named_parameters():
            if p.grad is None: 
                param_details.append(f"{n}: grad=None")
                continue
            g2 = p.grad.detach().float().pow(2).sum().item()
            if ".router." in n:
                norms["router"] += g2
                param_details.append(f"{n}: router, norm={math.sqrt(g2):.3e}")
            elif n.endswith(".U") or n.endswith(".V"):
                norms["uv"] += g2
                param_details.append(f"{n}: UV, norm={math.sqrt(g2):.3e}")
            elif n.endswith(".s") or ("diag" in n) or ("singular" in n):
                norms["diag"] += g2
                param_details.append(f"{n}: diag, norm={math.sqrt(g2):.3e}")
            elif "classifier" in n:
                norms["classifier"] += g2
                param_details.append(f"{n}: classifier, norm={math.sqrt(g2):.3e}")
            else:
                param_details.append(f"{n}: other, norm={math.sqrt(g2):.3e}")
        
        for k in norms: 
            norms[k] = math.sqrt(norms[k])
        
        group_info = f" group={current_group}" if current_group else ""
        print(f"[gradnorm]{group_info} uv={norms['uv']:.3e} diag={norms['diag']:.3e} router={norms['router']:.3e} cls={norms['classifier']:.3e}")
        

    def save_model(self, directory, filename: str = None):
        # Ensure destination directory exists to avoid torch.save errors
        try:
            os.makedirs(directory, exist_ok=True)
        except Exception:
            pass
        tuner_dict = self.tuner.state_dict()
        checkpoint = {
            "tuner": tuner_dict,
        }

        # remove 'module.' in state_dict's keys
        for key in ["tuner"]:
            state_dict = checkpoint[key]
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k.startswith("module."):
                    k = k[7:]
                new_state_dict[k] = v
            checkpoint[key] = new_state_dict

        # save model
        if filename is None:
            save_path = os.path.join(directory, "checkpoint.pth.tar")
        else:
            save_path = os.path.join(directory, filename)
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to {save_path}")

    def load_model(self, directory): # 튜너에 해당하는 파라미터만 불러옴
        # 불러올 체크포인트 경로
        load_path = os.path.join(directory, "checkpoint.pth.tar") 

        if not os.path.exists(load_path):
            raise FileNotFoundError('Checkpoint not found at "{}"'.format(load_path))

        checkpoint = torch.load(load_path, map_location=self.device)  # weights_only 제거
        tuner_dict = checkpoint["tuner"]

        print("Loading weights to from {}".format(load_path))
        self.tuner.load_state_dict(tuner_dict, strict=False)

    #   labels: [N] 필요
    def _compute_router_aux_loss(self, labels: torch.Tensor) -> torch.Tensor:
        """
        Tail 그룹은 뒤쪽 k개 expert를, Head 그룹은 앞쪽 (E-k) expert를 사용하도록 유도하는 보조 손실.
        - 각 MoE 모듈이 저장한 last_gate([T,E])와 last_shape([L,N,D])를 활용
        - CLS 토큰(토큰 0)의 gate만 사용하여 샘플별 손실 계산
        - router_aux_group_weights: 그룹별 스케일(head/mid/tail)을 곱해 가중 평균 (cfg에 dict로 지정)
            예) router_aux_group_weights: {tail: 1.0, mid: 0.3, head: 0.1}
        """
        # 모델에 모듈이 있을 경우 모듈, 없을 경우 모델 참조
        model_ref = self.model.module if hasattr(self.model, "module") else self.model
        tail_k = int(getattr(self.cfg, "router_aux_tail_k", 0) or 0) # tail 그룹이 사용할 expert 수
        total_loss = None
        n_terms = 0
        # 배치 라벨 → 그룹 이름(head/tail 등)
        groups = [self.cls_to_group[int(y.item())] for y in labels.view(-1)] # 그룹명 리스트 head/tail

        for m in model_ref.modules():
            if not isinstance(m, (MoESVDLoRA, MoELoRA)):
                continue
            # shape : last_gate [L*N,E], last_shape [L,N,D]
            # last_gate: 각 토큰별 expert 선택 확률, last_shape: 마지막 입력
            gate = getattr(m, "last_gate", None)
            last_shape = getattr(m, "last_shape", None)
            if gate is None or last_shape is None:
                continue
            E = gate.shape[-1] # expert 수
            if E <= 0:
                continue
            # 허용 마스크 생성
            k = min(max(tail_k, 0),E ) # tail_k가 0보다 작으면 0, E보다 크면 E
            head_mask = torch.zeros(E, device=gate.device, dtype=torch.bool)
            tail_mask = torch.zeros(E, device=gate.device, dtype=torch.bool)
            if k > 0:
                tail_mask[-k:] = True
            if E - k > 0:
                head_mask[:E - k] = True
            # 게이트를 [L,N,E]로 reshape 가능할 때만 사용
            if isinstance(last_shape, torch.Size) or isinstance(last_shape, tuple):
                if len(last_shape) == 3:
                    L, N, _ = last_shape
                    try:
                        gate_lne = gate.view(L, N, E)
                    except Exception:
                        # shape 불일치 시 패스
                        continue
                    cls_gate = gate_lne[0]  # [N, E]
                elif len(last_shape) == 2:
                    # [N, D] 추정: 토큰이 1개인 경우로 가정
                    N = last_shape[0]
                    try:
                        cls_gate = gate.view(N, E)
                    except Exception:
                        continue
                else:
                    # 알 수 없는 형태는 스킵
                    continue
            else:
                continue

            # 샘플별 허용 마스크 적용 후, 그룹별 가중치로 비허용 질량의 가중 평균을 손실로 사용
            allowed = torch.stack([tail_mask if (g == "tail") else head_mask for g in groups], dim=0).to(cls_gate.device)
            disallowed = ~allowed
            per_sample_penalty = (cls_gate * disallowed).sum(dim=1)  # [N]

            # 그룹별 가중치 로드 (없으면 1.0). 'few'->'tail', 'many'->'head'
            gw_cfg = getattr(self.cfg, "router_aux_group_weights", None)
            gw_map = dict(gw_cfg) if isinstance(gw_cfg, dict) else {}
            default_w = float(gw_map.get("__default__", 1.0))
            synonyms = {"few": "tail", "many": "head"}
            weights = []
            for g in groups:
                key = synonyms.get(g, g)
                w = float(gw_map.get(key, default_w))
                weights.append(w)
            weights = torch.tensor(weights, device=cls_gate.device, dtype=cls_gate.dtype)

            denom = weights.sum().clamp_min(1e-12)
            loss_i = (per_sample_penalty * weights).sum() / denom
            total_loss = loss_i if total_loss is None else (total_loss + loss_i)
            n_terms += 1

        if total_loss is None or n_terms == 0:
            return torch.tensor(0.0, device=self.device)
        return total_loss / float(n_terms)

    def _compute_orthogonal_aux_loss(self) -> torch.Tensor:
        """
        Compute orthogonality auxiliary loss for SVD-LoRA modules: 
        ||U^T U - I||_F^2 + ||V V^T - I||_F^2
        
        Iterates through all SVDLoRA and MoESVDLoRA modules in the tuner
        and accumulates their orthogonality losses.
        """
        total_ortho_loss = 0.0
        n_modules = 0
        
        if not hasattr(self, 'tuner') or self.tuner is None:
            return torch.tensor(0.0, device=self.device)
        
        # Import here to avoid circular import
        from models.modules import SVDLoRA, MoESVDLoRA
        
        for name, module in self.tuner.named_modules():
            if isinstance(module, (SVDLoRA, MoESVDLoRA)):
                ortho_loss = module.compute_orthogonal_loss()
                total_ortho_loss += ortho_loss
                n_modules += 1
        
        if n_modules == 0:
            return torch.tensor(0.0, device=self.device)
        
        # Average over modules
        return total_ortho_loss / n_modules

    def _collect_moe_activation_stats(self):
        """
        Compute activation ratios between expert groups (tail vs head) across all MoE-LoRA modules.
        - Tail group: last k experts, where k = cfg.router_aux_tail_k
        - Head group: remaining experts (front E-k)
        Uses CLS-token gates saved in each MoE module (last_gate/last_shape), which already reflect top-k masking.
        Returns dict with averaged ratios across modules or None if LoRA-MoE is inactive.
        """
        # Determine if any MoE-LoRA present
        model_ref = self.model.module if hasattr(self.model, "module") else self.model
        tail_k = int(getattr(self.cfg, "router_aux_tail_k", 0) or 0)
        if tail_k <= 0:
            return None

        import torch
        from models.modules import MoESVDLoRA, MoELoRA

        mass_tail_vals = []
        mass_head_vals = []
        sel_tail_vals = []
        sel_head_vals = []

        found = False
        for m in model_ref.modules():
            if not isinstance(m, (MoESVDLoRA, MoELoRA)):
                continue
            gate = getattr(m, "last_gate", None)  # [T,E] after top-k masking/re-normalization
            last_shape = getattr(m, "last_shape", None)
            if gate is None or last_shape is None:
                continue
            found = True
            E = gate.shape[-1]
            if E <= 0:
                continue

            # Masks for head/tail expert groups
            k = min(max(tail_k, 0), E)
            tail_mask = torch.zeros(E, device=gate.device, dtype=torch.bool)
            head_mask = torch.zeros(E, device=gate.device, dtype=torch.bool)
            if k > 0:
                tail_mask[-k:] = True
            if E - k > 0:
                head_mask[:E - k] = True

            # Reshape to [L,N,E] and use CLS gates [N,E] where possible
            cls_gate = None
            if isinstance(last_shape, torch.Size) or isinstance(last_shape, tuple):
                if len(last_shape) == 3:
                    L, N, _ = last_shape
                    try:
                        cls_gate = gate.view(L, N, E)[0]  # [N,E]
                    except Exception:
                        cls_gate = None
                elif len(last_shape) == 2:
                    # [N,D] case: treat as single-token
                    N = last_shape[0]
                    try:
                        cls_gate = gate.view(N, E)
                    except Exception:
                        cls_gate = None

            if cls_gate is None:
                continue

            # Probability mass to each group (averaged over batch)
            tail_mass = (cls_gate[:, tail_mask].sum(dim=1)).mean().item() if k > 0 else 0.0
            head_mass = (cls_gate[:, head_mask].sum(dim=1)).mean().item() if (E - k) > 0 else 0.0
            mass_tail_vals.append(tail_mass)
            mass_head_vals.append(head_mass)

            # Selection ratio based on top-k mask (gate>0 after top-k)
            top_k = int(getattr(m, "top_k", 0) or 0)
            if top_k <= 0:
                # If no top-k, approximate selection ratio by mass (acts similarly)
                sel_tail = tail_mass
                sel_head = head_mass
            else:
                sel_mask = (cls_gate > 0)
                sel_tail = sel_mask[:, tail_mask].sum(dim=1).float().div_(float(top_k)).mean().item()
                sel_head = sel_mask[:, head_mask].sum(dim=1).float().div_(float(top_k)).mean().item()

            sel_tail_vals.append(sel_tail)
            sel_head_vals.append(sel_head)

        if not found or len(mass_tail_vals) == 0:
            return None

        # Average across MoE modules
        def _avg(lst):
            return float(sum(lst) / len(lst)) if lst else 0.0

        return {
            "tail_mass": _avg(mass_tail_vals),
            "head_mass": _avg(mass_head_vals),
            "tail_sel": _avg(sel_tail_vals),
            "head_sel": _avg(sel_head_vals),
        }

    def _collect_router_batch_accuracy(self, labels: torch.Tensor):
        """
        Compute router assignment correctness for the current forward pass using saved gates.
        - Tail samples are expected to select majority of experts from the tail set (last k).
        - Head/Mid samples are expected to select majority from the head set (front E-k).
        Majority is defined by top-k selection if available; otherwise by mass (>0.5).

        Returns per-group stats aggregated across MoE modules in this batch:
          {
            'tail': {'correct': int, 'total': int, 'sel_sum': float, 'sel_items': int},
            'mid':  {...},
            'head': {...},
          }
        """
        stats = {
            'tail': {'correct': 0, 'total': 0, 'sel_sum': 0.0, 'sel_items': 0},
            'mid':  {'correct': 0, 'total': 0, 'sel_sum': 0.0, 'sel_items': 0},
            'head': {'correct': 0, 'total': 0, 'sel_sum': 0.0, 'sel_items': 0},
        }

        model_ref = self.model.module if hasattr(self.model, "module") else self.model
        tail_k = int(getattr(self.cfg, "router_aux_tail_k", 0) or 0)
        if tail_k < 0:
            tail_k = 0

        # Labels -> group names
        groups = [self.cls_to_group[int(y.item())] for y in labels.view(-1)]

        for m in model_ref.modules():
            if not isinstance(m, (MoESVDLoRA, MoELoRA)):
                continue
            gate = getattr(m, "last_gate", None)
            last_shape = getattr(m, "last_shape", None)
            if gate is None or last_shape is None:
                continue

            E = int(gate.shape[-1])
            if E <= 0:
                continue
            k = min(max(tail_k, 0), E)
            tail_mask = torch.zeros(E, device=gate.device, dtype=torch.bool)
            head_mask = torch.zeros(E, device=gate.device, dtype=torch.bool)
            if k > 0:
                tail_mask[-k:] = True
            if E - k > 0:
                head_mask[:E - k] = True

            # Reshape to [N,E] CLS gate
            cls_gate = None
            if isinstance(last_shape, torch.Size) or isinstance(last_shape, tuple):
                if len(last_shape) == 3:
                    L, N, _ = last_shape
                    try:
                        cls_gate = gate.view(L, N, E)[0]
                    except Exception:
                        cls_gate = None
                elif len(last_shape) == 2:
                    N = last_shape[0]
                    try:
                        cls_gate = gate.view(N, E)
                    except Exception:
                        cls_gate = None
            if cls_gate is None:
                continue

            top_k = int(getattr(m, "top_k", 0) or 0)
            if top_k > 0:
                sel_mask = (cls_gate > 0)  # after top-k gating
                need = (top_k + 1) // 2  # majority threshold
                # Per-sample counts
                sel_tail_cnt = sel_mask[:, tail_mask].sum(dim=1) if k > 0 else torch.zeros(cls_gate.size(0), device=cls_gate.device)
                sel_head_cnt = sel_mask[:, head_mask].sum(dim=1) if (E - k) > 0 else torch.zeros(cls_gate.size(0), device=cls_gate.device)
                tail_ratio = (sel_tail_cnt.float() / float(max(top_k,1))) if k > 0 else torch.zeros_like(sel_tail_cnt, dtype=torch.float)
                head_ratio = (sel_head_cnt.float() / float(max(top_k,1))) if (E - k) > 0 else torch.zeros_like(sel_head_cnt, dtype=torch.float)

                for i, gname in enumerate(groups):
                    if gname == 'tail':
                        stats['tail']['total'] += 1
                        stats['tail']['sel_sum'] += float(tail_ratio[i].item())
                        stats['tail']['sel_items'] += 1
                        if int(sel_tail_cnt[i].item()) >= need:
                            stats['tail']['correct'] += 1
                    elif gname == 'mid':
                        stats['mid']['total'] += 1
                        stats['mid']['sel_sum'] += float(head_ratio[i].item())
                        stats['mid']['sel_items'] += 1
                        if int(sel_head_cnt[i].item()) >= need:
                            stats['mid']['correct'] += 1
                    else:  # head and others
                        stats['head']['total'] += 1
                        stats['head']['sel_sum'] += float(head_ratio[i].item())
                        stats['head']['sel_items'] += 1
                        if int(sel_head_cnt[i].item()) >= need:
                            stats['head']['correct'] += 1
            else:
                # Use mass (>0.5) as majority proxy when no top-k
                tail_mass = cls_gate[:, tail_mask].sum(dim=1) if k > 0 else torch.zeros(cls_gate.size(0), device=cls_gate.device)
                head_mass = cls_gate[:, head_mask].sum(dim=1) if (E - k) > 0 else torch.zeros(cls_gate.size(0), device=cls_gate.device)
                for i, gname in enumerate(groups):
                    if gname == 'tail':
                        stats['tail']['total'] += 1
                        ratio = float(tail_mass[i].item())
                        stats['tail']['sel_sum'] += ratio
                        stats['tail']['sel_items'] += 1
                        if ratio >= 0.5:
                            stats['tail']['correct'] += 1
                    elif gname == 'mid':
                        stats['mid']['total'] += 1
                        ratio = float(head_mass[i].item())
                        stats['mid']['sel_sum'] += ratio
                        stats['mid']['sel_items'] += 1
                        if ratio >= 0.5:
                            stats['mid']['correct'] += 1
                    else:
                        stats['head']['total'] += 1
                        ratio = float(head_mass[i].item())
                        stats['head']['sel_sum'] += ratio
                        stats['head']['sel_items'] += 1
                        if ratio >= 0.5:
                            stats['head']['correct'] += 1

        return stats

    # 그룹 정책: 클래스→그룹, 그룹→허용 파트/손실스케일
    def _build_group_policies(self):
        cfg = self.cfg
        raw_groups = getattr(cfg, "class_groups", None)
        policies = getattr(cfg, "group_train_parts", None) or {}
        scales = getattr(cfg, "group_loss_scale", None) or {}

        # 클래스명 → 인덱스
        name2idx = {name: i for i, name in enumerate(self.classnames)}

        # 기본 그룹 이름
        default_group = "head"
        cls_to_group = [default_group] * self.num_classes

        auto_cfg = getattr(cfg, "auto_groups", None)
        auto_enabled = bool(getattr(auto_cfg, "enable", False)) if auto_cfg is not None else False
        tail_upper_raw = getattr(auto_cfg, "tail_upper", None) if auto_cfg is not None else None
        mid_upper_raw = getattr(auto_cfg, "mid_upper", None) if auto_cfg is not None else None

        def _as_int(value):
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        tail_upper = _as_int(tail_upper_raw)
        mid_upper = _as_int(mid_upper_raw)

        tail_indices, mid_indices, head_indices = [], [], []
        for idx, count in enumerate(self.cls_num_list):
            if tail_upper is not None and count < tail_upper:
                tail_indices.append(idx)
            elif mid_upper is not None and count < mid_upper:
                mid_indices.append(idx)
            else:
                head_indices.append(idx)

        special_tokens = {
            "__tail__": tail_indices,
            "__few__": tail_indices,
            "__mid__": mid_indices,
            "__head__": head_indices,
        }
        if str(getattr(cfg, "dataset", "")).lower() == "imagenet_lt":
            # Alias to align with ImageNet-LT terminology.
            special_tokens["__imagenet_lt_tail__"] = tail_indices

        def _is_empty_group_spec(val):
            if val is None:
                return True
            try:
                return len(val) == 0
            except TypeError:
                return False

        auto_groups_used = False
        if _is_empty_group_spec(raw_groups) and auto_enabled:
            groups = {
                "tail": tail_indices,
                "mid": mid_indices,
                "head": head_indices,
            }
            auto_groups_used = True
        else:
            groups = raw_groups if raw_groups is not None else {}

        assigned = set()
        rest_group = None
        for gname, members in groups.items():
            # Normalize to list of entries (class names, indices, or special tokens).
            member_list = []
            if isinstance(members, str):
                token = members
                if token == "__rest__":
                    rest_group = gname
                    continue
                resolved = special_tokens.get(token)
                if resolved is not None:
                    member_list.extend(resolved)
                else:
                    member_list.append(token)
            elif isinstance(members, (list, tuple, set)):
                member_list.extend(list(members))
            else:
                member_list.append(members)

            for m in member_list:
                idx = None
                if isinstance(m, int):
                    idx = m
                elif isinstance(m, str):
                    idx = name2idx.get(str(m))
                    if idx is None and m in special_tokens:
                        # Nested special token (e.g. provided inside a list)
                        for sm in special_tokens[m]:
                            if 0 <= sm < self.num_classes:
                                cls_to_group[sm] = gname
                                assigned.add(sm)
                        continue
                if idx is None:
                    print(f"[warn] Skip unknown class spec '{m}' for group '{gname}'")
                    continue
                if 0 <= idx < self.num_classes:
                    cls_to_group[idx] = gname
                    assigned.add(idx)
                else:
                    print(f"[warn] Class index {idx} for group '{gname}' is out of range")

        if rest_group is not None:
            for idx in range(self.num_classes):
                if idx not in assigned:
                    cls_to_group[idx] = rest_group

        # 그룹 → 허용 파트 집합
        # 파트 키:
        #  - LoRA SVD 파트: "U","V","s"
        #  - Router 전체: "router"
        #  - Router의 SVD 파트(옵션): "router.U","router.V","router.s"
        #  - 분류기: "classifier"
        all_parts = {"U","V","s","router","router.U","router.V","router.s","classifier"}
        group_allowed = {}
        for gname in set(cls_to_group) | set(policies.keys()):
            allowed = policies.get(gname, list(all_parts))
            group_allowed[gname] = set(allowed)
        # mid 그룹이 명시적으로 정책에 없으면 head와 동일한 규칙을 적용
        if ("mid" in group_allowed) and ("mid" not in (policies.keys() if isinstance(policies, dict) else [])):
            group_allowed["mid"] = set(group_allowed.get("head", set(all_parts)))

        # 표준 DataLoader 사용 시 혼합 그룹에 대한 기본 정책 (head 정책 사용)
        group_allowed["__mixed__"] = set(group_allowed.get("head", set(all_parts)))
        
        # tail_alone 모드용 정책 (head 정책을 자동으로 사용)
        group_allowed["head_mid_mixed"] = set(group_allowed.get("head", set(all_parts)))

        # 그룹 → 손실 스케일
        group_scale = defaultdict(lambda: 1.0)
        for gname, v in scales.items() if isinstance(scales, dict) else []:
            group_scale[gname] = float(v)

        self.cls_to_group = cls_to_group
        self.group_allowed_parts = group_allowed
        self.group_loss_scale = group_scale

        if auto_groups_used:
            tail_desc = f"<{tail_upper}" if tail_upper is not None else "n/a"
            mid_desc = f"<{mid_upper}" if mid_upper is not None else "n/a"
            print(
                f"[info] Auto class_groups generated (tail {tail_desc}, mid {mid_desc}): "
                f"tail={len(tail_indices)}, mid={len(mid_indices)}, head={len(head_indices)}"
            )

        # 안내 출력
        summary = {g: sorted(list(group_allowed[g])) for g in group_allowed}
        print("[info] group policies:", summary)

    # 현재 그룹에서 허용되지 않은 파트의 grad를 0으로 마스킹
    def _mask_grads_for_group(self, allowed_parts: set):
        # tuner(LoRA)
        for n, p in self.tuner.named_parameters():
            if p.grad is None:
                continue
            part = None
            # Router 세부 파트 우선 식별 (svd 라우터일 때만 존재)
            if ".router." in n:
                if n.endswith(".U"):
                    part = "router.U"
                elif n.endswith(".V"):
                    part = "router.V"
                elif n.endswith(".s"):
                    part = "router.s"
                else:
                    part = "router"  # linear/cosine 가중치/바이어스 등
            else:
                # 일반 LoRA SVD 파트
                if n.endswith(".U"): part = "U"
                elif n.endswith(".V"): part = "V"
                elif n.endswith(".s"): part = "s"
            if part is not None:
                # 'router'가 허용되면 라우터의 모든 하위 파트(router.U/V/s)도 허용으로 간주
                if part.startswith("router.") and ("router" in allowed_parts):
                    continue
                if part not in allowed_parts:
                    p.grad.zero_()
        # classifier
        model_ref = self.model.module if hasattr(self.model, "module") else self.model
        if not hasattr(model_ref, "classifier"):
            return
        for n, p in model_ref.classifier.named_parameters():
            if p.grad is None:
                continue
            if "classifier" not in allowed_parts:
                p.grad.zero_()

    def _set_classifier_trainable(self, enabled: bool):
        """Enable/disable classifier parameter training (requires_grad) safely across locations.
        Looks for classifier under tuner, model, or image_encoder, and toggles requires_grad.
        """
        targets = []
        # 1) tuner
        clf = getattr(self.tuner, "classifier", None)
        if clf is not None:
            targets.append(clf)
        # 2) model or model.image_encoder
        model_ref = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(model_ref, "classifier") and model_ref.classifier is not None:
            targets.append(model_ref.classifier)
        if hasattr(model_ref, "image_encoder") and hasattr(model_ref.image_encoder, "classifier") and model_ref.image_encoder.classifier is not None:
            targets.append(model_ref.image_encoder.classifier)

        toggled = False
        for mod in targets:
            try:
                for p in mod.parameters():
                    p.requires_grad_(enabled)
                toggled = True
            except Exception:
                pass
        if toggled:
            state = "ENABLED" if enabled else "DISABLED"
            print(f"[info] classifier training {state}")

    def _log_weights_to_wandb(self, epoch_idx, *, step=None, log_hist_every=0):
        """Log model/tuner stats to Weights & Biases safely (rank0 only).
        Args:
            epoch_idx: int, 0-based
            step: Optional[int], wandb step (e.g., global_step). Fallback to epoch.
            log_hist_every: int, if >0 then wandb.Histogram logs every N epochs
        """
        import os, math, torch
        if not (hasattr(self, 'tuner') and self.tuner is not None):
            return

        # rank0 guard (DDP/torchrun)
        rank = int(os.environ.get("RANK", "0"))
        if rank != 0:
            return

        def _safe_stats(t, prefix):
            """Return dict of norm/mean/std for tensor t (float32, finite only)."""
            d = {}
            if t is None:
                return d
            # detach & cast for numerical stability
            x = t.detach()
            # handle sparse just in case
            if x.is_sparse:
                x = x.coalesce().values()
            x = x.float()
            if x.numel() == 0:
                return d
            # compute
            nrm = x.norm()
            mean = x.mean()
            # std for singleton -> 0.0
            stdv = x.std(unbiased=False) if x.numel() > 1 else torch.tensor(0.0, dtype=x.dtype, device=x.device)

            # isfinite guards
            for k, val in (("norm", nrm), ("mean", mean), ("std", stdv)):
                v = float(val.item())
                if math.isfinite(v):
                    d[f"{prefix}/{k}"] = v
            return d

        log_dict = {}
        # Walk tuner modules (avoid logging the root twice)
        for name, module in self.tuner.named_modules():
            if name == "":  # skip root alias
                continue

            # SVD-LoRA style: U, s, V
            if hasattr(module, 'U') and hasattr(module, 's') and hasattr(module, 'V'):
                log_dict.update(_safe_stats(getattr(module, 'U', None), f"weights/{name}/U"))
                log_dict.update(_safe_stats(getattr(module, 's', None), f"weights/{name}/s"))
                log_dict.update(_safe_stats(getattr(module, 'V', None), f"weights/{name}/V"))

                # (optional) histogram logging throttled by epoch
                if log_hist_every and ((epoch_idx + 1) % log_hist_every == 0):
                    try:
                        import wandb
                        wandb.log({
                            f"histo/{name}/U": wandb.Histogram(module.U.detach().float().cpu()),
                            f"histo/{name}/s": wandb.Histogram(module.s.detach().float().cpu()),
                            f"histo/{name}/V": wandb.Histogram(module.V.detach().float().cpu()),
                        }, step=step if step is not None else (epoch_idx + 1), commit=False)
                    except Exception:
                        pass

            # Classic LoRA style: down, up
            elif hasattr(module, 'down') and hasattr(module, 'up'):
                log_dict.update(_safe_stats(getattr(module, 'down', None), f"weights/{name}/down"))
                log_dict.update(_safe_stats(getattr(module, 'up', None), f"weights/{name}/up"))

        # Gradients (only for trainable params in tuner)
        for name, p in self.tuner.named_parameters():
            if p.grad is None or p.grad.numel() == 0:
                continue
            log_dict.update(_safe_stats(p.grad, f"gradients/{name}"))

        # Epoch info / step
        log_dict["epoch"] = int(epoch_idx + 1)

        if log_dict:
            import wandb
            wandb.log(log_dict, step=step if step is not None else (epoch_idx + 1))
            print(f"[info] Logged {len(log_dict)} metrics to wandb at epoch {epoch_idx + 1} (rank0)")
