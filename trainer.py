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

import torch
import torch.nn.functional as F  # 추가
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms
from collections import defaultdict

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

        # 단일 그룹 배치 샘플러: yaml의 class_groups를 기반으로 배치를 그룹 단일로 구성
        class GroupBatchSampler:
            def __init__(self, labels, cls_to_group, batch_size: int, shuffle: bool = True, drop_last: bool = False):
                # labels: torch.LongTensor [N]
                self.labels = labels
                self.cls_to_group = cls_to_group
                self.batch_size = int(batch_size)
                self.shuffle = bool(shuffle)
                self.drop_last = bool(drop_last)
                # 그룹별 인덱스 사전 구성
                self.group2indices = {}
                lbl_list = labels.tolist() if torch.is_tensor(labels) else list(labels)
                for i, y in enumerate(lbl_list):
                    g = cls_to_group[int(y)]
                    self.group2indices.setdefault(g, []).append(i)

            def __iter__(self):
                # 그룹별로 셔플 후 동일 그룹 내에서만 배치를 생성, 그 뒤 전체 배치들을 셔플하여 반환
                all_batches = []
                for g, idxs in self.group2indices.items():
                    idxs = list(idxs)
                    if self.shuffle:
                        random.shuffle(idxs)
                    # 청크 분할
                    for s in range(0, len(idxs), self.batch_size):
                        chunk = idxs[s:s + self.batch_size]
                        if self.drop_last and len(chunk) < self.batch_size:
                            continue
                        all_batches.append(chunk)
                if self.shuffle:
                    random.shuffle(all_batches)
                for b in all_batches:
                    yield b

            def __len__(self):
                total = 0
                for idxs in self.group2indices.values():
                    n_full, rem = divmod(len(idxs), self.batch_size)
                    total += n_full
                    if (not self.drop_last) and rem > 0:
                        total += 1
                return total

        # class_groups가 설정되어 있고, 실제로 2개 이상 그룹이 존재하면 그룹 배치 샘플러 사용
        use_group_batch = False
        try:
            uniq_groups = set(self.cls_to_group)
            use_group_batch = (len(uniq_groups) >= 2) and hasattr(train_dataset, "labels")
        except Exception:
            use_group_batch = False

        if use_group_batch:
            print("[info] Use GroupBatchSampler to build single-group batches")
            batch_sampler = GroupBatchSampler(train_dataset.labels, self.cls_to_group,
                                              batch_size=micro_batch_size, shuffle=True, drop_last=False)
            self.train_loader = DataLoader(train_dataset,
                batch_sampler=batch_sampler,
                num_workers=cfg.num_workers, pin_memory=True)
        else:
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
                    return list(range(n_layers - layers, n_layers))
                if isinstance(layers, (list, tuple)):
                    return list(layers)
                if isinstance(layers, str):
                    s = layers.strip().lower()
                    if s == "all":
                        return list(range(n_layers))
                    return [int(x) for x in s.split(",") if x.strip() != ""]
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
                diag_jitter_std = getattr(self.cfg, "diag_jitter_std", 1e-4)
                svd_distribute = getattr(_cfg, "lora_svd_distribute", "interleave")  # ← 추가

                if use_moe:
                    num_experts = getattr(_cfg, "lora_moe_experts", 4)
                    top_k = getattr(_cfg, "lora_moe_topk", None)
                    moe_impl = "svd" if impl in ("moe_svd", "svd") else "ab"
                    svd_noise_std = getattr(_cfg, "lora_svd_noise_std", 0.01)
                    expert_alphas = getattr(_cfg, "lora_moe_alphas", None)
                    # same_lora 특이값 선택 옵션(연속 top-r 대신 stride 간격 선택)
                    same_pick_stride = getattr(_cfg, "same_pick_stride", 1)
                    same_pick_offset = getattr(_cfg, "same_pick_offset", 0)
                    same_pick_wrap = getattr(_cfg, "same_pick_wrap", True)
                    subtract_strategy = getattr(_cfg, "subtract_strategy", getattr(self.cfg, "subtract_strategy", "mean"))
                    print(f"Add LoRA-MoE impl={moe_impl} (experts={num_experts}, top_k={top_k}, "
                          f"svd_init={svd_init}, svd_scale={svd_scale}, diag_only={svd_diag_only}, targets={targets}, "
                          f"same_lora={same_lora}, diag_jitter_std={diag_jitter_std}, stride={same_pick_stride}, offset={same_pick_offset}, wrap={same_pick_wrap}, subtract={subtract_strategy}, expert_alphas={expert_alphas}) "
                          f"with bottle_dim {bottle_dim} to layers {layers}")
                    _encoder.add_lora_moe(layers=layers, bottle_dim=bottle_dim,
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
                                          subtract_strategy=subtract_strategy)  # ← 전달
                else:
                    print(f"Add LoRA impl={impl} (svd_init={svd_init}, svd_scale={svd_scale}, "
                          f"diag_only={svd_diag_only}, targets={targets}) with bottle_dim {bottle_dim} to layers {layers}")
                    _encoder.add_lora(layers=layers, bottle_dim=bottle_dim, svd_init=svd_init,
                                      svd_scale=svd_scale, impl=impl, svd_diag_only=svd_diag_only, targets=targets)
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

        # LoRA 전용 파라미터만 수집(튜너에 들어간 classifier는 제외)
        lora_params = []
        for n, p in self.tuner.named_parameters():
            if n.startswith("classifier."):
                continue
            lora_params.append(p)

        lr_lora = getattr(cfg, "lr_lora", None) or cfg.lr
        wd_lora = getattr(cfg, "wd_lora", 0.0)
        param_groups = [{"params": lora_params, "lr": lr_lora, "weight_decay": wd_lora}]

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
        self.scaler = (torch.amp.GradScaler('cuda', enabled=(cfg.prec_train == "amp" and torch.cuda.is_available()))
                       if hasattr(torch, "amp") else None)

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
        writer_dir = os.path.join(cfg.output_dir, "tensorboard")
        os.makedirs(writer_dir, exist_ok=True)
        print(f"Initialize tensorboard (log_dir={writer_dir})")
        tb_writer = SummaryWriter(log_dir=writer_dir)
        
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

        num_epochs = cfg.num_epochs
        for epoch_idx in range(num_epochs):
            self.tuner.train()
            end = time.time()

            num_batches = len(self.train_loader)
            # 누적 윈도우 동안 허용 파트(그룹 정책)의 합집합을 모아두었다가 step 직전에 마스킹합니다.
            accum_allowed_parts = None  # type: ignore
            for batch_idx, (image, label) in enumerate(self.train_loader):
                image = image.to(self.device)
                label = label.to(self.device)

                # 현재 배치가 포함하는 그룹들의 허용 파트를 합집합으로 계산
                # self.cls_to_group, self.group_allowed_parts 는 _build_group_policies()에서 세팅됨
                with torch.no_grad():
                    groups_in_batch = { self.cls_to_group[int(y.item())] for y in label.view(-1) }
                    batch_allowed = set()
                    for g in groups_in_batch:
                        batch_allowed |= set(self.group_allowed_parts.get(g, set()))
                    accum_allowed_parts = (batch_allowed if accum_allowed_parts is None
                                           else (accum_allowed_parts | batch_allowed))

                if cfg.prec_train == "amp":
                    with torch.autocast(device_type="cuda"):
                        logit = self.model(image=image, **model_args) # 모델 forward, PEFT_Model Forward
                        loss = self.criterion(logit, label)           # loss 생성
                        # Router auxiliary loss (optional)
                        aux_w = float(getattr(cfg, "router_aux_weight", 0.0) or 0.0)
                        if aux_w > 0:
                            aux_loss = self._compute_router_aux_loss(label)
                            loss = loss + aux_w * aux_loss
                    self.scaler.scale(loss / cfg.accum_step).backward() # loss 역전파, accum_step으로 오차를 나눠서 누적
                    if ((batch_idx + 1) % cfg.accum_step == 0) or (batch_idx + 1 == num_batches):
                        # 누적된 그라디언트에서 그룹 정책에 의해 허용되지 않은 파트는 0으로 마스킹
                        if accum_allowed_parts is not None:
                            self._mask_grads_for_group(accum_allowed_parts)
                        self.scaler.step(self.optim) # 미니배치 내부에서 accum_step==0일 경우 (or 배치 끝) 파라미터 업데이트
                        self.scaler.update()         # learning rate, scaler등 내부 상태 업데이트
                        self.optim.zero_grad()
                        accum_allowed_parts = None
                else:
                    logit = self.model(image=image, **model_args)
                    loss = self.criterion(logit, label)
                    # Router auxiliary loss (optional)
                    aux_w = float(getattr(cfg, "router_aux_weight", 0.0) or 0.0)
                    if aux_w > 0:
                        aux_loss = self._compute_router_aux_loss(label)
                        loss = loss + aux_w * aux_loss
                    (loss / cfg.accum_step).backward()
                    if ((batch_idx + 1) % cfg.accum_step == 0) or (batch_idx + 1 == num_batches):
                        # 누적된 그라디언트에서 그룹 정책에 의해 허용되지 않은 파트는 0으로 마스킹
                        if accum_allowed_parts is not None:
                            self._mask_grads_for_group(accum_allowed_parts)
                        self.optim.step()
                        self.optim.zero_grad()
                        accum_allowed_parts = None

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
                    
                    info = []
                    info += [f"epoch [{epoch_idx + 1}/{num_epochs}]"]
                    info += [f"batch [{batch_idx + 1}/{num_batches}]"]
                    info += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                    info += [f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})"]
                    info += [f"acc {acc_meter.val:.2f} ({acc_meter.avg:.2f})"]
                    info += [f"(mean {mean_acc:.2f} many {many_acc:.2f} med {med_acc:.2f} few {few_acc:.2f})"]
                    info += [f"lr {current_lr:.4e}"]
                    info += [f"eta {eta}"]
                    print(" ".join(info))
                    sys.stdout.flush()

                    groups_in_batch = { self.cls_to_group[int(y.item())] for y in label.view(-1) }
                    print(f"[chk] epoch={epoch_idx} batch={batch_idx} groups_in_batch={sorted(list(groups_in_batch))}")
                    # 단일 그룹 보장 어서션 (깨지면 예외 발생)
                    assert len(groups_in_batch) == 1, "이 배치는 여러 그룹이 섞였습니다 (GroupBatchSampler가 꺼졌거나 labels가 없음)"

                iter_idx = epoch_idx * num_batches + batch_idx
                tb_writer.add_scalar("train/lr", current_lr, iter_idx)
                tb_writer.add_scalar("train/loss.val", loss_meter.val, iter_idx)
                tb_writer.add_scalar("train/loss.avg", loss_meter.avg, iter_idx)
                tb_writer.add_scalar("train/acc.val", acc_meter.val, iter_idx)
                tb_writer.add_scalar("train/acc.avg", acc_meter.avg, iter_idx)
                tb_writer.add_scalar("train/mean_acc", mean_acc, iter_idx)
                tb_writer.add_scalar("train/many_acc", many_acc, iter_idx)
                tb_writer.add_scalar("train/med_acc", med_acc, iter_idx)
                tb_writer.add_scalar("train/few_acc", few_acc, iter_idx)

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
        
        print("Finish training")
        # show elapsed time
        elapsed = round(time.time() - time_start)
        elapsed = str(datetime.timedelta(seconds=elapsed))
        print(f"Time elapsed: {elapsed}")
        
        # save model
        self.save_model(cfg.output_dir)

        # close writer
        tb_writer.close()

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

        evaluator.evaluate(self.many_classes, self.med_classes, self.few_classes)

    def save_model(self, directory, filename: str = None):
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

            # 샘플별 허용 마스크 적용 후, 비허용 확률 질량의 평균을 손실로 사용
            allowed = torch.stack([tail_mask if (g == "tail") else head_mask for g in groups], dim=0).to(cls_gate.device)
            disallowed = ~allowed
            loss_i = (cls_gate * disallowed).sum(dim=1).mean()
            total_loss = loss_i if total_loss is None else (total_loss + loss_i)
            n_terms += 1

        if total_loss is None or n_terms == 0:
            return torch.tensor(0.0, device=self.device)
        return total_loss / float(n_terms)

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
        # 파트 키: "U","V","s","router","classifier"
        all_parts = {"U","V","s","router","classifier"}
        group_allowed = {}
        for gname in set(cls_to_group) | set(policies.keys()):
            allowed = policies.get(gname, list(all_parts))
            group_allowed[gname] = set(allowed)
        # mid 그룹이 명시적으로 정책에 없으면 head와 동일한 규칙을 적용
        if ("mid" in group_allowed) and ("mid" not in (policies.keys() if isinstance(policies, dict) else [])):
            group_allowed["mid"] = set(group_allowed.get("head", set(all_parts)))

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
            if n.endswith(".U"): part = "U"
            elif n.endswith(".V"): part = "V"
            elif n.endswith(".s"): part = "s"
            elif ".router." in n: part = "router"
            if part is not None and part not in allowed_parts:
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
