import math
from typing import Optional, Union
from collections import OrderedDict
from functools import partial

from clip.model import CLIP
import torch
import torch.nn as nn
import torch.nn.functional as F

from clip.model import ModifiedResNet as CLIP_RN
from clip.model import VisionTransformer as CLIP_ViT
from clip.model import ResidualAttentionBlock as CLIP_Block

from timm.models.resnet import ResNet as TIMM_RN
from timm.models.vision_transformer import VisionTransformer as TIMM_ViT
from timm.models.vision_transformer import Block as TIMM_Block

from .modules import (
    NonHalfLayerNorm, NonHalfParameter, SSF, MaskedLinear,
    LoRA, MoELoRA, svd_init_lora, svd_init_moe_lora,
    SVDLoRA, svd_init_svd_lora,
    MoESVDLoRA, svd_init_moe_svd_lora,  # ← SVD-MoE를 쓸 경우 필요
    Adapter, AdaptFormer,  # ← Adapter 클래스들 추가
)
from .classifiers import *


def create_linear(weight: nn.Parameter, bias: nn.Parameter) -> nn.Linear:
    linear = nn.Linear(weight.shape[1], weight.shape[0])
    linear.weight = weight
    linear.bias = bias
    return linear


def convert_layernorm(ln: nn.LayerNorm) -> NonHalfLayerNorm:
    nonhalf_ln = NonHalfLayerNorm(ln.normalized_shape, ln.eps, ln.elementwise_affine, bias=(ln.bias is not None))
    if ln.weight is not None:
        nonhalf_ln.weight = NonHalfParameter(ln.weight.float())
    if ln.bias is not None:
        nonhalf_ln.bias = NonHalfParameter(ln.bias.float())
    return nonhalf_ln


def generate_mask(input, ratio, seed=None):
    # input: torch.Tensor
    generator = None
    if seed is not None:
        generator = torch.Generator(device=input.device).manual_seed(int(seed))

    num_params = input.numel()
    num_masked = int(num_params * ratio)

    masked_indexs = torch.randperm(
        num_params, generator=generator, device=input.device, dtype=torch.int64
    )[:num_masked]

    mask = torch.zeros(num_params, dtype=torch.bool, device=input.device)
    mask.scatter_(dim=0, index=masked_indexs, value=True)
    return mask.view(input.shape)


class PEFT_Attention(nn.Module):
    def __init__(self, in_proj: nn.Linear, out_proj: nn.Linear, num_heads: int, is_causal: bool = False):
        super().__init__()
        self.in_proj = in_proj
        self.out_proj = out_proj
        self.num_heads = num_heads
        self.is_causal = is_causal
    
        self.tuner = nn.Module()  # 모듈/파라미터 혼합 보관 컨테이너

    @property
    def embed_dim(self):
        return self.in_proj.weight.shape[1]

    @property
    def head_dim(self):
        return self.embed_dim // self.num_heads
    
    @property
    def dtype(self):
        return self.in_proj.weight.dtype

    @property
    def device(self):
        return self.in_proj.weight.device
    
    def add_lora(self, bottle_dim, targets=("q","v"), svd_init=False, svd_scale=1e-3,
                 impl: str = "ab", alpha: float = 1.0, svd_noise_std: float = 0.0,
                 svd_diag_only: bool = False, dropout: float = 0.0,
                 subtract_base: bool = False, subtract_with_alpha: bool = False): #subtract_base
        """
        impl:
          - "ab": 기존 LoRA(A,B)
          - "svd": SVDLoRA(U, s, V) 3-분리 파라미터
        dropout: LoRA 중간 활성화에 적용할 드롭아웃 비율
        """
        lora_dict = nn.ModuleDict({})

        if impl == "svd":
            # 각 q/k/v는 D->D
            if "q" in targets:
                lora_dict["q"] = SVDLoRA(self.embed_dim, self.embed_dim, r=bottle_dim, alpha=alpha,
                                         dtype=self.dtype, device=self.device, diag_only=svd_diag_only, dropout=dropout)
            if "k" in targets:
                lora_dict["k"] = SVDLoRA(self.embed_dim, self.embed_dim, r=bottle_dim, alpha=alpha,
                                         dtype=self.dtype, device=self.device, diag_only=svd_diag_only, dropout=dropout)
            if "v" in targets:
                lora_dict["v"] = SVDLoRA(self.embed_dim, self.embed_dim, r=bottle_dim, alpha=alpha,
                                         dtype=self.dtype, device=self.device, diag_only=svd_diag_only, dropout=dropout)

            if svd_init:
                W = self.in_proj.weight    # [3D, D]
                D = self.embed_dim
                if "q" in lora_dict:
                    svd_init_svd_lora(
                        lora_dict["q"],
                        W[:D, :].t(),
                        scale=svd_scale,
                        noise_std=svd_noise_std,
                        base_weight=(W[:D, :] if subtract_base else None),
                        subtract_with_alpha=subtract_with_alpha,
                    )
                if "k" in lora_dict:
                    svd_init_svd_lora(
                        lora_dict["k"],
                        W[D:2*D, :].t(),
                        scale=svd_scale,
                        noise_std=svd_noise_std,
                        base_weight=(W[D:2*D, :] if subtract_base else None),
                        subtract_with_alpha=subtract_with_alpha,
                    )
                if "v" in lora_dict:
                    svd_init_svd_lora(
                        lora_dict["v"],
                        W[2*D:3*D, :].t(),
                        scale=svd_scale,
                        noise_std=svd_noise_std,
                        base_weight=(W[2*D:3*D, :] if subtract_base else None),
                        subtract_with_alpha=subtract_with_alpha,
                    )
        elif impl == "ab":
            # 기존 LoRA(A,B) 클래스 사용 with SVD 초기화
            if "q" in targets:
                lora_dict["q"] = LoRA(self.embed_dim, bottle_dim, dtype=self.dtype, device=self.device, dropout=dropout)
            if "k" in targets:
                lora_dict["k"] = LoRA(self.embed_dim, bottle_dim, dtype=self.dtype, device=self.device, dropout=dropout)
            if "v" in targets:
                lora_dict["v"] = LoRA(self.embed_dim, bottle_dim, dtype=self.dtype, device=self.device, dropout=dropout)

            if svd_init:
                W = self.in_proj.weight    # [3D, D]
                D = self.embed_dim
                if "q" in lora_dict:
                    svd_init_lora(
                        lora_dict["q"],
                        W[:D, :].t(),
                        scale=svd_scale,
                        noise_std=svd_noise_std,
                        base_weight=(W[:D, :] if subtract_base else None),
                        subtract_with_alpha=subtract_with_alpha,
                    )
                if "k" in lora_dict:
                    svd_init_lora(
                        lora_dict["k"],
                        W[D:2*D, :].t(),
                        scale=svd_scale,
                        noise_std=svd_noise_std,
                        base_weight=(W[D:2*D, :] if subtract_base else None),
                        subtract_with_alpha=subtract_with_alpha,
                    )
                if "v" in lora_dict:
                    svd_init_lora(
                        lora_dict["v"],
                        W[2*D:3*D, :].t(),
                        scale=svd_scale,
                        noise_std=svd_noise_std,
                        base_weight=(W[2*D:3*D, :] if subtract_base else None),
                        subtract_with_alpha=subtract_with_alpha,
                    )
        else:
            raise ValueError(f"Unknown lora_impl: {impl}. Supported: 'svd', 'ab'")

        self.tuner.add_module("lora", lora_dict)

    def add_lora_moe(
        self,
        layers=None,           # layers: LoRA-MoE를 적용할 레이어 인덱스 리스트
        bottle_dim: int = 8,   # bottle_dim: LoRA 병목 차원
        num_experts: int = 4,  # experts: MoE 전문가 수
        top_k: Optional[int] = None, # top_k: 각 입력에 대해 선택할 전문가 수 (None이면 전체 전문가 사용)
        svd_init: bool = False,      # svd_init: SVD 초기화 사용 여부
        svd_scale: float = 1e-3,     # svd_scale: SVD 초기화 스케일
        impl: str = "svd",     
        svd_diag_only: bool = False,  # svd_diag_only: 대각 성분만 사용하는지 여부
        svd_noise_std: float = 0.0,   # svd_noise_std: SVD 초기화 시 추가할 노이즈 표준편차
        targets=("q", "v"),           # targets: LoRA-MoE를 적용할 대상 (q, k, v 중 선택)
        alpha: float = 1.0,           # alpha: LoRA 가중치 스케일
        same_lora: bool = False,      # 동일 LoRA 초기화 여부
        diag_jitter_std: float = 0.0001,  # diag_jitter_std: 대각 성분 잡음 표준편차
        svd_distribute: str = "interleave", # svd_distribute: SVD 분배 방식
        dropout: float = 0.0,         # dropout: LoRA-MoE 드롭아웃 비율
        router_type: str = "linear",        # router_type: 라우터 옵션 ('linear' | 'cosine' | 'svd')
        router_scale: float = 1.0,
        router_learn_scale: bool = False,
        router_rank: Optional[int] = None,   # router가 svd일 때 rank
        router_alpha: float = 1.0,           # router가 svd일 때 alpha(스케일)
        router_bias: bool = True,            # router가 svd일 때 bias 사용 여부
        **kwargs,                           # 여분 인자 안전 수용
    ):
        moe_dict = nn.ModuleDict({})
        D = self.embed_dim       # 임베딩 차원, RoLA Rank와 다름, LoRA : D->r->D
        W = self.in_proj.weight  # [3D, D], q:[0:D], k:[D:2D], v:[2*D:3*D]
        distribute = svd_distribute

        if impl == "svd":
            # t : q/k/v, sl : 슬라이스 (0:D, D:2D, 2D:3D)
            for t, sl in (("q", slice(0, D)), ("k", slice(D, 2*D)), ("v", slice(2*D, 3*D))):
                if t in targets:
                    moe = MoESVDLoRA(
                        D,
                        bottle_dim,
                        num_experts=num_experts,
                        top_k=top_k,
                        alpha=alpha,
                        dtype=self.dtype,
                        device=self.device,
                        diag_only=svd_diag_only,
                        expert_alphas=kwargs.get("expert_alphas", None),
                        expert_rs=kwargs.get("expert_rs", None),
                        dropout=dropout,
                    )
                    # 라우터 구성(모듈이 지원할 경우)
                    try:
                        router = RouterHead(
                            D, num_experts,
                            type=router_type,
                            scale=router_scale,
                            learn_scale=router_learn_scale,
                            rank=(int(router_rank) if router_rank is not None else None),
                            alpha=float(router_alpha),
                            bias=bool(router_bias),
                        )
                        # Place router on same device/dtype as attention weights
                        router = router.to(device=self.device, dtype=self.dtype)
                        if hasattr(moe, "set_router"):
                            moe.set_router(router)
                        elif hasattr(moe, "router"):
                            moe.router = router
                    except Exception:
                        pass

                    moe_dict[t] = moe
                    if svd_init:
                        svd_init_moe_svd_lora(
                            moe=moe,
                            W_in_out=W[sl, :].t(),
                            scale=svd_scale,
                            noise_std=svd_noise_std,
                            distribute=distribute,
                            base_weight=W[sl, :],
                            subtract_strategy=kwargs.get("subtract_strategy", "mean"),
                            same_lora=same_lora,
                            diag_jitter_std=diag_jitter_std,
                            same_pick_stride=kwargs.get("same_pick_stride", 1),
                            same_pick_offset=kwargs.get("same_pick_offset", 0),
                            same_pick_wrap=kwargs.get("same_pick_wrap", True),
                        )

        elif impl == "ab":
            for t, sl in (("q", slice(0, D)), ("k", slice(D, 2*D)), ("v", slice(2*D, 3*D))):
                if t in targets:
                    moe = MoELoRA(D, bottle_dim, num_experts=num_experts, top_k=top_k, alpha=alpha,
                                  dtype=self.dtype, device=self.device)
                    # 라우터 구성(모듈이 지원할 경우)
                    try:
                        router = RouterHead(
                            D, num_experts,
                            type=router_type,
                            scale=router_scale,
                            learn_scale=router_learn_scale,
                            rank=(int(router_rank) if router_rank is not None else None),
                            alpha=float(router_alpha),
                            bias=bool(router_bias),
                        )
                        router = router.to(device=self.device, dtype=self.dtype)
                        if hasattr(moe, "set_router"):
                            moe.set_router(router)
                        elif hasattr(moe, "router"):
                            moe.router = router
                    except Exception:
                        pass

                    moe_dict[t] = moe
                    if svd_init:
                        # 단일형 초기화 예시(필요시 맞게 조정)
                        svd_init_svd_lora(
                            moe.lora,
                            W_in_out=W[sl, :].t(),
                            scale=svd_scale,
                            noise_std=svd_noise_std,
                            base_weight=W[sl, :],
                        )
        else:
            raise ValueError(f"Unknown impl: {impl}")

        self.tuner.add_module("lora", moe_dict)

    def add_ssf(self):
        ssf = nn.ModuleDict({
            "in_proj": SSF(self.in_proj.weight.shape[0], dtype=self.dtype, device=self.device),
            "out_proj": SSF(self.out_proj.weight.shape[0], dtype=self.dtype, device=self.device),
        })
        self.tuner.add_module("ssf", ssf)

    # 블록의 선형층 (in_proj/out_proj)에 무작위 마스크를 씌워 학습될 파라미터 일부만 업데이트 되도록 만드는 코드
    def add_aft(self, ratio, seed=None):
        _generate_mask = partial(generate_mask, ratio=ratio, seed=seed)
        aft = nn.ModuleDict({
            "in_proj": MaskedLinear(self.in_proj.weight, self.in_proj.bias, _generate_mask(self.in_proj.weight), _generate_mask(self.in_proj.bias)),
            "out_proj": MaskedLinear(self.out_proj.weight, self.out_proj.bias, _generate_mask(self.out_proj.weight), _generate_mask(self.out_proj.bias)),
        })
        self.tuner.add_module("aft", aft)

    def forward(self, x: torch.Tensor):
        L, N, D = x.shape
        # hasattr : 객체가 특정 속성(메서드, 변수 등)을 가지고 있는지 확인 (있으면 True, 없으면 False)
        if hasattr(self.tuner, "aft") and hasattr(self.tuner.aft, "in_proj"):
            qkv = self.tuner.aft.in_proj(x)
        else:
            qkv = self.in_proj(x)
        
        q, k, v = qkv.chunk(3, dim=-1)

        if hasattr(self.tuner, "lora") and hasattr(self.tuner.lora, "q"):
            q = q + self.tuner.lora.q(x) 
        if hasattr(self.tuner, "lora") and hasattr(self.tuner.lora, "k"):
            k = k + self.tuner.lora.k(x) # LoRA 모듈의 forward 메서드 호출 + tuner에 저장하여 학습 파라미터로
        if hasattr(self.tuner, "lora") and hasattr(self.tuner.lora, "v"):
            v = v + self.tuner.lora.v(x) # LoRA 모듈의 forward 메서드 호출 + tuner에 저장하여 학습 파라미터로

        if hasattr(self.tuner, "ssf") and hasattr(self.tuner.ssf, "in_proj"):
            qkv = torch.cat([q, k, v], dim=-1)
            qkv = self.tuner.ssf.in_proj(qkv)
            q, k, v = qkv.chunk(3, dim=-1)
        
        q = q.reshape(L, N * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.reshape(L, N * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.reshape(L, N * self.num_heads, self.head_dim).transpose(0, 1)
        x = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        x = x.transpose(0, 1).reshape(L, N, D)

        if hasattr(self.tuner, "aft") and hasattr(self.tuner.aft, "out_proj"):
            x = self.tuner.aft.out_proj(x)
        else:
            x = self.out_proj(x)
        
        if hasattr(self.tuner, "ssf") and hasattr(self.tuner.ssf, "out_proj"):
            x = self.tuner.ssf.out_proj(x)
        
        return x


class PEFT_MLP(nn.Module):
    def __init__(self, in_proj: nn.Linear, act_layer: nn.Module, out_proj: nn.Linear):
        super().__init__()
        self.in_proj = in_proj # Linear, 입력 차원을 임베딩 차원으로 변환
        self.act_layer = act_layer # Activation Layer
        self.out_proj = out_proj # Linear, 임베딩 차원을 출력 차원으로 변환

        self.tuner = nn.Module()

    @property
    def embed_dim(self):
        return self.in_proj.weight.shape[1]

    @property
    def dtype(self):
        return self.in_proj.weight.dtype

    @property
    def device(self):
        return self.in_proj.weight.device

    def add_adapter(self, bottle_dim):
        self.tuner.add_module("adapter", Adapter(self.embed_dim, bottle_dim, dtype=self.dtype, device=self.device))  # to be optimized

    def add_ssf(self):
        self.tuner.add_module("ssf", nn.ModuleDict({
             "in_proj": SSF(self.in_proj.weight.shape[0], dtype=self.dtype, device=self.device),
             "out_proj": SSF(self.out_proj.weight.shape[0], dtype=self.dtype, device=self.device),
        }))  # to be optimized

    def add_aft(self, ratio, seed=None):
        _generate_mask = partial(generate_mask, ratio=ratio, seed=seed)

        self.tuner.add_module("aft", nn.ModuleDict({
             "in_proj": MaskedLinear(self.in_proj.weight, self.in_proj.bias, _generate_mask(self.in_proj.weight), _generate_mask(self.in_proj.bias)),
             "out_proj": MaskedLinear(self.out_proj.weight, self.out_proj.bias, _generate_mask(self.out_proj.weight), _generate_mask(self.out_proj.bias)),
        }))  # to be optimized

    def forward(self, x: torch.Tensor):
        if hasattr(self.tuner, "aft") and hasattr(self.tuner.aft, "in_proj"):
            x = self.tuner.aft.in_proj(x)
        else:
            x = self.in_proj(x)
        
        if hasattr(self.tuner, "ssf") and hasattr(self.tuner.ssf, "in_proj"):
            x = self.tuner.ssf.in_proj(x)

        x = self.act_layer(x)

        if hasattr(self.tuner, "aft") and hasattr(self.tuner.aft, "out_proj"):
            x = self.tuner.aft.out_proj(x)
        else:
            x = self.out_proj(x)

        if hasattr(self.tuner, "ssf") and hasattr(self.tuner.ssf, "out_proj"):
            x = self.tuner.ssf.out_proj(x)
        
        if hasattr(self.tuner, "adapter"):
            x = x + self.tuner.adapter(x)
        
        return x


class RouterHead(nn.Module):
    """
    Expert 라우팅 헤드
    - type='linear': y = x @ W^T + b
    - type='cosine': y = scale * cos_norm(x, W)  (W는 expert 프로토타입)
    - type='svd':    y = SVDLoRA(x; rank=r, alpha) + b  (저랭크 라우터)
    """
    def __init__(self, in_dim: int, n_experts: int, type: str = "linear",
                 scale: float = 1.0, learn_scale: bool = False, bias: bool = True,
                 rank: int = None, alpha: float = 1.0):
        super().__init__()
        self.type = type.lower()
        self.in_dim = in_dim
        self.n_experts = n_experts
        self._bias_flag = bool(bias)

        if self.type == "linear":
            # Ensure router linear is created on the same device/dtype as inputs later
            self.linear = nn.Linear(in_dim, n_experts, bias=bias)

        elif self.type == "cosine":
            # Match dtype/device lazily; real placement will be aligned by parent .to(device)
            self.weight = nn.Parameter(torch.empty(n_experts, in_dim))
            nn.init.normal_(self.weight, std=0.02)
            if learn_scale:
                self.scale = nn.Parameter(torch.tensor(float(scale)))
            else:
                self.register_buffer("scale", torch.tensor(float(scale)))

        elif self.type == "svd":
            # rank must be provided and >= 1
            if rank is None or int(rank) <= 0:
                raise ValueError("RouterHead(type='svd') requires a positive 'rank'.")
            # Use SVDLoRA(in_dim -> n_experts)
            self.svd = SVDLoRA(in_dim, n_experts, r=int(rank), alpha=float(alpha))
            # Optional bias to match linear head API
            if bias:
                self.bias = nn.Parameter(torch.zeros(n_experts))
            else:
                self.register_parameter("bias", None)
        else:
            raise ValueError(f"Unknown router type: {type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., in_dim)
        if self.type == "linear":
            # Safety: move router to input device if mismatched (avoids cpu/cuda mix)
            if self.linear.weight.device != x.device:
                self.linear = self.linear.to(x.device)
            return self.linear(x)

        if self.type == "cosine":
            # Safety for cosine router as well
            if self.weight.device != x.device:
                self.weight = nn.Parameter(self.weight.to(x.device))
                if hasattr(self, "scale") and isinstance(self.scale, torch.Tensor) and self.scale.device != x.device:
                    self.scale = nn.Parameter(self.scale.to(x.device)) if self.scale.requires_grad else self.scale.to(x.device)
            w = F.normalize(self.weight, dim=-1)              # (E, C)
            x_n = F.normalize(x, dim=-1)                      # (..., C)
            logits = self.scale * x_n.matmul(w.t())           # (..., E)
            return logits

        # svd router
        out = self.svd(x)  # (..., E)
        if getattr(self, "bias", None) is not None:
            out = out + self.bias
        return out


class PEFT_Block(nn.Module):
    def __init__(self, block: Union[CLIP_Block, TIMM_Block], is_causal=False, norm_first=True):
        super().__init__()

        if isinstance(block, CLIP_Block):
            # 첫번째 norm을 layernorm으로 변환하여 저장
            self.norm1 = convert_layernorm(block.ln_1) 
            # Block의 attn layer를 PEFT_Attention으로 변환하여 저장, 가중치는 그대로 이용
            # block.attn.in_proj_weight, block.attn.in_proj_bias 은 backborn에서 정의
            self.attn = PEFT_Attention(
                in_proj=create_linear(block.attn.in_proj_weight, block.attn.in_proj_bias),
                out_proj=block.attn.out_proj,
                num_heads=block.attn.num_heads,
                is_causal=is_causal,
            )
            self.norm2 = convert_layernorm(block.ln_2)
            self.mlp = PEFT_MLP(
                in_proj=block.mlp[0],
                act_layer=block.mlp[1],
                out_proj=block.mlp[2],
            )

        elif isinstance(block, TIMM_Block):
            self.norm1 = convert_layernorm(block.norm1)
            self.attn = PEFT_Attention(
                in_proj=block.attn.qkv,
                out_proj=block.attn.proj,
                num_heads=block.attn.num_heads,
                is_causal=is_causal,
            )
            self.norm2 = convert_layernorm(block.norm2)
            self.mlp = PEFT_MLP(
                in_proj=block.mlp.fc1,
                act_layer=block.mlp.act,
                out_proj=block.mlp.fc2,
            )

        else:
            raise TypeError

        self.norm_first = norm_first

        self.tuner = nn.ModuleDict({
            "attn": self.attn.tuner,
            "mlp": self.mlp.tuner,
        })
    
    @property
    def embed_dim(self):
        return self.attn.embed_dim

    @property
    def dtype(self):
        return self.attn.dtype

    @property
    def device(self):
        return self.attn.device
    
    def unfreeze_params(self):
        for name, param in self.named_parameters():
            self.tuner[name.replace(".", "_")] = param  # to be optimized
    
    def unfreeze_bias(self):
        for name, param in self.named_parameters():
            if name.endswith("bias"):
                self.tuner[name.replace(".", "_")] = param  # to be optimized

    def add_learnable_prompt(self, prompt_len=0):
        prompt = nn.Parameter(torch.empty(prompt_len, self.embed_dim, dtype=self.dtype, device=self.device))
        nn.init.normal_(prompt, std=0.02)
        self.tuner.register_parameter("prompt", prompt)

    # LoRA (MoE 포함) 추가를 Attention에 위임
    def add_lora_moe(self, *args, **kwargs):
        # 블록의 attn 모듈로 그대로 위임
        attn = self.attn if hasattr(self, "attn") else self.attention
        return attn.add_lora_moe(*args, **kwargs)

    # 비-MoE LoRA도 동일 패턴으로 위임
    def add_lora(self, **kwargs):
        attn = getattr(self, "attn", None) or getattr(self, "attention", None)
        if attn is None:
            raise AttributeError("PEFT_Block에 attention 모듈이 없습니다(attn/attention).")
        if not hasattr(attn, "add_lora"):
            raise AttributeError("Attention 모듈에 add_lora가 없습니다.")
        return attn.add_lora(**kwargs)

    def add_adapter(self, bottle_dim):
        self.mlp.add_adapter(bottle_dim)
    
    def add_adaptformer(self, bottle_dim):
        self.tuner["adaptformer"] = AdaptFormer(self.embed_dim, bottle_dim, dtype=self.dtype, device=self.device)  # to be optimized

    def add_ssf(self):
        self.attn.add_ssf() # PEFT_Attention에서 정의된 메서드 호출
        self.mlp.add_ssf() # PEFT_MLP에서 정의된 메서드 호출

    def add_aft(self, ratio, loc="mlp", seed=None):
        if loc in ("attn", "all"):
            self.attn.add_aft(ratio, seed)
        if loc in ("mlp", "all"):
            self.mlp.add_aft(ratio, seed)
        
    def forward(self, x): # 하나의 Block Forward 연산
        L, N, D = x.shape

        # tuner에 prompt가 등록되어 있는 경우
        if hasattr(self.tuner, "prompt"):
            # 입력 시퀀스 길이를 가져온다.
            raw_seq_len = self.raw_input_shape[0]
            prefix = x[:1, :, :] # 입력 시퀀스의 첫번째 토큰
            suffix = x[-(raw_seq_len-1):, :, :] # 입력 시퀀스의 나머지 토큰
            prompt = self.tuner.prompt.unsqueeze(1).expand(-1, N, -1) # 배치크기에 맞게 확장, shape : (prompt_len, N, D)
            x = torch.cat([prefix, prompt, suffix], dim= 0) # 첫번째 클래스 토큰 (prefix) 사이에 학습 가능한 prompt를 삽입
            
        ###############################
        ## Multi-Head Self-Attention ##
        ###############################
        identity = x

        if self.norm_first:
            x = self.norm1(x)
            
        # self.attn은 PEFT_Attention 인스턴스이다.
        # PEFT_Attention의 forward 메서드 호출, LoRA 부착가능 
        # LIFT 논문에서는 SSF, AFT 등이 적용된 Attention 연산 수행
        x = self.attn(x) 
        
        x = identity + x

        if not self.norm_first:
            x = self.norm1(x)

        ##########################
        ## Feed-Forward Network ##
        ##########################
        identity = x

        if self.norm_first:
            x = self.norm2(x)
        
        x = self.mlp(x)
        
        if hasattr(self.tuner, "adaptformer"):
            x = x + self.tuner.adaptformer(identity)

        x = identity + x

        if not self.norm_first:
            x = self.norm2(x)
        
        return x
        

class PEFT_Transformer(nn.Module): # CLIP일 경우, model의 resblocks가 blocks로 들어온다.
    def __init__(self, blocks: nn.Sequential, **kwargs): 
        super().__init__()
        self.blocks = nn.ModuleList([PEFT_Block(block, **kwargs) for block in blocks]) # PEFT_Block로 초기화
        # 각 블록의 tuner를 모아서 ModuleDict로 저장
        self.tuner = nn.ModuleDict({
            "blocks": nn.ModuleList([block.tuner for block in self.blocks])
        })

    @property
    def dtype(self):
        return self.blocks[0].dtype

    @property
    def device(self):
        return self.blocks[0].device
    
    def unfreeze_params(self, layers=None):
        for i in layers:
            self.blocks[i].unfreeze_params()

    def unfreeze_bias(self, layers=None):
        for i in layers:
            self.blocks[i].unfreeze_bias()

    def add_learnable_prompt(self, layers=None, **kwargs):
        for i in layers:
            self.blocks[i].add_learnable_prompt(**kwargs)

    # PEFT_Block의 add_lora 메서드 호출 (PEFT_Attention에서 정의된 add_lora가 모든 블록에서 실행된다)
    def add_lora(self, layers=None, **kwargs):
        for i in layers:
            self.blocks[i].add_lora(**kwargs) 

    def add_adapter(self, layers=None, **kwargs):
        for i in layers:
            self.blocks[i].add_adapter(**kwargs)
    
    def add_adaptformer(self, layers=None, **kwargs):
        for i in layers:
            self.blocks[i].add_adaptformer(**kwargs)

    def add_ssf(self, layers=None, **kwargs):
        for i in layers:
            self.blocks[i].add_ssf(**kwargs)

    def add_aft(self, layers=None, **kwargs):
        for i in layers:
            self.blocks[i].add_aft(**kwargs)
            
    # 순서 
    # Trainer.py : _encoder.add_lora_moe()  
    # PEFT_Transformer : add_lora_moe() 
    # PEFT_Block : add_lora_moe() 
    # PEFT_Attention : add_lora_moe()
    def add_lora_moe(self, layers=None, **kwargs):
        for i in layers:
            self.blocks[i].add_lora_moe(**kwargs)
    
    def forward(self, x, **kwargs):
        raw_input_shape = torch.tensor(x.shape) # 입력 텐서의 원래 형태 저장
        for block in self.blocks: 
            # register_buffer : 모델의 일부로 저장되지만 학습되지 않는 텐서를 등록
            block.register_buffer("raw_input_shape", raw_input_shape, persistent=False) 
            # block 순차적으로 진행, Block 초기화를 PEFT_Transformer으로 함)
            x = block(x, **kwargs) # PEFT_Block의 forward 메서드 호출
        return x 

class PEFT_ViT(PEFT_Transformer): # PEFT_Transformer 상속 (blocks 정의는 PEFT_Transformer에 있다.)
    def __init__(self, model: Union[CLIP_ViT, TIMM_ViT]):

        if isinstance(model, CLIP_ViT):
            # model.transformer.resblocks 을 PEFT_Transformer의 blocks로 사용
            super().__init__(model.transformer.resblocks) 
            self.patch_embedding = model.conv1
            self.class_embedding = model.class_embedding
            self.positional_embedding = model.positional_embedding
            self.norm_pre = convert_layernorm(model.ln_pre)
            self.norm_post = convert_layernorm(model.ln_post)
    
        elif isinstance(model, TIMM_ViT):
            super().__init__(model.blocks)
            self.patch_embedding = model.patch_embed.proj
            self.class_embedding = model.cls_token
            self.positional_embedding = model.pos_embed
            self.norm_pre = nn.Identity()
            self.norm_post = convert_layernorm(model.norm)

        else:
            raise TypeError
    
    @property
    def embed_dim(self):
        return self.patch_embedding.weight.shape[0]

    def forward(self, image):
        # ViT 입력 형태로 변환
        x = self.patch_embedding(image.type(self.dtype))  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        # 클래스 임베딩 토큰 추가
        x = torch.cat([self.class_embedding.type(x.dtype).expand(x.shape[0], 1, -1), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        # 패치 순서 정보 더함
        x = x + self.positional_embedding.type(x.dtype)
        # 전처리 norm, Layer_norm
        x = self.norm_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND (length, batch, dim)
        # PEFT_Transformer로 formard를 상속받기 때문에 ViT 블록들을 순차적으로 진행
        x = super().forward(x) # PEFT_Transformer의 forward 메서드 호출, 각 Blocks을 PEFT_Block으로 초기화
        x = x.permute(1, 0, 2)  # LND -> NLD (batch, length, dim)

        x = self.norm_post(x)[:, 0, :]  # layer norm

        return x


class PEFT_Text(PEFT_Transformer):
    def __init__(self, model: Union[CLIP]):

        if isinstance(model, CLIP):
            super().__init__(model.transformer.resblocks, is_causal=True) # PEFT_Transformer
            self.token_embedding = model.token_embedding
            self.positional_embedding = model.positional_embedding
            self.norm_final = convert_layernorm(model.ln_final)
        
        else:
            raise TypeError
    
    @property
    def embed_dim(self):
        return self.token_embedding.weight.shape[1]
    
    def _get_context_indices(self, text, relative_loc):
        sot_idx, eot_idx = 0, text.argmax(dim=-1, keepdim=True)
        txt_len = eot_idx - (sot_idx + 1)  # [batch_size, 1] or [1]
        absolute_idx = relative_loc % txt_len + (sot_idx + 1)  # [batch_size, ctx_len] or [ctx_len]
        return absolute_idx
    
    def add_learnable_context(self, ctx_loc, init_text=None):
        """ ctx_loc: the relative location of context in the text.
        For example, ctx_loc = [0, 1, -2, -1] means the "X" in "X X {} X X" is the learned context.
        """
        ctx_len = len(ctx_loc)
        ctx_vector = nn.Parameter(torch.empty(ctx_len, self.embed_dim, dtype=self.dtype, device=self.device))
        ctx_loc = torch.tensor(ctx_loc, dtype=torch.int64, device=self.device)

        if init_text is None:
            nn.init.normal_(ctx_vector, std=0.02)
        else:
            ctx_idx = self._get_context_indices(init_text, ctx_loc)
            with torch.no_grad():
                x = self.token_embedding(init_text).type(self.dtype)  # [seq_len]
            ctx_vector.data = x[ctx_idx]
        
        self.tuner["ctx"] = ctx_vector  # to be optimized
        self.register_buffer("ctx_loc", ctx_loc)

    def forward(self, text):
        """ text: the tokenized text, shape=[batch_size, seq_len=77],
        e.g. [[49406 (sot), 1981, 269, 49407 (eot), 0, 0, ... 0]]
        """
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, seq_len, embed_dim]

        # learnable context
        if hasattr(self.tuner, "ctx"):
            ctx_idx = self._get_context_indices(text, self.ctx_loc)
            # replace the original context with learnable context
            x[torch.arange(x.shape[0]).unsqueeze(1).expand_as(ctx_idx), ctx_idx] = self.tuner.ctx.expand(x.shape[0], -1, -1)

        x = x + self.positional_embedding.type(self.dtype)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = super().forward(x) # PEFT_Transformer의 forward 메서드 호출, 각 Blocks을 PEFT_Block으로 초기화
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.norm_final(x).type(self.dtype)

        eot_offset = x.shape[1] - text.shape[1]

        # x.shape = [batch_size, seq_len, transformer.width]
        # take feature from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1) + eot_offset]

        return x


class PEFT_RN(nn.Module):
    def __init__(self, model: Union[CLIP_RN, TIMM_RN]):
        super().__init__()

        if isinstance(model, CLIP_RN):
            self.stem = nn.Sequential(OrderedDict({
                "conv1": model.conv1, "bn1": model.bn1, "relu1": model.relu1,
                "conv2": model.conv2, "bn2": model.bn2, "relu2": model.relu2,
                "conv3": model.conv3, "bn3": model.bn3, "relu3": model.relu3,
                "avgpool": model.avgpool,
            }))
            self.blocks = nn.Sequential(
                *model.layer1,
                *model.layer2,
                *model.layer3,
                *model.layer4,
            )
            self.global_pool = model.attnpool
            self.embed_dim = model.output_dim
        
        elif isinstance(model, TIMM_RN):
            self.stem = nn.Sequential(OrderedDict({
                "conv1": model.conv1, "bn1": model.bn1, "act1": model.act1,
                "maxpool": model.maxpool,
            }))
            self.blocks = nn.Sequential(
                *model.layer1,
                *model.layer2,
                *model.layer3,
                *model.layer4,
            )
            self.global_pool = model.global_pool
            self.embed_dim = model.num_features

        else:
            raise TypeError

        self.tuner = nn.ParameterDict({
            "blocks": nn.ParameterDict()
        })

    @property
    def dtype(self):
        return self.stem[0].weight.dtype

    @property
    def device(self):
        return self.stem[0].weight.device
    
    def unfreeze_params(self, **kwargs):
        for name, param in self.blocks.named_parameters():
            self.tuner["blocks"][name.replace(".", "_")] = param  # to be optimized
    
    def unfreeze_bias(self, **kwargs):
        for name, param in self.blocks.named_parameters():
            if name.endswith("bias"):
                self.tuner["blocks"][name.replace(".", "_")] = param  # to be optimized
    
    def unfreeze_bn(self, **kwargs):
        for name, module in self.blocks.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                self.tuner["blocks"][name.replace(".", "_")] = module  # to be optimized

    def add_ssf(self, **kwargs):
        self.tuner["ssf"] = SSF(self.embed_dim, dtype=self.dtype, device=self.device)  # to be optimized

    def forward(self, image):
        x = image.type(self.dtype)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.global_pool(x)
        
        if hasattr(self.tuner, "ssf"):
            x = self.tuner.ssf(x, dim=1)

        return x


class PEFT_Model(nn.Module):
    def __init__(self, model: Union[CLIP, TIMM_ViT]):
        super().__init__()

        if isinstance(model, CLIP):
            if isinstance(model.visual, CLIP_ViT): # 시각 인코더가 ViT인 경우
                # PEFT_Model init -> PEFT_ViT init -> 상속받은 PEFT_Transformer의 PEFT_Blocks init -> PEFT_Attention init
                self.image_encoder = PEFT_ViT(model.visual) # ViT 모델에 대한 PEFT 적용
                
                # ViT 모델의 프로젝션 레이어, 가중치는 CLIP 모델에서 가져옴
                # 이미지 임베딩 벡터를 선형 변환 (Projection)하여 텍스트 임베딩 벡터와 크기를    
                self.image_proj = model.visual.proj # ViT 모델의 프로젝션 레이어
            elif isinstance(model.visual, CLIP_RN): # 시각 인코더가 ResNet인 경우
                self.image_encoder = PEFT_RN(model.visual)
           
            # 아래 내용은 use_classifier=Ture인 경우 미사용 (필요없다)
            # 텍스트 인코더는 PEFT_Text로 초기화
            self.text_encoder = PEFT_Text(model)
            # 텍스트 임베딩 벡터를 선형 변환 (Projection)하여 이미지 임베딩 벡터와 크기를 맞춤
            self.text_proj = model.text_projection
            # Cross entropy loss의 스케일링 파라미터
            # logit_scale은 작아질 수록, softmax가 뾰족해짐
            # logit_scale 을 long_tail 문제를 해결하기 위하여, 제약하는 것도 필요해 보임
            self.logit_scale = model.logit_scale # classifier을 사용시 필요 없다
                    
        elif isinstance(model, TIMM_ViT):
            self.image_encoder = PEFT_ViT(model)
        elif isinstance(model, TIMM_RN):
            self.image_encoder = PEFT_RN(model)
        
        else:
            raise TypeError

        # 모듈을 담기 위해 ModuleDict 사용(분류기/어댑터/LoRA 등 보관)
        self.tuner = nn.ModuleDict({
            "image_encoder": self.image_encoder.tuner,
        })
        if hasattr(self, "text_encoder"):
            self.tuner["text_encoder"] = self.text_encoder.tuner
    
    @property
    def dtype(self):
        return self.image_encoder.dtype
    
    @property
    def device(self):
        return self.image_encoder.device

    def unfreeze_image_proj(self):
        self.tuner["image_proj"] = self.image_proj  # to be optimized
    
    def unfreeze_text_proj(self):
        self.tuner["text_proj"] = self.text_proj  # to be optimized
    
    def unfreeze_logit_scale(self):
        self.tuner["logit_scale"] = self.logit_scale  # to be optimized
    
    def add_clip_adapter(self, bottle_dim, image=True, text=True):
        if image:
            self.tuner["image_adapter"] = Adapter(self.image_proj.shape[1], bottle_dim=bottle_dim, dtype=self.dtype, device=self.device)
        if text:
            self.tuner["text_adapter"] = Adapter(self.text_proj.shape[1], bottle_dim=bottle_dim, dtype=self.dtype, device=self.device)


    # 챗지피티 수정 권유
    def add_classifier(self, kind: str, num_classes: int, scale: float = 1.0):
        emb_dim = self.image_encoder.embed_dim
        if kind == "linear":
            head = nn.Linear(emb_dim, num_classes, bias=False)
        elif kind == "cosine":
            head = CosineClassifier(emb_dim, num_classes, scale)
        else:
            raise ValueError(f"Unknown classifier kind: {kind}")
        # 1) 디바이스/정밀도 맞추기
        head = head.to(device=self.device, dtype=self.dtype)
        # 동일 모듈을 여러 경로에서 참조
        self.classifier = head
        if hasattr(self, "image_encoder"):
            self.image_encoder.classifier = head
        # tuner에도 등록(옵티마이저/체크포인트 편의)
        self.tuner["classifier"] = head

    def init_classifier_weight(self, class_features, feature_modality):
        if feature_modality == "text":
            class_features = F.normalize(class_features @ self.text_proj.data)
            if hasattr(self, "image_proj"):
                class_features = F.normalize(class_features @ self.image_proj.data.t())
        elif feature_modality == "image":
            class_features = F.normalize(class_features)
        else:
            raise ValueError
        self.classifier.weight.data = class_features


    # Model의 forward 메서드
    def forward(self, image, text=None, is_text_feature=False, use_classifier=False, return_feature=False):
        image_feature = self.image_encoder(image) # PEFT_ViT(model.visual) forward

        if return_feature:
            return image_feature
        
        if use_classifier: # 분류기 사용 
            logit = self.classifier(image_feature)
            
        else: # 분류기 미사용 기본 CLIP의 분류 방법 (유사도 계산)
            if hasattr(self, "image_proj"):
                image_feature = image_feature @ self.image_proj

            text_feature = text if is_text_feature else self.text_encoder(text)
            text_feature = text_feature @ self.text_proj # 텍스트 임베딩 벡터를 선형 변환 (Projection)

            # 만약 파인튜닝된 어뎁터가 있을 경우 연산
            if hasattr(self.tuner, "image_adapter"):
                image_feature = image_feature + self.tuner.image_adapter(image_feature)
            if hasattr(self.tuner, "text_adapter"):
                text_feature = text_feature + self.tuner.text_adapter(text_feature)
            # logit_scale.exp() = exp(logit_scale) : 스케일링 파라미터
                # softmax(z+c) = softmax(z)
                # softmax(cz) <> softmax(z) c 가 클수록 날카로워짐
            # F.normalize : 길이가 1인 벡터로 정규화
            # @ : 행렬 곱 연산
            # exp^(logit_scale) * (||image_feature||=1) @ (||text_feature||=1).t()
            logit = self.logit_scale.exp() * F.normalize(image_feature) @ F.normalize(text_feature).t()
    
        return logit

    def convert_to_fp16(self):
        """Convert applicable model parameters to fp16"""
        
        def _apply_fn(module: torch.nn.Module, fn, skipped_type=()):
            for child in module.children():
                if isinstance(child, skipped_type):
                    continue
                _apply_fn(child, fn, skipped_type)

            module._apply(fn, recurse=False)
        
        fn = lambda t: t.half() if t.is_floating_point() else t
        _apply_fn(self, fn, skipped_type=(NonHalfLayerNorm))


def debug_check_base_trainable(m):
    """기본(베이스) 파라미터가 학습 대상인지 간단 점검."""
    model_ref = m.module if hasattr(m, "module") else m
    any_base_trainable = any(
        p.requires_grad for n, p in model_ref.named_parameters()
        if (".lora." not in n and ".router." not in n and "classifier" not in n)
    )
    print("base trainable? ->", any_base_trainable)  # False가 정상

# ↓ 아래 임포트 시점 실행 코드는 제거하세요
# model_ref = model.module if hasattr(model, "module") else model
# any_base_trainable = any(
#     p.requires_grad for n,p in model_ref.named_parameters()
#     if (".lora." not in n and ".router." not in n and "classifier" not in n)
# )
# print("base trainable? ->", any_base_trainable)  # False가 정상

