import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class NonHalfParameter(nn.Parameter):
    def half(self):
        return self


class NonHalfLayerNorm(nn.LayerNorm):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, bias=True, device=None):
        super().__init__(normalized_shape, eps, elementwise_affine, bias, device, dtype=torch.float32)
        if self.weight is not None:
            self.weight = NonHalfParameter(self.weight)
        if self.bias is not None:
            self.bias = NonHalfParameter(self.bias)
    
    def forward(self, input: torch.Tensor):
        return super().forward(input.type(torch.float32)).type(input.dtype)


class LoRA(nn.Module):
    def __init__(self, in_dim, bottle_dim, out_dim=None, dtype=None, device=None, dropout=0.0):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim

        self.down = nn.Parameter(torch.zeros(in_dim, bottle_dim, dtype=dtype, device=device))
        self.up = nn.Parameter(torch.zeros(bottle_dim, out_dim, dtype=dtype, device=device))
        self.scale = 1.0 / bottle_dim
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        nn.init.zeros_(self.up)

    def forward(self, x):
        x = x @ self.down
        x = self.dropout(x)  # 중간 활성화에 드롭아웃 적용, 일반적인 방법은 아니다?
        x = x @ self.up
        x = x * self.scale
        return x


class Adapter(nn.Module):
    def __init__(self, in_dim, bottle_dim, out_dim=None, dtype=None, device=None):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        
        self.norm = NonHalfLayerNorm(in_dim, device=device)
        self.down = nn.Linear(in_dim, bottle_dim, dtype=dtype, device=device)
        self.act = nn.ReLU(inplace=True)
        self.up = nn.Linear(bottle_dim, out_dim, dtype=dtype, device=device)

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
    
    def forward(self, x):
        x = self.norm(x)
        x = self.down(x)
        x = self.act(x)
        x = self.up(x)
        return x


class AdaptFormer(Adapter):
    def __init__(self, in_dim, bottle_dim, out_dim=None, dtype=None, device=None):
        super().__init__(in_dim, bottle_dim, out_dim=out_dim, dtype=dtype, device=device)
        self.scale = nn.Parameter(torch.ones([], dtype=dtype, device=device))

    def forward(self, x):
        x = super().forward(x)
        x = x * self.scale
        return x


class SSF(nn.Module):
    def __init__(self, in_dim, dtype=None, device=None):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(in_dim, dtype=dtype, device=device))
        self.shift = nn.Parameter(torch.empty(in_dim, dtype=dtype, device=device))
        nn.init.normal_(self.scale, mean=1.0, std=0.02)
        nn.init.normal_(self.shift, std=0.02)

    def forward(self, x, dim=-1):
        x = x.transpose(dim, -1)
        x = x * self.scale + self.shift
        x = x.transpose(dim, -1)
        return x

class MaskedParameter(nn.Module):
    def __init__(self, input, mask):
        super().__init__()
        self.optimized_params = nn.Parameter(torch.masked_select(input, mask=mask).detach())
        self.register_buffer("mask", mask, persistent=True)  # saved in state_dict
        self.register_buffer("input", input, persistent=False)  # not saved in state_dict
    
    def forward(self):
        return torch.masked_scatter(self.input, mask=self.mask, source=self.optimized_params)


class MaskedLinear(nn.Module):
    def __init__(self, weight, bias, weight_mask, bias_mask):
        super().__init__()
        self.masked_weight = MaskedParameter(weight, weight_mask)
        self.masked_bias = MaskedParameter(bias, bias_mask)
    
    def forward(self, x):
        return F.linear(x, self.masked_weight(), self.masked_bias())

class MoELoRA(nn.Module):
    def __init__(self, in_dim, r, num_experts=4, top_k=None, alpha=1.0, dtype=None, device=None):
        super().__init__()
        self.in_dim = in_dim  # 입력 차원
        self.r = r            # LoRA RANK
        self.num_experts = num_experts  # LoRA expert 개수
        self.top_k = top_k              # 라우팅 상위 k
        self.scale = alpha  / max(1, r)  # LoRA 기본 스케일, PISSA 기반이므로 사용하지 않는다

        # experts: LoRA(A,B) 쌍을 expert 수만큼
        self.A = nn.ModuleList([nn.Linear(in_dim, r, bias=False, dtype=dtype, device=device) for _ in range(num_experts)])
        self.B = nn.ModuleList([nn.Linear(r, in_dim, bias=False, dtype=dtype, device=device) for _ in range(num_experts)])

        # 라우터: 토큰별 게이팅 (x: [..., D] -> logits: [..., E])
        self.router = nn.Linear(in_dim, num_experts, bias=True, dtype=dtype, device=device)

        # 초기화 (LoRA 권장)
        for a in self.A:
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        for b in self.B:
            nn.init.zeros_(b.weight)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

    def forward(self, x):  # x: [L, N, D] 또는 [*, D]
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.in_dim)  # [T, D], T=L*N

        # 게이트 확률
        gate_logits = self.router(x_flat)             # [T, E]
        gate = torch.softmax(gate_logits, dim=-1)     # [T, E]

        # top-k 라우팅(옵션)
        # 선택적으로 top-k만 사용하고, 확률은 합이 1이 되도록 재정규화
        if self.top_k is not None and 0 < self.top_k < self.num_experts:
            # top-k 마스킹 + 재정규화(gate 합=1)
            topk_val, topk_idx = torch.topk(gate, k=self.top_k, dim=-1)
            mask = torch.zeros_like(gate)
            mask.scatter_(dim=-1, index=topk_idx, src=torch.ones_like(topk_val))
            gate = gate * mask
            gate = gate / (gate.sum(dim=-1, keepdim=True) + 1e-12)
        # 게이트가 이미 합=1이 되도록 보정되었으므로 추가적인 1/k 스케일은 불필요
        eff_scale = self.scale

        # 라우터 게이트를 보조손실 계산에 사용할 수 있도록 저장
        self.last_gate = gate  # [T, E]
        self.last_shape = orig_shape
        y_sum = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            y_e = self.B[e](self.A[e](x_flat)) * eff_scale
            y_sum = y_sum + y_e * gate[:, e:e+1]
        return y_sum.view(orig_shape)

def svd_init_lora(lora: nn.Module, W_in_out: torch.Tensor, scale: float = 1e-3, noise_std: float = 0.0,
                  base_weight: Optional[torch.nn.Parameter] = None,
                  subtract_with_alpha: bool = True):
    """
    LoRA를 SVD 기반으로 초기화.
    - lora.down: [in_dim, r], lora.up: [r, out_dim]
    - W_in_out: 목표 가중치 (형상 [in_dim, out_dim])  -> 예: Linear.weight.T
    - scale: 초기 교란을 줄이기 위한 전체 스케일
    - noise_std: 초기화 후 추가할 가우시안 노이즈(std). 0이면 미적용.
    - base_weight: 베이스 가중치에서 LoRA 성분을 빼는 PISSA 스타일 초기화
    - subtract_with_alpha: base_weight 빼기 시 lora.scale 포함 여부
    """
    with torch.no_grad():
        in_dim, out_dim = W_in_out.shape
        r = lora.down.shape[1]
        U, S, Vh = torch.linalg.svd(W_in_out, full_matrices=False)
        U_r = U[:, :r]
        S_r = S[:r]
        Vh_r = Vh[:r, :]

        s_half = torch.sqrt(S_r + 1e-12)
        down = U_r @ torch.diag(s_half)     # [in_dim, r]
        up = torch.diag(s_half) @ Vh_r      # [r, out_dim]

        lora.down.copy_(down * scale)
        lora.up.copy_(up * scale)

        if noise_std and noise_std > 0:
            lora.down.add_(torch.randn_like(lora.down) * noise_std)
            lora.up.add_(torch.randn_like(lora.up) * noise_std)

        # 베이스 가중치에서 저랭크 부분 제거 (PISSA 스타일)
        if base_weight is not None:
            # W_lora(in,out) = down @ up = lora.down @ lora.up
            W_lora_in_out = lora.down @ lora.up
            # 선택적으로 LoRA 내부 scale을 포함해 빼기
            if subtract_with_alpha:
                W_lora_in_out = W_lora_in_out * lora.scale
            # base_weight는 [out,in] 이므로 전치해서 빼줌
            base_weight.add_(-W_lora_in_out.t())

def svd_init_moe_lora(moe: nn.Module, W_in_out: torch.Tensor, scale: float = 1e-3, noise_std: float = 0.01, distribute: str = "interleave"):
    """
    MoE-LoRA를 SVD 기반으로 초기화.
    - 각 expert에 r씩 할당 (상위 num_experts*r 성분 사용)
    - distribute:
        - "interleave": 특이값을 라운드로빈으로 고르게 분배(권장)
        - "block": expert마다 연속된 r개 할당(이전 기본)
        - "random": 무작위 순열 후 r개씩 할당
    - W_in_out: [in_dim, out_dim]
    - noise_std: 초기화 후 Expert 가중치에 추가할 가우시안 노이즈(std), default = 0 권장
    """
    with torch.no_grad():
        in_dim, out_dim = W_in_out.shape # W는 기존 가중치
        num_experts = moe.num_experts
        r = moe.r
        r_total = num_experts * r

        U, S, Vh = torch.linalg.svd(W_in_out, full_matrices=False) # 모든 특이값이 구해짐
        U_r = U[:, :r_total]
        S_r = S[:r_total]
        Vh_r = Vh[:r_total, :]

        # 인덱스 분배 전략
        idx_all = torch.arange(r_total, device=S_r.device)
        if distribute == "random":
            perm = torch.randperm(r_total, device=S_r.device)
            idx_all = idx_all[perm]

        for e in range(num_experts):
            if distribute == "block":
                s = slice(e * r, (e + 1) * r)
                idx_e = idx_all[s]
            else:
                # interleave 또는 random-interleave
                idx_e = idx_all[e::num_experts]  # 길이 정확히 r (r_total = E*r 가정)
            U_e = U_r[:, idx_e]                # [in_dim, r]
            S_e = S_r[idx_e]                   # [r]
            Vh_e = Vh_r[idx_e, :]              # [r, out_dim]

            down = U_e @ torch.diag(torch.sqrt(S_e + 1e-12))
            up   = torch.diag(torch.sqrt(S_e + 1e-12)) @ Vh_e

            # nn.Linear의 weight shape에 맞춰 복사
            moe.A[e].weight.copy_(down.t() * scale)  # [r,in]
            moe.B[e].weight.copy_(up.t()   * scale)  # [in,r]

            # Expert별 대칭 깨기: 평균 0, 표준편차 noise_std 노이즈 추가
            if noise_std and noise_std > 0:
                moe.A[e].weight.add_(torch.randn_like(moe.A[e].weight) * noise_std)
                moe.B[e].weight.add_(torch.randn_like(moe.B[e].weight) * noise_std)
 
class SVDLoRA(nn.Module): # diag_only = True 시 Diagonal matrix 만 학습
    def __init__(self, in_dim: int, out_dim: int, r: int, alpha: float = 1.0, dtype=None, device=None, diag_only: bool = False, dropout: float = 0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.r = r
        self.scale = alpha / max(1, r)  # PISSA 기반

        # U: [in_dim, r], s: [r], V: [out_dim, r]
        self.U = nn.Parameter(torch.empty(in_dim, r, dtype=dtype, device=device))
        self.s = nn.Parameter(torch.empty(r, dtype=dtype, device=device))        # Diagonal matrix
        self.V = nn.Parameter(torch.empty(out_dim, r, dtype=dtype, device=device))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # 기본 초기화
        nn.init.kaiming_uniform_(self.U, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.V, a=math.sqrt(5))
        nn.init.zeros_(self.s)

        # 대각만 학습 옵션
        if diag_only:
            self.set_diag_only(True)

    def set_diag_only(self, flag: bool = True):
        self.U.requires_grad_(not flag)
        self.V.requires_grad_(not flag)

    def forward(self, x):  # x: [..., in_dim]
        orig_shape = x.shape
        x = x.reshape(-1, self.in_dim)
        z = x @ self.U
        z = z * self.s
        z = self.dropout(z)  # 중간 활성화에 드롭아웃 적용
        y = z @ self.V.t()
        y = y * self.scale 
        return y.reshape(orig_shape[:-1] + (self.out_dim,))
    
    def compute_orthogonal_loss(self):
        """
        Compute orthogonality auxiliary loss: ||U^T U - I||_F^2 + ||V V^T - I||_F^2
        Returns the auxiliary loss value.
        """
        # U^T U - I term: [r, r]
        UTU = self.U.t() @ self.U  # [r, r]
        I_r = torch.eye(self.r, device=self.U.device, dtype=self.U.dtype)
        UTU_loss = torch.norm(UTU - I_r, p='fro') ** 2
        
        # V V^T - I term: [out_dim, out_dim]
        VVT = self.V @ self.V.t()  # [out_dim, out_dim]
        I_out = torch.eye(self.out_dim, device=self.V.device, dtype=self.V.dtype)
        VVT_loss = torch.norm(VVT - I_out, p='fro') ** 2
        
        return UTU_loss + VVT_loss

def svd_init_svd_lora(module: SVDLoRA, W_in_out: torch.Tensor, scale: float = 1e-3, noise_std: float = 0.0,
                      base_weight: Optional[torch.nn.Parameter] = None,
                      subtract_with_alpha: bool = True):
    """
    SVDLoRA를 SVD 기반으로 초기화.
    - W_in_out: [in_dim, out_dim]
    - module.U: U_r, module.s: S_r * scale, module.V: V_r
    - base_weight가 주어지면, 베이스 가중치를 W - W_LoRA로 치환합니다.
      여기서 W_LoRA = U_r @ diag(S_r*scale) @ V_r^T * (module.scale if subtract_with_alpha else 1)
      (주의) b차 noise_std 가우시안 노이즈 추가ase_weight는 nn.Linear.weight([out_dim, in_dim])이므로, 차원에 맞춰 전치하여 빼줍니다.
    - noise_std > 0 면 평균 0, 표준편
    """
    with torch.no_grad():
        in_dim, out_dim = W_in_out.shape
        r = module.r
        # torch.linalg.svd : Pytorch 특이값 분해 함수
        # U:[in,in], S:[min], Vh:[out,out]
        U, S, Vh = torch.linalg.svd(W_in_out, full_matrices=False) 
        U_r = U[:, :r]                  # [in_dim, r]
        S_r = S[:r]                     # [r,]
        V_r = Vh[:r, :].t()             # [out_dim, r]

        module.U.copy_(U_r)
        module.s.copy_(S_r * scale)     # init scale(작게) 반영
        module.V.copy_(V_r)

        if noise_std and noise_std > 0:
            module.U.add_(torch.randn_like(module.U) * noise_std)
            module.s.add_(torch.randn_like(module.s) * noise_std)
            module.V.add_(torch.randn_like(module.V) * noise_std)

        # 베이스 가중치에서 저랭크 부분 제거(W := W - W_LoRA)
        if base_weight is not None:
            # W_lora(in,out) = U_r @ diag(S_r*scale) @ V_r^T
            W_lora_in_out = U_r @ torch.diag(module.s) @ module.V.t()
            # 선택적으로 LoRA 내부 scale(alpha)을 포함해 빼기
            if subtract_with_alpha:
                W_lora_in_out = W_lora_in_out * module.scale
            # base_weight는 [out,in] 이므로 전치해서 빼줌
            base_weight.add_(-W_lora_in_out.t())
            
class MoESVDLoRA(nn.Module): # Mixture of Experts SVD-LoRA
    def __init__(self, in_dim: int, r: int, num_experts: int = 4, top_k: Optional[int] = None,
                 alpha: float = 1.0, dtype=None, device=None, diag_only: bool = False,
                 expert_alphas: Optional[list] = None,
                 expert_rs: Optional[list] = None, dropout: float = 0.0):
        super().__init__()
        self.in_dim = in_dim
        self.r = r
        self.num_experts = int(num_experts)
        self.top_k = int(top_k) if top_k is not None else None

        # Per-expert ranks (optional); default to shared r
        if expert_rs is None:
            ranks = [int(r)] * self.num_experts
        else:
            ranks = [int(x) for x in list(expert_rs)[:self.num_experts]]
            if len(ranks) < self.num_experts:
                pad_val = ranks[-1] if len(ranks) > 0 else int(r)
                ranks.extend([pad_val] * (self.num_experts - len(ranks)))
        ranks = [max(1, int(x)) for x in ranks]
        self.expert_rs = ranks

        # 각 expert는 SVDLoRA(U, s, V)로 구성
        # expert_alphas가 주어지면 expert별 scale(alpha/max(1,r))을 다르게 적용
        self.experts = nn.ModuleList()
        for e in range(self.num_experts):
            alpha_e = float(expert_alphas[e]) if (expert_alphas is not None and e < len(expert_alphas)) else alpha
            r_e = self.expert_rs[e]
            self.experts.append(
                SVDLoRA(in_dim, in_dim, r=r_e, alpha=alpha_e, dtype=dtype, device=device, diag_only=diag_only, dropout=dropout)
            )
        # 토큰별 라우팅
        self.router = nn.Linear(in_dim, self.num_experts, bias=True, dtype=dtype, device=device)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

    def forward(self, x):  # x: [..., D]
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.in_dim)  # [T, D]

        gate_logits = self.router(x_flat)             # [T, E]
        gate = torch.softmax(gate_logits, dim=-1)     # [T, E]

        # 선택적으로 top-k만 사용하고, 확률은 합이 1이 되도록 재정규화
        if self.top_k is not None and 0 < self.top_k < self.num_experts:
            # top-k 마스킹 + 재정규화(gate 합=1)
            # topv : top-k 확률 값, topi: top-k 인덱스
            topv, topi = torch.topk(gate, k=self.top_k, dim=-1)
            mask = torch.zeros_like(gate)
            # 상위 k개의 인덱스에 해당하는 위치만 1로 설정
            mask.scatter_(dim=-1, index=topi, src=torch.ones_like(topv))
            # 상위 k개를 제외하고 LoRA는 0이 된다.
            gate = gate * mask
            gate = gate / (gate.sum(dim=-1, keepdim=True) + 1e-12)
        # 게이트가 이미 합=1이 되도록 보정되므로 추가적인 1/k 스케일은 불필요
        # 필요 시 게이트 합(=1)을 명시적으로 곱하고자 하면 아래처럼 사용 가능
        eff_mult = gate.sum(dim=-1, keepdim=True)

        # 라우터 게이트를 보조손실 계산에 사용할 수 있도록 저장
        # L : 시퀀스 길이, N: 배치 크기, D: 특징 차원, E: expert 수
        self.last_gate = gate  # [L*N, E]
        self.last_shape = orig_shape # [L, N, D]

        y = torch.zeros_like(x_flat)
        for e in range(self.num_experts): # 모든 expert (LoRA) 호출
            # expert (LoRA) 통과한 출력값 
            y_e = self.experts[e](x_flat) * eff_mult # 내부 scale 포함, experts[e]는 SVDLoRA forward
            # 해당 expert가 top-k가 아닐 경우 0을 곱해 업데이트 하지 않음
            y = y + y_e * gate[:, e:e+1] 
        return y.view(orig_shape)
    
    def compute_orthogonal_loss(self):
        """
        Compute orthogonality auxiliary loss for all experts: 
        Sum over experts: ||U_e^T U_e - I||_F^2 + ||V_e V_e^T - I||_F^2
        Returns the total auxiliary loss value.
        """
        total_loss = 0.0
        for expert in self.experts:
            total_loss += expert.compute_orthogonal_loss()
        return total_loss
    
# MoE SVD-LoRA 초기화 함수
def svd_init_moe_svd_lora(
    moe: MoESVDLoRA,
    W_in_out: torch.Tensor,
    scale: float = 1e-3,
    noise_std: float = 0,
    distribute: str = "interleave",
    base_weight: Optional[torch.nn.Parameter] = None,
    subtract_strategy: str = "mean",
    same_lora: bool = False,
    diag_jitter_std: float = 0.0001,  # same_lora 시 대각(s)에만 아주 작은 정규분포 노이즈 주입
    # same_lora 특이값/성분 선택 정책(연속 top-r 대신 stride로 간격 선택 가능)
    same_pick_stride: int = 1,
    same_pick_offset: int = 0,
    same_pick_wrap: bool = True,
):
    """
    MoE SVD-LoRA 초기화:
    - W_in_out: [in_dim, out_dim] (ex: Linear.weight.T)
    - 상위 (E*r) 성분을 expert마다 r개씩 할당
    - distribute: "interleave" | "block" | "random"
    - base_weight가 주어지면, 베이스 가중치를 잔차로 교체합니다.
      기본은 각 expert 저랭크 기여의 '평균(mean)'을 빼서 초기 총합이 원 가중치에 가깝도록 합니다.
      subtract_strategy: "mean" | "sum"
        * mean: (1/E) * sum_e W_e  (권장; 초기 균일 게이팅 가정)
        * sum:  sum_e W_e          (특수 케이스)
      최종으로 LoRA 내부 scale(expert.scale)까지 포함하여 빼줍니다.
    - same_lora=True면 모든 expert가 동일한 r개 성분으로 초기화됨
      (기본은 상위 r개이지만, same_pick_stride/offset으로 간격 선택 가능)
    - diag_jitter_std>0이면 same_lora일 때 대각(s)에만 N(0, diag_jitter_std^2) 노이즈를 추가해 대칭을 미세하게 깨뜨립니다.
    """
    with torch.no_grad():
        in_dim, out_dim = W_in_out.shape
        E = moe.num_experts
        ranks = getattr(moe, "expert_rs", None)
        if ranks is None:
            base_r = int(getattr(moe, "r", 0))
            ranks = [max(1, base_r)] * E
        else:
            ranks = [max(1, int(x)) for x in ranks]
        total_r = sum(ranks)
        r_max = min(in_dim, out_dim)
        # same_lora는 모든 expert의 rank가 동일할 때만 의미 있음
        if same_lora and len(set(ranks)) > 1:
            print("[svd_init_moe_svd_lora] same_lora ignored because expert ranks differ.")
            same_lora = False
        if same_lora:
            r = ranks[0]
            if r > r_max:
                raise ValueError(f"r = {r} > min(in_dim,out_dim) = {r_max} (same_lora)")
        else:
            if total_r > r_max:
                raise ValueError(f"sum(ranks) = {total_r} > min(in_dim,out_dim) = {r_max}")

        U, S, Vh = torch.linalg.svd(W_in_out, full_matrices=False)

        W_sum = None
        W_sum_scaled = None  # expert 내부 scale까지 반영한 누적치

        if same_lora:
            # 모든 expert에 동일한 r개 성분 할당
            # 기본은 상위 r개를 연속으로 쓰지만, stride/offset으로 간격 선택 가능
            # torch.linalg.svd는 S를 내림차순으로 반환하므로, 인덱스 0이 가장 큼
            total_sv = min(in_dim, out_dim)
            # 선택 인덱스 생성: idx = offset + stride * [0..r-1]
            idx = torch.arange(r, device=S.device, dtype=torch.long)
            idx = same_pick_offset + same_pick_stride * idx
            if same_pick_wrap:
                idx = idx % total_sv
            else:
                idx = torch.clamp(idx, min=0, max=total_sv - 1)

            U_e = U[:, idx]              # [in_dim, r]
            S_e = S[idx]                 # [r]
            V_e = Vh[idx, :].t()         # [out_dim, r]
            for e in range(E):
                expert = moe.experts[e]
                expert.U.copy_(U_e)
                expert.s.copy_(S_e * scale)
                expert.V.copy_(V_e)

                # same_lora 대칭 깨기: 대각(s)에만 아주 작은 정규 노이즈 추가
                if diag_jitter_std: # 대각 노이즈 파라미터
                    expert.s.add_(torch.randn_like(expert.s) * diag_jitter_std)

                # (옵션) 기존 노이즈: U, V, s 모두에 노이즈
                if noise_std and noise_std > 0:
                    expert.U.add_(torch.randn_like(expert.U) * noise_std)
                    expert.V.add_(torch.randn_like(expert.V) * noise_std)

                # 베이스 보정용 누적 (노이즈/지터 반영 후 사용)
                if base_weight is not None:
                    W_e = U_e @ torch.diag(expert.s) @ expert.V.t()
                    W_sum = W_e if W_sum is None else (W_sum + W_e)
                    W_e_scaled = W_e * moe.experts[e].scale
                    W_sum_scaled = W_e_scaled if W_sum_scaled is None else (W_sum_scaled + W_e_scaled)
        else:
            # 가변 rank에 대한 인덱스 할당
            total_r = sum(ranks)
            idx_pool = torch.arange(total_r, device=S.device, dtype=torch.long)
            if distribute == "random":
                perm = torch.randperm(total_r, device=S.device)
                idx_pool = idx_pool[perm]
            assignments = [[] for _ in range(E)]
            if distribute == "block":
                start = 0
                for e in range(E):
                    re = ranks[e]
                    assignments[e] = idx_pool[start:start + re].tolist()
                    start += re
            else:
                # interleave: round-robin across experts
                cursor = 0
                max_r = max(ranks)
                for j in range(max_r):
                    for e in range(E):
                        if j < ranks[e]:
                            assignments[e].append(int(idx_pool[cursor].item()))
                            cursor += 1

            U_r = U[:, :total_r]
            S_r = S[:total_r]
            V_r = Vh[:total_r, :].t()
            for e in range(E):
                idx_e = torch.tensor(assignments[e], device=S.device, dtype=torch.long)
                U_e = U_r[:, idx_e]
                S_e = S_r[idx_e]
                V_e = V_r[:, idx_e]

                expert = moe.experts[e]
                expert.U.copy_(U_e)
                expert.s.copy_(S_e * scale)
                expert.V.copy_(V_e)

                if noise_std and noise_std > 0:
                    expert.U.add_(torch.randn_like(expert.U) * noise_std)
                    expert.s.add_(torch.randn_like(expert.s) * noise_std)
                    expert.V.add_(torch.randn_like(expert.V) * noise_std)

                # 베이스 보정용 누적
                if base_weight is not None:
                    W_e = U_e @ torch.diag(expert.s) @ expert.V.t()
                    W_sum = W_e if W_sum is None else (W_sum + W_e)
                    W_e_scaled = W_e * moe.experts[e].scale
                    W_sum_scaled = W_e_scaled if W_sum_scaled is None else (W_sum_scaled + W_e_scaled)

        # 베이스 가중치에서 저랭크 평균(또는 합)을 제거 (expert별 내부 scale까지 반영)
        if base_weight is not None and (W_sum_scaled is not None or W_sum is not None):
            acc = W_sum_scaled if W_sum_scaled is not None else W_sum
            if subtract_strategy == "mean": # mean (권장)
                W_lora_in_out = acc / float(E)
            elif subtract_strategy == "sum":
                W_lora_in_out = acc
            else:
                raise ValueError(f"Unknown subtract_strategy: {subtract_strategy}")
            base_weight.add_(-W_lora_in_out.t())


        # 공부 필요 (+group_softmax 등)
        # ------------------------------
        # 라우터 초기화: 전문가 하위공간을 반영한 프로토타입으로 설정
        # - cosine RouterHead: weight <- prototypes (정규화됨)
        # - linear: weight의 각 행을 프로토타입으로 설정(필요 시 작게 스케일)
        # same_lora=False: 각 expert마다 U_e와 s_e로 가중합하여 대표 벡터 추출
        # same_lora=True: r개 열 중 e%r 열을 대표로 할당(간단한 분산)
        # ------------------------------
        
        try:
            if hasattr(moe, "router") and moe.router is not None:
                in_dim = moe.in_dim
                protos = []
                if same_lora:
                    # 위 루프 마지막 U_e, expert.s, expert.V가 e에 따라 동일
                    # U_e: [in_dim, r]
                    for e in range(E):
                        idx = e % r
                        proto = U_e[:, idx]
                        # 정규화
                        proto = proto / (proto.norm(p=2) + 1e-12)
                        protos.append(proto.unsqueeze(0))
                else:
                    for e in range(E):
                        expert = moe.experts[e]
                        # U_e: [in_dim, r], s_e: [r]
                        U_e_cur = expert.U  # [in_dim, r]
                        s_e_cur = expert.s  # [r]
                        # s로 가중합하여 대표 방향 생성
                        w = s_e_cur / (s_e_cur.norm(p=2) + 1e-12)
                        proto = U_e_cur @ w  # [in_dim]
                        proto = proto / (proto.norm(p=2) + 1e-12)
                        protos.append(proto.unsqueeze(0))
                protos = torch.cat(protos, dim=0)  # [E, in_dim]

                # RouterHead(cosine) 또는 Linear에 따라 초기화
                router = moe.router
                # cosine 라우터(프로토타입 기반)
                if hasattr(router, "type") and getattr(router, "type", "").lower() == "cosine" and hasattr(router, "weight"):
                    with torch.no_grad():
                        router.weight.copy_(protos.to(router.weight.dtype))
                    
                # 선형 라우터
                elif isinstance(router, nn.Linear):
                    with torch.no_grad():
                        # 각 행을 프로토타입으로 설정(작은 스케일 적용)
                        scale_lin = 0.1
                        W = protos * scale_lin  # [E, in_dim]
                        router.weight.copy_(W.to(router.weight.dtype))
                        if router.bias is not None:
                            router.bias.zero_()
        except Exception as e:
            print(f"[Router init] skipped due to error: {e}")
