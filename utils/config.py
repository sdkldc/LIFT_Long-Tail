from yacs.config import CfgNode as CN

_C = CN()

_C.dataset = None  # Dataset name.
_C.root = None  # Directory where datasets are stored.
_C.backbone = None  # CLIP-RN50, CLIP-ViT-B/32, CLIP-ViT-B/16, etc.
_C.resolution = None  # Resolution of input image.
_C.mean = None  # Normalize images with mean and std.
_C.std = None  # Normalize images with mean and std.

_C.seed = 0  # Use manual seed.
_C.deterministic = True  # Output reproducible results.
_C.gpu = 0  # Specify the GPU id. Use DataParallel when it is None.
_C.num_workers = 10  # Number of processes for data loading.
_C.prec_train = "amp"  # Model precision during training. "fp16" / "fp32" / "amp".
_C.prec_test = "fp16"  # Model precision during test. "fp16" / "fp32".

_C.num_epochs = 5
_C.batch_size = 128
_C.accum_step = 1  # Gradient accumulation step. Must be a divisor of batch_size.
_C.lr = 0.02
_C.weight_decay = 5e-4
_C.momentum = 0.9
_C.loss_type = "LA"  # Loss type (in utils/losses.py).

_C.mda = True  # Minimalist data augmentation.
_C.mda_func = "convex"  # "min" / "convex" / "linear" / "concave" / "max".
_C.tte = False  # Test-time ensembling.
_C.expand = None  # Test-time expanded size.

_C.zero_shot = False  # Zero-shot CLIP.
_C.coop = False  # context optimization.
_C.coop_init = None  # None (random) / "photo".
_C.coop_ctx_len = 4  # Length of learnable contexts.
_C.coop_cls_pos = "end"  # Position of class names in the prompts. "front" / "middle" / "end".
_C.proj_tuning = False  # Fine-tuning the image and text projections.
_C.clip_adapter = False  # Add CLIP adapters.
_C.clip_adapter_dim = 4  # CLIP adapters hidden dimension.
_C.classifier = None  # Classifier type (in models/classifiers.py). Use text encoder set when it is None.
_C.classifier_scale = 25  # Logit scale for classifier.
_C.classifier_init = "semantic"  # Classifier initialization method.
_C.classifier_train = False
_C.classifier_lr = None
# 분리 학습률/가중감쇠
_C.lr_lora = None
_C.wd_lora = 0.0
_C.lr_cls = None
_C.wd_cls = 0.0
# Freeze classifier after this epoch (0-based). None disables.
_C.classifier_freeze_after = None
# Optional: separate weight decay for router (defaults to wd_lora when None)
_C.router_weight_decay = None


_C.v = CN()
_C.v.fft = False  # Full fine-tuning (FFT).
_C.v.fft_layers = None  # None (all layers) / int (the last k layers) / expression (e.g. "[1, 2]", "range(3)", etc).
_C.v.bitfit = False  # Bias-terms fine-tuning (BitFit).
_C.v.bitfit_layers = None  # None (all layers) / int (the last k layers) / expression (e.g. "[1, 2]", "range(3)", etc).
_C.v.pt = False  # Prompt fine-tuning (PT).
_C.v.pt_layers = None  # None (all layers) / int (the last k layers) / expression (e.g. "[1, 2]", "range(3)", etc).
_C.v.pt_len = None  # Prompt lengths. Automatically set when it is None.
_C.v.lora = False  # Low-Rank Adapter (LoRA).
_C.v.lora_layers = None  # None (all layers) / int (the last k layers) / expression (e.g. "[1, 2]", "range(3)", etc).
_C.v.lora_dim = None  # LoRA bottleneck dimension. Automatically set when it is None.
_C.v.lora_svd_subtract_base = False  # For impl="svd": subtract low-rank from base weight on init
_C.v.lora_svd_subtract_with_alpha = False  # When subtracting, include alpha in removal
_C.v.adapter = False  # Adapter.
_C.v.adapter_layers = None  # None (all layers) / int (the last k layers) / expression (e.g. "[1, 2]", "range(3)", etc).
_C.v.adapter_dim = None  # Adapter bottleneck dimension. Automatically set when it is None.
_C.v.adaptformer = False  # AdaptFormer.
_C.v.adaptformer_layers = None  # None (all layers) / int (the last k layers) / expression (e.g. "[1, 2]", "range(3)", etc).
_C.v.adaptformer_dim = None  # AdaptFormer bottleneck dimension. Automatically set when it is None.
_C.v.ssf = False  # Scaling & Shifting (SSF).
_C.v.ssf_layers = None  # None (all layers) / int (the last k layers) / expression (e.g. "[1, 2]", "range(3)", etc).
_C.v.aft = False  # Arbitrary fine-tuning.
_C.v.aft_layers = None  # None (all layers) / int (the last k layers) / expression (e.g. "[1, 2]", "range(3)", etc).
_C.v.aft_ratio = None  # Fine-tuning ratio.
_C.v.aft_loc = "all"  # Location of arbitrary fine-tuning parameters. "attn" / "mlp" / "all".
_C.v.aft_seed = 0  # Manual seed for generating mask.
_C.v.lora_moe = False
# Optional: per-expert ranks for MoE SVD-LoRA
_C.v.lora_moe_ranks = None
# Router 기본값(미설정 시 linear 사용)
_C.v.lora_router_type = "svd"       # "linear" | "cosine" | "svd"
_C.v.lora_router_scale = 1.0
_C.v.lora_router_learn_scale = False
# SVD-LoRA specific settings
_C.v.lora_alpha = 1.0               # LoRA scaling factor (alpha / r), PISSA일 경우 alpha = dim
_C.v.lora_orthogonal_gamma = 0.0    # Orthogonality auxiliary loss weight (0.0 = disabled)

_C.l = CN()
_C.l.fft = False
_C.l.fft_layers = None
_C.l.bitfit = False
_C.l.bitfit_layers = None
_C.l.pt = False
_C.l.pt_layers = "deep"
_C.l.pt_len = 2
_C.l.lora = False
_C.l.lora_layers = None
_C.l.lora_dim = None
_C.l.lora_svd_subtract_base = False
_C.l.lora_svd_subtract_with_alpha = False
_C.l.adapter = False
_C.l.adapter_layers = None
_C.l.adapter_dim = 4
_C.l.adaptformer = False
_C.l.adaptformer_layers = None
_C.l.adaptformer_dim = 4
_C.l.ssf = False
_C.l.ssf_layers = None
_C.l.aft = False
_C.l.aft_layers = None
_C.l.aft_ratio = None
_C.l.aft_loc = "all"
_C.l.aft_seed = 0

_C.test_only = False  # Load model and test.
_C.model_dir = None  # Directory to save the model checkpoint.
_C.output_dir = None  # Directory to save the output files (like log.txt and model weights).
_C.exp_name = None  # Optional experiment name used as output leaf directory.
_C.print_freq = 300  # How often (batches) to print training information.

_C.same_lora = False

# Group-batch balancing (sampling) options
# - "none": default behavior
# - "tail_to_mid": oversample tail-group batches up to the number of mid-group batches
_C.group_batch_balance = "none"
_C.group_balance_start_epoch = 0  # Oversampling starts at this epoch (0-based)


_C.auto_groups = CN()
_C.auto_groups.enable = True  # Automatically derive class_groups when YAML omits them.
_C.auto_groups.tail_upper = 20  # Samples < tail_upper -> tail.
_C.auto_groups.mid_upper = 100  # Samples >= tail_upper and < mid_upper -> mid.

# Wandb (Weights & Biases) configuration
_C.wandb_enabled = True  # Enable/disable wandb logging
_C.wandb_project = "LIFT-LongTail"  # Wandb project name
_C.wandb_name = None  # Optional explicit wandb run name (overrides exp_name if set)
_C.wandb_watch_freq = 5  # Watch model weights/gradients every N epochs (for wandb.watch)
_C.wandb_log_weights_freq = 5  # Log detailed weight statistics every N epochs
