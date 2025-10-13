echo "===== Starting Experiment 1 ====="
GPU_ID="3"
LR="1e-2"
CL_LR="1e-4"
lora_dim="4" 
wd_lora="5.0e-3"
OUTDIR="ImageNet/test/"
batch_size="256"
epochs="3"
EXP_NAME="test"
lora_svd_scale="1.0"
lora_alpha="4.0"
lora_svd_subtract_base="True" # PISSA
lora_dropout="0.4"

python main.py  --config configs/lora.yaml batch_size "${batch_size}" lr "${LR}"   classifier_lr "${CL_LR}"  v.lora_dim "${lora_dim}"  output_dir "${OUTDIR}"  exp_name "${EXP_NAME}"  gpu "${GPU_ID}"  wd_lora "${wd_lora}" num_epochs "${epochs}"  v.lora_svd_scale "${lora_svd_scale}"  v.lora_alpha "${lora_alpha}" v.lora_svd_subtract_base "${lora_svd_subtract_base}" v.lora_dropout "${lora_dropout}"

