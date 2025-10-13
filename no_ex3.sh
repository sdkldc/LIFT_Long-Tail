

echo "===== Starting Experiment 1 ====="
GPU_ID="3"
LR="2e-2"
CL_LR="1e-4"
lora_dim="4" 
wd_lora="5.0e-3"
OUTDIR="ImageNet/UsV_UV_no_PISSA/scale/"
batch_size="64"
epochs="15"
EXP_NAME="lr:2e-2,cl_lr:1e-4,dim:4,wd:5.0e-3,batch_size:64,scale:1,dp:0.25,alpha:10"
lora_svd_scale="1.0"
lora_alpha="10.0"
lora_svd_subtract_base="False" # PISSA 없이
lora_dropout="0.25"

python main.py  --config configs/lora.yaml batch_size "${batch_size}" lr "${LR}"   classifier_lr "${CL_LR}"  v.lora_dim "${lora_dim}"  output_dir "${OUTDIR}"  exp_name "${EXP_NAME}"  gpu "${GPU_ID}"  wd_lora "${wd_lora}" num_epochs "${epochs}"  v.lora_svd_scale "${lora_svd_scale}"  v.lora_alpha "${lora_alpha}" v.lora_svd_subtract_base "${lora_svd_subtract_base}" v.lora_dropout "${lora_dropout}"



echo "===== Starting Experiment 1 ====="
GPU_ID="3"
LR="2e-2"
CL_LR="1e-4"
lora_dim="8" 
wd_lora="5.0e-3"
OUTDIR="ImageNet/UsV_UV_no_PISSA/scale/"
batch_size="64"
epochs="15"
EXP_NAME="lr:2e-2,cl_lr:1e-4,dim:8,wd:5.0e-3,batch_size:64,scale:1,dp:0.25,alpha:10"
lora_svd_scale="1.0"
lora_alpha="10.0"
lora_svd_subtract_base="False" # PISSA 없이
lora_dropout="0.25"

python main.py  --config configs/lora.yaml batch_size "${batch_size}" lr "${LR}"   classifier_lr "${CL_LR}"  v.lora_dim "${lora_dim}"  output_dir "${OUTDIR}"  exp_name "${EXP_NAME}"  gpu "${GPU_ID}"  wd_lora "${wd_lora}" num_epochs "${epochs}"  v.lora_svd_scale "${lora_svd_scale}"  v.lora_alpha "${lora_alpha}" v.lora_svd_subtract_base "${lora_svd_subtract_base}" v.lora_dropout "${lora_dropout}"




echo "===== Starting Experiment 1 ====="
GPU_ID="3"
LR="2e-2"
CL_LR="1e-4"
lora_dim="12" 
wd_lora="5.0e-3"
OUTDIR="ImageNet/UsV_UV_no_PISSA/scale/"
batch_size="64"
epochs="15"
EXP_NAME="lr:2e-2,cl_lr:1e-4,dim:12,wd:5.0e-3,batch_size:64,scale:1,dp:0.25,alpha:10"
lora_svd_scale="1.0"
lora_alpha="10.0"
lora_svd_subtract_base="False" # PISSA 없이
lora_dropout="0.25"

python main.py  --config configs/lora.yaml batch_size "${batch_size}" lr "${LR}"   classifier_lr "${CL_LR}"  v.lora_dim "${lora_dim}"  output_dir "${OUTDIR}"  exp_name "${EXP_NAME}"  gpu "${GPU_ID}"  wd_lora "${wd_lora}" num_epochs "${epochs}"  v.lora_svd_scale "${lora_svd_scale}"  v.lora_alpha "${lora_alpha}" v.lora_svd_subtract_base "${lora_svd_subtract_base}" v.lora_dropout "${lora_dropout}"
