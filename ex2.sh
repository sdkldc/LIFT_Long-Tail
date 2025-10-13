echo "===== Starting Experiment 1 ====="
GPU_ID="2"
LR="1e-2"
CL_LR="1e-4"
lora_dim="4" 
wd_lora="1.0e-3"
OUTDIR="ImageNet/UsV_UV_no_PISSA/alpha:10/lr:1e-2/wd/dim:4/"
epochs="15"
EXP_NAME="lr:1e-2,cl_lr:1e-4,dim:4,wd:1.0e-3,batch_size:64,dp:0.25,scale:0.1"
wandb_name="no_PISSA"
lora_svd_scale="0.1"
lora_alpha="10.0" # 10
lora_svd_subtract_base="False" # PISSA False
drop_out="0.25"
batch_size="64"

python main.py  --config configs/lora.yaml batch_size "${batch_size}" lr "${LR}"   classifier_lr "${CL_LR}"  v.lora_dim "${lora_dim}"  output_dir "${OUTDIR}"  exp_name "${EXP_NAME}"  gpu "${GPU_ID}"  wd_lora "${wd_lora}" num_epochs "${epochs}"  v.lora_svd_scale "${lora_svd_scale}"  v.lora_alpha "${lora_alpha}" v.lora_svd_subtract_base "${lora_svd_subtract_base}" v.lora_dropout "${drop_out}"


echo "===== Starting Experiment 1 ====="
GPU_ID="2"
LR="1e-2"
CL_LR="1e-4"
lora_dim="4" 
wd_lora="5.0e-4"
OUTDIR="ImageNet/UsV_UV_no_PISSA/alpha:10/lr:1e-2/wd/dim:4/"
epochs="15"
EXP_NAME="lr:1e-2,cl_lr:1e-4,dim:4,wd:5.0e-4,batch_size:64,dp:0.25,scale:0.1"
wandb_name="no_PISSA"
lora_svd_scale="0.1"
lora_alpha="10.0" # 10
lora_svd_subtract_base="False" # PISSA False
drop_out="0.25"
batch_size="64"

python main.py  --config configs/lora.yaml batch_size "${batch_size}" lr "${LR}"   classifier_lr "${CL_LR}"  v.lora_dim "${lora_dim}"  output_dir "${OUTDIR}"  exp_name "${EXP_NAME}"  gpu "${GPU_ID}"  wd_lora "${wd_lora}" num_epochs "${epochs}"  v.lora_svd_scale "${lora_svd_scale}"  v.lora_alpha "${lora_alpha}" v.lora_svd_subtract_base "${lora_svd_subtract_base}" v.lora_dropout "${drop_out}"


