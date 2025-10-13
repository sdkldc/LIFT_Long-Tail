# run_locked.sh
#!/usr/bin/env bash
set -euo pipefail

cd ~/Documents/Long-Tail/LIFT-plus

TS=$(date +%Y%m%d_%H%M%S)
SNAP=/tmp/cfg_$TS
mkdir -p "$SNAP"

# 실행 시작 시점의 파일을 스냅샷
cp configs/lora{,2,3}.yaml "$SNAP/"

# 스냅샷만 사용해서 순차 실행
for cfg in "$SNAP"/lora{,2,3}.yaml; do
  echo "[RUN] $cfg"
  python main.py --config "$cfg" output_dir ImageNet_LT/ || break
done
echo "All done."