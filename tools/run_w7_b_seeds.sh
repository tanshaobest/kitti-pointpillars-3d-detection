#!/usr/bin/env bash
# W7: repeat the two B candidates (A30 30ep and e60 60ep) with a second seed (2027).
# Baseline seed-666 runs already exist: A30 and tune_lr003_e60.

REPO=/home/featurize/work/kitti-pointpillars-3d-detection
OP=/home/featurize/work/OpenPCDet
EXTRA_TAG=W7_seed2027
export OPENPCDET_SEED=2027

export CUDA_HOME=/environment/miniconda3
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH

cd "$REPO"
git pull --ff-only || true
cp "$REPO/configs/pointpillar_mini.yaml" "$OP/tools/cfgs/kitti_models/pointpillar_mini.yaml"
mkdir -p "$OP/tools/cfgs/kitti_models/tuning"
cp "$REPO/configs/tuning/tune_lr003_e60.yaml" \
   "$OP/tools/cfgs/kitti_models/tuning/tune_lr003_e60.yaml"
cp "$REPO/tools/train_with_seed.py" "$OP/tools/train_with_seed.py"

echo "================ START A30 seed2027 $(date -Is) ================"
cd "$OP/tools"
python train_with_seed.py \
  --cfg_file cfgs/kitti_models/pointpillar_mini.yaml \
  --batch_size 4 --epochs 30 --workers 4 \
  --extra_tag "$EXTRA_TAG" --ckpt_save_interval 30 --fix_random_seed
rc=$?
echo "train exit code: $rc for A30 seed2027"
if [ "$rc" -ne 0 ] && [ "$rc" -ne 139 ]; then echo "unexpected training exit; stopping W7"; exit "$rc"; fi
cd "$REPO"
RESULT="$OP/output/kitti_models/pointpillar_mini/$EXTRA_TAG/eval/eval_with_train/epoch_30/val/result.pkl"
python -u tools/eval_kitti_from_result.py --tag A30_seed2027 --result "$RESULT"
echo "================ END A30 seed2027 $(date -Is) ================"

echo "================ START e60 seed2027 $(date -Is) ================"
cd "$OP/tools"
python train_with_seed.py \
  --cfg_file cfgs/kitti_models/tuning/tune_lr003_e60.yaml \
  --batch_size 4 --epochs 60 --workers 4 \
  --extra_tag "$EXTRA_TAG" --ckpt_save_interval 30 --fix_random_seed
rc=$?
echo "train exit code: $rc for e60 seed2027"
if [ "$rc" -ne 0 ] && [ "$rc" -ne 139 ]; then echo "unexpected training exit; stopping W7"; exit "$rc"; fi
cd "$REPO"
RESULT="$OP/output/kitti_models/tuning/tune_lr003_e60/$EXTRA_TAG/eval/eval_with_train/epoch_60/val/result.pkl"
python -u tools/eval_kitti_from_result.py --tag e60_seed2027 --result "$RESULT"
echo "================ END e60 seed2027 $(date -Is) ================"
echo "ALL_W7_DONE"
