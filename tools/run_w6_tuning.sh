#!/usr/bin/env bash
# W6 controlled LR / training-budget runs on the Featurize instance.
# The built-in KITTI evaluator crashes after writing result.pkl; the CPU fallback
# evaluator below is the same one used for A_ref/A10/A30 and W5.

REPO=/home/featurize/work/kitti-pointpillars-3d-detection
OP=/home/featurize/work/OpenPCDet
EXTRA_TAG=W6

export CUDA_HOME=/environment/miniconda3
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH

mkdir -p "$OP/tools/cfgs/kitti_models/tuning"
cd "$REPO"
git pull --ff-only || true

for spec in "tune_lr001_e30 30" "tune_lr003_e60 60"; do
  set -- $spec
  name=$1
  epochs=$2
  echo "================ START $name $(date -Is) ================"
  cp "$REPO/configs/tuning/$name.yaml" \
     "$OP/tools/cfgs/kitti_models/tuning/$name.yaml"
  cd "$OP/tools"
  python train.py \
    --cfg_file "cfgs/kitti_models/tuning/$name.yaml" \
    --batch_size 4 --epochs "$epochs" --workers 4 \
    --extra_tag "$EXTRA_TAG" --ckpt_save_interval "$epochs" --fix_random_seed
  echo "train exit code: $? for $name"

  RESULT="$OP/output/kitti_models/tuning/$name/$EXTRA_TAG/eval/eval_with_train/epoch_${epochs}/val/result.pkl"
  echo "result path: $RESULT"
  cd "$REPO"
  python -u tools/eval_kitti_from_result.py --tag "$name" --result "$RESULT"
  echo "================ END $name $(date -Is) ================"
done
echo "ALL_W6_DONE"
