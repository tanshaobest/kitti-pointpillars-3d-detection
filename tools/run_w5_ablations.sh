#!/usr/bin/env bash
# W5 runner for the Featurize instance. Training's automatic numba-CUDA
# evaluation is expected to segfault AFTER writing result.pkl; the script
# continues to the CPU fallback evaluator for every variant.

REPO=/home/featurize/work/kitti-pointpillars-3d-detection
OP=/home/featurize/work/OpenPCDet
TAG=A30

export CUDA_HOME=/environment/miniconda3
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH

mkdir -p "$OP/tools/cfgs/kitti_models/ablations"
cd "$REPO"
git pull --ff-only || true

for name in abl_no_gt_sampling abl_no_flip abl_no_rotation abl_no_scaling abl_no_geometric; do
  echo "================ START $name $(date -Is) ================"
  cp "$REPO/configs/ablations/$name.yaml" \
     "$OP/tools/cfgs/kitti_models/ablations/$name.yaml"
  cd "$OP/tools"
  python train.py \
    --cfg_file "cfgs/kitti_models/ablations/$name.yaml" \
    --batch_size 4 --epochs 30 --workers 4 \
    --extra_tag "$TAG" --ckpt_save_interval 30 --fix_random_seed
  echo "train exit code: $? for $name"

  RESULT="$OP/output/kitti_models/ablations/$name/$TAG/eval/eval_with_train/epoch_30/val/result.pkl"
  echo "result path: $RESULT"
  cd "$REPO"
  python -u tools/eval_kitti_from_result.py --tag "$name" --result "$RESULT"
  echo "================ END $name $(date -Is) ================"
done
echo "ALL_W5_DONE"
