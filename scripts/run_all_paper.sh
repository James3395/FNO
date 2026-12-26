#!/usr/bin/env bash
# =============================================================================
# GeoMSFNO 论文复现全流程编排（Linux 云服务器，单卡即可）
#
# 阶段（可单独执行某阶段：bash scripts/run_all_paper.sh <0..6|all>）：
#   0  数据/力积分/Cp 提取核查（只读参考场，不需 GPU）
#   1  主模型训练（cloud_full，统一 50 epoch，best-ckpt 选择）
#   2  统一评估：全部论文指标 + 图表 + 原始数组（evaluate.py 单一入口）
#   3  Fig 4 训练曲线从真实 history.json 重生成（含溯源 md5）
#   4  定工况/排序评估（Spearman + 误排率 + 近匹配分箱）
#   5  基线/消融/容量匹配/融合对照/多种子套件（cloud_rerun.sh batch1..6）
#   6  门控优越性预注册配对判读（gate_superiority.py）
#
# 用法：
#   export FNO_DATA_ROOT=/data/FNO/dataset
#   export FNO_CACHE_DIR=/data/FNO/dataset_cache
#   export PY=/home/ubuntu/geo/bin/python
#   ulimit -n 1048576                      # 防 DataLoader "Too many open files"
#   nohup bash scripts/run_all_paper.sh all > paper_suite.log 2>&1 &
#
# 续跑：主训练以 $PAPER_OUT/main_run.txt 记录已完成运行目录；消融套件固定
#       --resume-dir，已完成变体自动跳过。中断后重跑同一条命令即可。
# 权重：默认全部保留（best.pth 在各运行目录），请按需即时 rsync 回本地。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python}"
OUT="${PAPER_OUT:-outputs/paper_suite}"
BASE_FULL="${BASE_FULL:-configs/cloud_full.yaml}"
STAGE="${1:-all}"
mkdir -p "$OUT"

stage0() {
  echo "[stage0] 数据核查 $(date '+%F %T')"
  $PY scripts/verify_data.py
  $PY scripts/forces_fix.py
  $PY scripts/cp_fix.py
}

stage1() {
  if [ -f "$OUT/main_run.txt" ]; then
    echo "[stage1] 主训练已完成：$(cat "$OUT/main_run.txt")（跳过）"
    return
  fi
  echo "[stage1] 主模型训练（50 epoch） $(date '+%F %T')"
  $PY train.py --config "$BASE_FULL" --output-root "$OUT" --tag main
  MAIN="$(ls -dt "$OUT"/output_*_main | head -1)"
  echo "$MAIN" > "$OUT/main_run.txt"
  echo "[stage1] 完成：$MAIN"
}

main_dir() {
  if [ ! -f "$OUT/main_run.txt" ]; then
    echo "缺少 $OUT/main_run.txt，请先执行阶段 1" >&2; exit 1
  fi
  cat "$OUT/main_run.txt"
}

stage2() {
  local MAIN; MAIN="$(main_dir)"
  echo "[stage2] 统一评估 $(date '+%F %T')"
  $PY evaluate.py --config configs/eval_cloud.yaml \
      --ckpt "$MAIN/checkpoints/best.pth" --output-root "$OUT" --tag eval
}

stage3() {
  local MAIN; MAIN="$(main_dir)"
  echo "[stage3] Fig4 重生成 $(date '+%F %T')"
  $PY scripts/make_fig4.py --history "$MAIN/history.json" --run-name main \
      --fig-dir "$MAIN/figures"
}

stage4() {
  local MAIN; MAIN="$(main_dir)"
  echo "[stage4] 排序评估 $(date '+%F %T')"
  $PY scripts/ranking_eval.py --ckpt "$MAIN/checkpoints/best.pth"
}

stage5() {
  echo "[stage5] 基线/消融套件 $(date '+%F %T')"
  NORM="$(main_dir)/norm_stats.json" \
  EXTRA_ARGS="--resume-dir $OUT/suite" bash scripts/cloud_rerun.sh all
}

stage6() {
  echo "[stage6] 门控优越性预注册判读 $(date '+%F %T')"
  $PY scripts/gate_superiority.py --ablation-dir "$OUT/suite/ablation" \
      --seeds 0 1 2 --out "$OUT/gate_superiority_checklist.md" \
      --json-out "$OUT/gate_superiority_checklist.json"
}

case "$STAGE" in
  0) stage0 ;;
  1) stage1 ;;
  2) stage2 ;;
  3) stage3 ;;
  4) stage4 ;;
  5) stage5 ;;
  6) stage6 ;;
  all) stage0; stage1; stage2; stage3; stage4; stage5; stage6 ;;
  *) echo "未知阶段: $STAGE（可选 0..6 或 all）" >&2; exit 1 ;;
esac

echo "[run_all_paper] 阶段 $STAGE 完成 $(date '+%F %T')。产物根：$OUT"