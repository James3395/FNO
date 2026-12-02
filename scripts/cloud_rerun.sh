#!/usr/bin/env bash
# =============================================================================
# GeoMSFNO 补实验一键脚本（Linux 云服务器，单卡/多卡均可）
#
# 覆盖：基线（pure FNO / U-Net / MLP）、架构消融、损失消融、
#       压力重参数化（p_center 为关键）、多种子统计。
#
# 用法：
#   chmod +x scripts/cloud_rerun.sh
#   bash scripts/cloud_rerun.sh                       # 顺序跑完全部批次
#   bash scripts/cloud_rerun.sh batch1                # 只跑某一批次（batch1..batch4）
#
#   export FNO_DATA_ROOT=/root/FNO/dataset            # 数据位置（也可加 --data-root）
#   export FNO_CACHE_DIR=/root/FNO/dataset_cache      # 可选：开启 SDF 缓存加速
#   nohup bash scripts/cloud_rerun.sh all > rerun.log 2>&1 &
#
# 说明：
#   - 统一 50 epoch 预算 + best.pth 评估（验证误差 ~epoch 5 即饱和，公平且省时）；
#   - 支持断点续跑：中断后重新执行同一条命令，已完成的变体自动跳过；
#   - 每个变体结果即时写盘，中途被 kill 不会丢已完成部分；
#   - 结果位置见运行结束打印的输出目录，或找最近一次：
#       ls -dt outputs/output_*/ablation/ablation_results.json | head -1
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${BASE:-configs/cloud_ablation.yaml}"
PY="${PY:-python}"
EXTRA_ARGS="${EXTRA_ARGS:-}"     # 例如 EXTRA_ARGS="--max-samples 2000"

# 归一化统计：优先用环境变量指定，否则自动找最近一次运行产出的
if [ -z "${NORM:-}" ]; then
  NORM="$(ls -dt outputs/output_*/norm_stats.json 2>/dev/null | head -1 || true)"
fi

batch="${1:-all}"

run () {  # run <variants...>
  echo "================================================================"
  echo "[cloud_rerun] $(date '+%F %T')  variants: $*"
  echo "================================================================"
  args=(scripts/run_ablation.py --base "$BASE" --variants "$@" --tag "ablation")
  if [ -n "$NORM" ] && [ -f "$NORM" ]; then
    args+=(--norm-stats "$NORM")
  fi
  # shellcheck disable=SC2206
  $PY "${args[@]}" $EXTRA_ARGS
}

run_seeds () {  # run_seeds <variant> <seeds...>
  local variant="$1"; shift
  echo "================================================================"
  echo "[cloud_rerun] $(date '+%F %T')  variant: $variant  seeds: $*"
  echo "================================================================"
  args=(scripts/run_ablation.py --base "$BASE" --variants "$variant"
        --seeds "$@" --tag "ablation")
  if [ -n "$NORM" ] && [ -f "$NORM" ]; then
    args+=(--norm-stats "$NORM")
  fi
  # shellcheck disable=SC2206
  $PY "${args[@]}" $EXTRA_ARGS
}

case "$batch" in
  batch1)   # 主模型(同预算重训) + 三个基线
    run GeoMSFNO_full pure_FNO UNet MLP
    ;;
  batch2)   # 架构开关 × 损失开关
    run wo_multiscale wo_local_bypass wo_film wo_grad_loss wo_cont_loss wo_nearwall
    ;;
  batch3)   # 压力重参数化，p_center 为关键实验
    run p_center p_over_q p_center_over_q
    ;;
  batch4)   # 多种子统计，配合已完成的 seed=0 得均值 ± 方差
    run_seeds GeoMSFNO_full 1 2
    ;;
  batch5)   # 容量匹配 + 融合机制 + 分支互补 + SDF 消融（R2-6 / R6-Q3 / Q4）
    run fno_capmatch single_high fusion_uniform fusion_global fusion_coord \
        branch_no12 branch_no24 branch_no48 wo_sdf
    ;;
  batch6)   # 连续性损失物理尺度修正对照（R2-7 / R6-Q1）；默认 full 为论文 legacy 口径
    run full_physcont
    ;;
  all)
    bash "$0" batch1
    bash "$0" batch2
    bash "$0" batch3
    bash "$0" batch4
    bash "$0" batch5
    bash "$0" batch6
    ;;
  *)
    echo "未知批次: $batch（可选 batch1..batch6，或不带参数全跑）" >&2
    exit 1
    ;;
esac

echo "[cloud_rerun] 批次 $batch 完成。最新结果："
ls -dt outputs/output_*/ablation/ablation_results.json 2>/dev/null | head -1 || true
