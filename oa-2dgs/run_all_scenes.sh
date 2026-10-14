#!/bin/bash
# =============================================================================
# run_all_scenes.sh
# 自动遍历 tobacco_test/ 下所有场景子目录，依次运行 2DGS 训练。
#
# 用法：
#   基础训练（vanilla 2DGS）：
#     bash run_all_scenes.sh
#
#   消融实验（可叠加 flag）：
#     bash run_all_scenes.sh --use_mask
#     bash run_all_scenes.sh --use_occlusion
#     bash run_all_scenes.sh --use_mask --use_occlusion
#
# 输出目录结构：
#   output/<场景名>/          （无消融 flag）
#   output/<场景名>_mask/     （--use_mask）
#   output/<场景名>_occ/      （--use_occlusion）
#   output/<场景名>_full/     （两者都有）
# =============================================================================

# ----------------------- 路径配置（按需修改） -----------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # 脚本所在目录（项目根目录）
DATA_ROOT="${SCRIPT_DIR}/tobacco_test"                         # 数据根目录
OUTPUT_ROOT="${SCRIPT_DIR}/output"                             # 输出根目录
LOG_ROOT="${SCRIPT_DIR}/logs"                                  # 日志根目录
TRAIN_SCRIPT="${SCRIPT_DIR}/train.py"                          # train.py 路径
# -------------------------------------------------------------------

# ----------------------- 解析消融 flag -----------------------
USE_MASK=false
USE_OCC=false
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --use_mask)      USE_MASK=true;  EXTRA_ARGS+=("--use_mask")  ;;
        --use_occlusion) USE_OCC=true;   EXTRA_ARGS+=("--use_occlusion") ;;
        *)               EXTRA_ARGS+=("$arg") ;;   # 其他参数原样传给 train.py
    esac
done

# 根据消融 flag 生成输出后缀
if   $USE_MASK && $USE_OCC; then SUFFIX="_full"
elif $USE_MASK;              then SUFFIX="_mask"
elif $USE_OCC;               then SUFFIX="_occ"
else                              SUFFIX=""
fi
# -------------------------------------------------------------------

# ----------------------- 前置检查 -----------------------
if [ ! -d "${DATA_ROOT}" ]; then
    echo "[ERROR] 数据目录不存在: ${DATA_ROOT}"
    exit 1
fi

if [ ! -f "${TRAIN_SCRIPT}" ]; then
    echo "[ERROR] 找不到 train.py: ${TRAIN_SCRIPT}"
    exit 1
fi

mkdir -p "${OUTPUT_ROOT}"
mkdir -p "${LOG_ROOT}"
# -------------------------------------------------------

# ----------------------- 收集场景列表 -----------------------
SCENES=()
for d in "${DATA_ROOT}"/*/; do
    [ -d "$d" ] && SCENES+=("$d")
done

if [ ${#SCENES[@]} -eq 0 ]; then
    echo "[ERROR] tobacco_test/ 下没有找到任何子目录"
    exit 1
fi
# -----------------------------------------------------------

# ----------------------- 打印运行计划 -----------------------
echo "============================================================"
echo "  2DGS 批量训练脚本"
echo "============================================================"
echo "  项目根目录  : ${SCRIPT_DIR}"
echo "  数据目录    : ${DATA_ROOT}"
echo "  输出目录    : ${OUTPUT_ROOT}"
echo "  日志目录    : ${LOG_ROOT}"
echo "  消融 flag   : ${EXTRA_ARGS[*]:-（无，Baseline 模式）}"
echo "  输出后缀    : ${SUFFIX:-（无）}"
echo "  共找到场景  : ${#SCENES[@]} 个"
echo "------------------------------------------------------------"
for s in "${SCENES[@]}"; do
    echo "    $(basename "$s")"
done
echo "============================================================"
echo ""
# -----------------------------------------------------------

# ----------------------- 统计变量 -----------------------
TOTAL=${#SCENES[@]}
PASS=0
FAIL=0
FAIL_LIST=()
START_ALL=$(date +%s)
# -------------------------------------------------------

# ----------------------- 主循环 -----------------------
for i in "${!SCENES[@]}"; do
    SCENE_PATH="${SCENES[$i]}"
    SCENE_NAME="$(basename "${SCENE_PATH%/}")"
    OUT_DIR="${OUTPUT_ROOT}/${SCENE_NAME}${SUFFIX}"
    LOG_FILE="${LOG_ROOT}/${SCENE_NAME}${SUFFIX}.log"
    IDX=$((i + 1))

    echo "------------------------------------------------------------"
    echo "  [${IDX}/${TOTAL}] 场景: ${SCENE_NAME}"
    echo "  输入路径  : ${SCENE_PATH}"
    echo "  输出路径  : ${OUT_DIR}"
    echo "  日志文件  : ${LOG_FILE}"
    echo "  开始时间  : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------------------------"

    START_SCENE=$(date +%s)

    # 构造完整训练命令
    CMD=(python "${TRAIN_SCRIPT}"
         -s "${SCENE_PATH}"
         --model_path "${OUT_DIR}"
         --eval
         "${EXTRA_ARGS[@]}")

    echo "  执行命令  : ${CMD[*]}"
    echo ""

    # 运行训练，同时输出到终端和日志文件
    "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
    EXIT_CODE=${PIPESTATUS[0]}

    END_SCENE=$(date +%s)
    ELAPSED=$(( END_SCENE - START_SCENE ))
    ELAPSED_FMT="$(printf '%02dh %02dm %02ds' $((ELAPSED/3600)) $(( (ELAPSED%3600)/60 )) $((ELAPSED%60)))"

    if [ ${EXIT_CODE} -eq 0 ]; then
        echo ""
        echo "  ✅ [${IDX}/${TOTAL}] ${SCENE_NAME} 训练完成  耗时: ${ELAPSED_FMT}"
        PASS=$((PASS + 1))
    else
        echo ""
        echo "  ❌ [${IDX}/${TOTAL}] ${SCENE_NAME} 训练失败（exit code: ${EXIT_CODE}）  耗时: ${ELAPSED_FMT}"
        echo "     详细日志: ${LOG_FILE}"
        FAIL=$((FAIL + 1))
        FAIL_LIST+=("${SCENE_NAME}")
    fi
    echo ""
done
# -------------------------------------------------------

# ----------------------- 汇总报告 -----------------------
END_ALL=$(date +%s)
TOTAL_ELAPSED=$(( END_ALL - START_ALL ))
TOTAL_FMT="$(printf '%02dh %02dm %02ds' $((TOTAL_ELAPSED/3600)) $(( (TOTAL_ELAPSED%3600)/60 )) $((TOTAL_ELAPSED%60)))"

echo "============================================================"
echo "  全部场景训练完成"
echo "  总耗时      : ${TOTAL_FMT}"
echo "  成功        : ${PASS} / ${TOTAL}"
echo "  失败        : ${FAIL} / ${TOTAL}"
if [ ${FAIL} -gt 0 ]; then
    echo "  失败场景列表："
    for s in "${FAIL_LIST[@]}"; do
        echo "    - ${s}  （日志: ${LOG_ROOT}/${s}${SUFFIX}.log）"
    done
fi
echo "  结果保存于  : ${OUTPUT_ROOT}/"
echo "============================================================"

# 有失败场景时以非零退出码退出，方便 CI/脚本链式调用检测
[ ${FAIL} -eq 0 ] && exit 0 || exit 1