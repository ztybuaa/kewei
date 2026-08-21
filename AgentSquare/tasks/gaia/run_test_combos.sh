#!/bin/bash
# 用 level2 前5道题快速测试不同模块组合
# 每个维度的选项都有覆盖，便于对比各模块的真实效果
# 用法: bash run_test_combos.sh

cd "$(dirname "$0")"

COMMON="--model deepseek-chat --split validation --subset 2023_level2 --max_steps 25 --dataset_indices 0-4"

echo "========================================="
echo "组合1: none + react + none + none (纯react基线)"
echo "========================================="
python3 gaia_run_agentsquare.py $COMMON \
    --planning none --reasoning react --tooluse none --memory none

echo ""
echo "========================================="
echo "组合2: gaia + react + none + none (加gaia规划)"
echo "========================================="
python3 gaia_run_agentsquare.py $COMMON \
    --planning gaia --reasoning react --tooluse none --memory none

echo ""
echo "========================================="
echo "组合3: gaia + react + former + none (加former工具投票)"
echo "========================================="
python3 gaia_run_agentsquare.py $COMMON \
    --planning gaia --reasoning react --tooluse former --memory none

echo ""
echo "========================================="
echo "组合4: gaia + react + anytool + none (加anytool分类选工具)"
echo "========================================="
python3 gaia_run_agentsquare.py $COMMON \
    --planning gaia --reasoning react --tooluse anytool --memory none

echo ""
echo "========================================="
echo "组合5: gaia + react + none + session (加session记忆)"
echo "========================================="
python3 gaia_run_agentsquare.py $COMMON \
    --planning gaia --reasoning react --tooluse none --memory session

echo ""
echo "========================================="
echo "组合6: gaia + selfrefine + former + session (自修复+工具投票+记忆)"
echo "========================================="
python3 gaia_run_agentsquare.py $COMMON \
    --planning gaia --reasoning selfrefine --tooluse former --memory session

echo ""
echo "========================================="
echo "组合7: gaia + cot + anytool + none (CoT+分类选工具)"
echo "========================================="
python3 gaia_run_agentsquare.py $COMMON \
    --planning gaia --reasoning cot --tooluse anytool --memory none

echo ""
echo "========================================="
echo "组合8: deps + dilu + io + session (deps规划+专家prompt+io工具+记忆)"
echo "========================================="
python3 gaia_run_agentsquare.py $COMMON \
    --planning deps --reasoning dilu --tooluse io --memory session

echo ""
echo "========================================="
echo "全部测试完成！请对比 results/ 目录下的结果文件"
echo "========================================="
