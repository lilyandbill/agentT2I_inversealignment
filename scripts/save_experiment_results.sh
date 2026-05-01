#!/bin/bash

# 保存实验结果脚本

# 配置参数
EXPERIMENT_NAME="realimage_40_v1"
RESULTS_DIR="agentT2I_inversealignment/results/${EXPERIMENT_NAME}"

# 创建结果目录
echo "Creating results directory: ${RESULTS_DIR}"
mkdir -p "${RESULTS_DIR}"

# 复制结果文件
echo "Copying experiment results..."

# CSV文件
cp agentT2I_inversealignment/outputs/features.csv "${RESULTS_DIR}/"
cp agentT2I_inversealignment/outputs/evaluation_summary.csv "${RESULTS_DIR}/"
cp agentT2I_inversealignment/outputs/evaluation_predictions.csv "${RESULTS_DIR}/"
cp agentT2I_inversealignment/outputs/case_study.csv "${RESULTS_DIR}/"

# JSON文件
cp agentT2I_inversealignment/outputs/train_metrics.json "${RESULTS_DIR}/"
cp agentT2I_inversealignment/outputs/evaluation_metrics.json "${RESULTS_DIR}/"

echo "✅ Results saved to: ${RESULTS_DIR}"
ls -lh "${RESULTS_DIR}"