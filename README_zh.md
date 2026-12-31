# AlphaDraughtsCPP

[![CI](https://github.com/esrrhs/AlphaDraughtsCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/AlphaDraughtsCPP/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![LibTorch](https://img.shields.io/badge/LibTorch-PyTorch%20C%2B%2B-EE4C2C.svg)](https://pytorch.org/cppdocs/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)

纯 C++20 + LibTorch 实现的 10×10 标准百格国际跳棋（FMJD 规则）强化学习 AI，采用 On-policy PPO Actor-Critic（GroupNorm + GlobalPool 残差 CNN）、历史对手池联赛与势能差分奖励（PBRS）进行训练。

[English README](README.md)

## 功能特性

- **10×10 百格国际跳棋规则**（`src/draughts/board.*`）：
  - 标准 50 个深色格（`0..49`，对应 FMJD `1..50`），白方先行。
  - 兵斜前走 1 格、前后跳吃；飞王四向任意距离滑行与长距跳吃。
  - 完整实现 FMJD **有吃必吃、吃多优先**、**连跳按原子步执行**（被吃子留盘占位直至回合结束，仅回合结束落于底线才升王）。
  - 支持 25 步纯王棋无进展和棋（50 ply）、三次重复局面和棋、最大步数和棋及 `undo()` 回退。
  - 动作空间：`50 起点 × 4 对角方向 × 9 步长 = 1800`，支持按当前行棋方 180° 翻转的规范视角（`canonicalAction`）。
- **状态特征与规则对手**（`src/draughts/features.*`、`src/draughts/agents.*`）：
  - 8 平面 `10×10` 规范视角输入：己方兵、己方王、对方兵、对方王、连跳中棋子、本回合已吃占位子、深色格掩码、无进展步数归一化平面。
  - 2-ply 启发式 `greedy` 规则对手与 PBRS 势能评估函数。
- **PPO 模型与训练器**（`src/torch_nn/ppo_models.*`、`src/torch_nn/ppo_learner.*`）：
  - 独立的 **Actor** 与 **Critic**（GroupNorm + GlobalPool 残差主干，末层零初始化）。
  - 策略头输出 `36 × 10 × 10` 卷积特征，按 50 个深色格索引展开为 `1800` 维 logits，非法动作掩码为 `-1e9`。
  - 独立 Adam、PPO clipped surrogate + 熵正则、KL 提前停止、梯度裁剪，并保留可选 MCTS 蒸馏接口。
- **Rollout 联赛与评测**（`src/algo/rollout.*`、`src/algo/eval_actor.*`、`src/algo/mcts.*`）：
  - 支持纯自对弈、历史池冻结快照（recent + 几何归档 archive）、`greedy` 规则对手及可选 PUCT MCTS 搜索对手。
  - 每轮记录 `train_metrics.csv`，周期评测对战 `greedy` 写入 `eval_vs_greedy.csv`。

## 构建

```bash
export CMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure
```

运行前需配置 LibTorch 动态库路径：

```bash
export LD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$LD_LIBRARY_PATH   # Linux
export DYLD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$DYLD_LIBRARY_PATH # macOS
```

## 训练

```bash
./build/alphadraughts_train \
    --backend cpu --threads 2 --torch-threads 2 \
    --updates 100000 \
    --channels 32 --blocks 3 --value-hidden 64 \
    --games 128 --epochs 2 --mb 2048 --lr 3e-4 \
    --clip 0.2 --ent 0.02 --gamma 1.0 --lambda 0.95 --target-kl 0.03 \
    --oracle-reward --oracle-coef 0.05 \
    --pool-size 16 --archive-size 16 --pool-every 20 \
    --historical-prob 0.15 --rule-opponent-prob 0.25 --random-open-plies 4 \
    --out ckpt_ppo32 --eval-every 25 --eval-games 40 --snapshot-every 50 --seed 1
```

CUDA 机器上可切换 `--backend cuda` 并增大网络与批量（如 `--channels 64 --blocks 4 --games 512`）。续训只需添加 `--resume ckpt_ppo32`。

## 独立评测

```bash
# 对战 greedy 规则对手
./build/alphadraughts_eval --ckpt ckpt_ppo32 --games 100 --opponent greedy

# 对战另一检查点
./build/alphadraughts_eval --ckpt ckpt_ppo32 --games 100 --opponent ckpt --opp-ckpt other_ckpt
```

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
