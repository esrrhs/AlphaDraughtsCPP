# AlphaDraughtsCPP

[![CI](https://github.com/esrrhs/AlphaDraughtsCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/AlphaDraughtsCPP/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![LibTorch](https://img.shields.io/badge/LibTorch-PyTorch%20C%2B%2B-EE4C2C.svg)](https://pytorch.org/cppdocs/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)

Pure C++20 + LibTorch implementation of a 10×10 International Draughts (FMJD rules) reinforcement learning AI, trained with On-policy PPO Actor-Critic (GroupNorm + GlobalPool residual CNN), historical league opponent pool, and potential-based reward shaping (PBRS).

[中文 README](README_zh.md)

## Features

- **10×10 International Draughts Rules** (`src/draughts/board.*`):
  - Standard 50 dark squares (`0..49`, FMJD `1..50`), White moves first.
  - Men move 1 diagonal forward and capture forward or backward; flying kings slide any diagonal distance for quiet moves and captures.
  - Mandatory capture with maximum-capture priority; multi-captures executed as atomic steps (captured pieces remain on the board as obstacles until turn end; crowning occurs only if a man finishes its turn on the opponent's back rank).
  - 25-move king-only draw rule (50 plies), threefold repetition draw, max-ply cap, and full `undo()` support.
  - Action space: `50 origin squares × 4 diagonal directions × 9 distances = 1800`, with 180° canonical perspective flipping (`canonicalAction`).
- **State Features & Rule Agent** (`src/draughts/features.*`, `src/draughts/agents.*`):
  - 8 canonical `10×10` planes: own men, own kings, opponent men, opponent kings, mid-capture piece, already-captured blocking pieces, dark-square mask, and normalized no-progress ply counter.
  - 2-ply heuristic `greedy` rule opponent and PBRS potential evaluation.
- **PPO Actor-Critic** (`src/torch_nn/ppo_models.*`, `src/torch_nn/ppo_learner.*`):
  - Independent **Actor** and **Critic** with GroupNorm + GlobalPool residual blocks; zero-initialized final layers.
  - Policy head outputs 36 directional-distance channels over `10×10`, gathered at the 50 dark squares (`1800` logits) and masked by legal actions (`-1e9`).
  - Clipped surrogate objective + entropy regularization, KL early stopping, gradient clipping, and optional MCTS Expert Iteration distillation.
- **Rollout League & Evaluation** (`src/algo/rollout.*`, `src/algo/eval_actor.*`, `src/algo/mcts.*`):
  - Synchronous batched self-play against current policy, frozen historical snapshots (recent + geometric archive), greedy rule agent, or optional PUCT MCTS search opponent.
  - Periodic evaluation against `greedy` written to `eval_vs_greedy.csv`, plus per-update `train_metrics.csv`.

## Build

```bash
export CMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure
```

Make sure LibTorch shared libraries are on the dynamic linker path:

```bash
export LD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$LD_LIBRARY_PATH   # Linux
export DYLD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$DYLD_LIBRARY_PATH # macOS
```

## Training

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

On CUDA machines, pass `--backend cuda` and scale up `--channels 64 --blocks 4 --games 512`. To resume from a checkpoint, add `--resume ckpt_ppo32`.

## Evaluation

```bash
# Against greedy rule agent
./build/alphadraughts_eval --ckpt ckpt_ppo32 --games 100 --opponent greedy

# Against another checkpoint
./build/alphadraughts_eval --ckpt ckpt_ppo32 --games 100 --opponent ckpt --opp-ckpt other_ckpt
```

## License

MIT License — see [LICENSE](LICENSE).
