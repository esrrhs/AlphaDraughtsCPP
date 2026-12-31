#pragma once

#include <torch/torch.h>

#include <string>
#include <utility>
#include <vector>

#include "draughts/board.h"
#include "draughts/features.h"

namespace torch_nn {

struct ModelConfig {
    int64_t channels = 64;
    int64_t blocks = 4;
    int64_t valueHidden = 128;
};

struct ResBlockImpl : torch::nn::Module {
    explicit ResBlockImpl(int64_t channels);
    torch::Tensor forward(torch::Tensor x);

    torch::nn::Conv2d conv1{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::BatchNorm2d bn2{nullptr};
};
TORCH_MODULE(ResBlock);

// AlphaZero-style residual policy+value network for 10x10 International Draughts.
// Input:  [B, 8, 10, 10] canonical planes
// Output: policy logits [B, 1800] and tanh value [B] (side-to-move view).
class DraughtsNetImpl : public torch::nn::Module {
public:
    explicit DraughtsNetImpl(const ModelConfig& cfg);

    std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& x);

    void save(const std::string& path) const;
    void load(const std::string& path);

    ModelConfig config;
    torch::Tensor darkIdx;  // [50] int64 indices of dark squares in flattened 10x10
    torch::nn::Conv2d convIn{nullptr};
    torch::nn::BatchNorm2d bnIn{nullptr};
    std::vector<ResBlock> blocks;
    torch::nn::Conv2d policyConv{nullptr};
    torch::nn::BatchNorm2d policyBn{nullptr};
    torch::nn::Conv2d policyOut{nullptr};
    torch::nn::Conv2d valueConv{nullptr};
    torch::nn::BatchNorm2d valueBn{nullptr};
    torch::nn::Linear valueFc1{nullptr};
    torch::nn::Linear valueFc2{nullptr};
};
TORCH_MODULE(DraughtsNet);

}  // namespace torch_nn
