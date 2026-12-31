#include "torch_nn/model.h"

namespace torch_nn {

namespace {

torch::Tensor makeDarkSquareIndices() {
    std::vector<int64_t> idx;
    idx.reserve(draughts::kSquares);
    for (int sq = 0; sq < draughts::kSquares; ++sq) {
        idx.push_back(static_cast<int64_t>(draughts::sqRow(sq) * draughts::kBoardSize +
                                           draughts::sqCol(sq)));
    }
    return torch::tensor(idx, torch::TensorOptions().dtype(torch::kInt64));
}

}  // namespace

ResBlockImpl::ResBlockImpl(int64_t channels) {
    conv1 = register_module("conv1", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(channels, channels, 3).padding(1).bias(false)));
    bn1 = register_module("bn1", torch::nn::BatchNorm2d(channels));
    conv2 = register_module("conv2", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(channels, channels, 3).padding(1).bias(false)));
    bn2 = register_module("bn2", torch::nn::BatchNorm2d(channels));
}

torch::Tensor ResBlockImpl::forward(torch::Tensor x) {
    auto out = torch::relu(bn1(conv1(x)));
    out = bn2(conv2(out));
    return torch::relu(out + x);
}

DraughtsNetImpl::DraughtsNetImpl(const ModelConfig& cfg) : config(cfg) {
    const int64_t c = cfg.channels;
    darkIdx = register_buffer("darkIdx", makeDarkSquareIndices());

    convIn = register_module("convIn", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(draughts::kInputPlanes, c, 3).padding(1).bias(false)));
    bnIn = register_module("bnIn", torch::nn::BatchNorm2d(c));

    blocks.reserve(cfg.blocks);
    for (int64_t i = 0; i < cfg.blocks; ++i) {
        blocks.push_back(register_module("block_" + std::to_string(i), ResBlock(c)));
    }

    policyConv = register_module("policyConv", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(c, c, 3).padding(1).bias(false)));
    policyBn = register_module("policyBn", torch::nn::BatchNorm2d(c));
    policyOut = register_module("policyOut", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(c, draughts::kActionsPerSq, 1).bias(true)));

    valueConv = register_module("valueConv", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(c, 8, 1).bias(false)));
    valueBn = register_module("valueBn", torch::nn::BatchNorm2d(8));
    valueFc1 = register_module("valueFc1", torch::nn::Linear(8 * draughts::kGridCells, cfg.valueHidden));
    valueFc2 = register_module("valueFc2", torch::nn::Linear(cfg.valueHidden, 1));
}

std::pair<torch::Tensor, torch::Tensor> DraughtsNetImpl::forward(const torch::Tensor& x) {
    auto h = torch::relu(bnIn(convIn(x)));
    for (auto& blk : blocks) {
        h = blk->forward(h);
    }

    auto p = torch::relu(policyBn(policyConv(h)));
    p = policyOut(p);  // [B, 36, 10, 10]
    const int64_t B = p.size(0);
    p = p.reshape({B, draughts::kActionsPerSq, draughts::kGridCells});  // [B, 36, 100]
    p = p.index_select(2, darkIdx);                                     // [B, 36, 50]
    p = p.permute({0, 2, 1}).contiguous().reshape({B, draughts::kPolicySize});  // [B, 1800]

    auto v = torch::relu(valueBn(valueConv(h)));
    v = v.reshape({B, -1});
    v = torch::relu(valueFc1(v));
    v = torch::tanh(valueFc2(v)).squeeze(-1);  // [B]
    return {p, v};
}

void DraughtsNetImpl::save(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    torch::nn::Module::save(archive);
    archive.save_to(path);
}

void DraughtsNetImpl::load(const std::string& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    torch::nn::Module::load(archive);
}

}  // namespace torch_nn
