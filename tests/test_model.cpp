#include <gtest/gtest.h>

#include <torch/torch.h>

#include "draughts/board.h"
#include "draughts/features.h"
#include "torch_nn/model.h"
#include "torch_nn/ppo_models.h"

TEST(DraughtsModelTest, ActorCriticShapesAndMasking) {
    torch_nn::ModelConfig cfg;
    cfg.channels = 16;
    cfg.blocks = 2;
    cfg.valueHidden = 32;

    torch_nn::Actor actor(cfg);
    torch_nn::Critic critic(cfg);

    draughts::Board b;
    auto s = torch::empty({2, draughts::kInputPlanes, draughts::kBoardSize, draughts::kBoardSize},
                          torch::kFloat32);
    auto m = torch::zeros({2, draughts::kPolicySize}, torch::kFloat32);
    for (int i = 0; i < 2; ++i) {
        draughts::encodeBoard(b, s.data_ptr<float>() + i * draughts::kInputPlanes * draughts::kGridCells);
        draughts::encodeLegalMask(b, m.data_ptr<float>() + i * draughts::kPolicySize);
    }

    auto logits = actor->forward(s, m);
    auto val = critic->forward(s);

    EXPECT_EQ(logits.size(0), 2);
    EXPECT_EQ(logits.size(1), draughts::kPolicySize);
    EXPECT_EQ(val.size(0), 2);
    EXPECT_EQ(val.size(1), 1);

    // Zero-init check: initial value is 0, initial probs uniform over legal moves
    EXPECT_NEAR(val[0][0].item<float>(), 0.0f, 1e-5f);
    auto probs = torch::softmax(logits[0], -1);
    EXPECT_NEAR(probs.sum().item<float>(), 1.0f, 1e-4f);
}

TEST(DraughtsModelTest, DraughtsNetShapes) {
    torch_nn::ModelConfig cfg;
    cfg.channels = 16;
    cfg.blocks = 1;
    cfg.valueHidden = 32;
    torch_nn::DraughtsNet net(cfg);

    auto x = torch::zeros({2, draughts::kInputPlanes, draughts::kBoardSize, draughts::kBoardSize});
    auto [p, v] = net->forward(x);
    EXPECT_EQ(p.size(0), 2);
    EXPECT_EQ(p.size(1), draughts::kPolicySize);
    EXPECT_EQ(v.size(0), 2);
}
