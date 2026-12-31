#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "draughts/board.h"

namespace draughts {

constexpr int kNumSymmetries = 1;
constexpr int kInputPlanes = 8;
constexpr int kPolicySize = kActionSpace;  // 1800

using PolicyArray = std::array<float, kPolicySize>;

// Encode the board from the side-to-move's canonical perspective (current
// player's men always move UP toward row 0).
// Layout: [kInputPlanes][kBoardSize][kBoardSize], flattened (8 * 10 * 10 = 800).
//   plane 0: own men
//   plane 1: own kings
//   plane 2: opponent men
//   plane 3: opponent kings
//   plane 4: mid-capture piece (one-hot if mid-jump, else 0)
//   plane 5: pieces already jumped in current multi-capture (still blocking)
//   plane 6: dark squares mask (1 on playable dark squares, 0 on light squares)
//   plane 7: no-progress ply counter normalized to [0, 1]
void encodeBoard(const Board& b, float* out);

// Fill a [kPolicySize] float mask (1.0f for legal canonical actions, 0.0f
// otherwise) from the current board.
void encodeLegalMask(const Board& b, float* maskOut);

// Compact replay state for MCTS / supervised distillation.
struct Sample {
    std::array<float, kInputPlanes * kGridCells> obs{};
    std::vector<int> legalCanonicalActions;
    PolicyArray policy{};  // indexed in canonical action space
    float value = 0.0f;
};

Sample makeSample(const Board& b, const PolicyArray& canonicalPolicy, float value);

}  // namespace draughts
