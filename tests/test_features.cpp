#include <gtest/gtest.h>

#include <array>

#include "draughts/board.h"
#include "draughts/features.h"

using namespace draughts;

TEST(DraughtsFeaturesTest, EncodeInitialBoardAndCanonicalAction) {
    Board b;
    std::array<float, kInputPlanes * kGridCells> obs{};
    encodeBoard(b, obs.data());

    // Plane 0 (own men) = 20, Plane 2 (opp men) = 20, Plane 6 (dark squares) = 50
    float sumOwn = 0, sumOpp = 0, sumDark = 0;
    for (int i = 0; i < kGridCells; ++i) {
        sumOwn += obs[0 * kGridCells + i];
        sumOpp += obs[2 * kGridCells + i];
        sumDark += obs[6 * kGridCells + i];
    }
    EXPECT_FLOAT_EQ(sumOwn, 20.0f);
    EXPECT_FLOAT_EQ(sumOpp, 20.0f);
    EXPECT_FLOAT_EQ(sumDark, 50.0f);

    // Canonical action is self-inverse for both sides
    for (int a : b.legalMovesRef()) {
        EXPECT_EQ(canonicalAction(canonicalAction(a, Side::White), Side::White), a);
        EXPECT_EQ(canonicalAction(canonicalAction(a, Side::Black), Side::Black), a);
    }

    std::array<float, kPolicySize> mask{};
    encodeLegalMask(b, mask.data());
    float maskSum = 0;
    for (float v : mask) maskSum += v;
    EXPECT_FLOAT_EQ(maskSum, static_cast<float>(b.legalMovesRef().size()));
}
