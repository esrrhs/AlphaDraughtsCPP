#include <gtest/gtest.h>

#include <random>

#include "draughts/agents.h"
#include "draughts/board.h"

using namespace draughts;

TEST(DraughtsBoardTest, InitialPosition) {
    Board b;
    EXPECT_EQ(b.toMove(), Side::White);
    EXPECT_EQ(b.countMen(Side::White), 20);
    EXPECT_EQ(b.countMen(Side::Black), 20);
    EXPECT_EQ(b.countKings(Side::White), 0);
    EXPECT_EQ(b.countKings(Side::Black), 0);
    EXPECT_FALSE(b.isTerminal());
    // White's front row (row 6: squares 30..34) has 9 legal opening moves:
    // sq 30 (6,1) -> (5,0),(5,2): 2; sq 31 -> 2; sq 32 -> 2; sq 33 -> 2; sq 34 (6,9) -> (5,8): 1
    EXPECT_EQ(b.legalMovesRef().size(), 9u);
}

TEST(DraughtsBoardTest, MandatoryMaxCaptureAndMultiJump) {
    Board b;
    b.clear();
    // White man at (5,2) -> sq 26
    // Black men at (4,3) -> sq 21, and (2,3) -> sq 11 (2-jump path: (5,2)->(3,4)->(1,2))
    // Another Black man at (4,1) -> sq 20 (1-jump path: (5,2)->(3,0))
    b.setPiece(rcToSq(5, 2), kWhiteMan);
    b.setPiece(rcToSq(4, 3), kBlackMan);
    b.setPiece(rcToSq(2, 3), kBlackMan);
    b.setPiece(rcToSq(4, 1), kBlackMan);
    b.setToMove(Side::White);
    b.finalizeSetup();

    // Must choose the 2-capture path starting with (5,2)->(3,4), dir=1 (up-right), dist=2
    ASSERT_EQ(b.legalMovesRef().size(), 1u);
    const int firstJump = encodeAction(rcToSq(5, 2), 1, 2);
    EXPECT_EQ(b.legalMovesRef()[0], firstJump);

    EXPECT_TRUE(b.play(firstJump));
    // Still White's turn, mid-capture at (3,4)
    EXPECT_EQ(b.toMove(), Side::White);
    EXPECT_EQ(b.midCaptureSq(), rcToSq(3, 4));
    ASSERT_EQ(b.legalMovesRef().size(), 1u);
    const int secondJump = encodeAction(rcToSq(3, 4), 0, 2);
    EXPECT_EQ(b.legalMovesRef()[0], secondJump);

    EXPECT_TRUE(b.play(secondJump));
    // Turn finished, both captured Black men removed
    EXPECT_EQ(b.toMove(), Side::Black);
    EXPECT_EQ(b.midCaptureSq(), -1);
    EXPECT_EQ(b.at(rcToSq(1, 2)), kWhiteMan);
    EXPECT_EQ(b.at(rcToSq(4, 3)), kEmpty);
    EXPECT_EQ(b.at(rcToSq(2, 3)), kEmpty);
    EXPECT_EQ(b.countPieces(Side::Black), 1);
}

TEST(DraughtsBoardTest, ManBackwardCaptureAndCrowningOnlyAtEnd) {
    Board b;
    b.clear();
    // White man at (2,3), Black man at (1,4) -> jumps to (0,5) [promotion rank],
    // then must jump backward over Black man at (1,6) to (2,7).
    // Under FMJD rules, it does NOT promote at (0,5) because it continues capturing!
    b.setPiece(rcToSq(2, 3), kWhiteMan);
    b.setPiece(rcToSq(1, 4), kBlackMan);
    b.setPiece(rcToSq(1, 6), kBlackMan);
    b.setToMove(Side::White);
    b.finalizeSetup();

    ASSERT_EQ(b.legalMovesRef().size(), 1u);
    EXPECT_TRUE(b.play(b.legalMovesRef()[0]));
    EXPECT_EQ(b.toMove(), Side::White);
    EXPECT_EQ(b.at(rcToSq(0, 5)), kWhiteMan);  // not crowned mid-capture
    ASSERT_EQ(b.legalMovesRef().size(), 1u);
    EXPECT_TRUE(b.play(b.legalMovesRef()[0]));
    EXPECT_EQ(b.at(rcToSq(2, 7)), kWhiteMan);  // finished on row 2, still a man
}

TEST(DraughtsBoardTest, FlyingKingAndUndo) {
    Board b;
    b.clear();
    b.setPiece(rcToSq(9, 0), kWhiteKing);
    b.setPiece(rcToSq(5, 4), kBlackMan);
    b.setToMove(Side::White);
    b.finalizeSetup();

    // Flying king on (9,0) can jump over (5,4) and land on (4,5), (3,6), (2,7), (1,8), (0,9) -> 5 landings
    EXPECT_EQ(b.legalMovesRef().size(), 5u);
    const uint64_t hBefore = b.hash();
    const int action = b.legalMovesRef()[0];
    EXPECT_TRUE(b.play(action));
    EXPECT_TRUE(b.undo());
    EXPECT_EQ(b.hash(), hBefore);
    EXPECT_EQ(b.at(rcToSq(9, 0)), kWhiteKing);
    EXPECT_EQ(b.at(rcToSq(5, 4)), kBlackMan);
}

TEST(DraughtsBoardTest, RandomPlayoutTerminates) {
    Board b;
    std::mt19937_64 rng(42);
    while (!b.isTerminal()) {
        int a = chooseRandomMove(b, rng);
        ASSERT_GE(a, 0);
        ASSERT_TRUE(b.play(a));
    }
    EXPECT_TRUE(b.isTerminal());
}
