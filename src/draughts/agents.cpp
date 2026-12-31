#include "draughts/agents.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace draughts {

int chooseRandomMove(const Board& b, std::mt19937_64& rng) {
    const auto& moves = b.legalMovesRef();
    if (moves.empty()) return -1;
    std::uniform_int_distribution<size_t> dist(0, moves.size() - 1);
    return moves[dist(rng)];
}

float evaluateBoardHeuristic(const Board& b, Side perspective) {
    if (b.isTerminal()) {
        bool hasWinner = false;
        const Side w = winnerSide(b.result(), hasWinner);
        if (!hasWinner) return 0.0f;
        return (w == perspective) ? 1.0f : -1.0f;
    }

    float whiteScore = 0.0f;
    float blackScore = 0.0f;

    for (int sq = 0; sq < kSquares; ++sq) {
        const Piece p = b.at(sq);
        if (p == kEmpty) continue;
        const int r = sqRow(sq);
        const int c = sqCol(sq);
        // Center control bonus
        const float centerBonus = (c >= 2 && c <= 7 && r >= 2 && r <= 7) ? 0.15f : 0.0f;

        switch (p) {
            case kWhiteMan: {
                // Advancement: row 9 -> 0, row 0 -> 9
                const float adv = static_cast<float>(9 - r) * 0.06f;
                const float backRank = (r == 9) ? 0.15f : 0.0f;
                whiteScore += 1.0f + adv + centerBonus + backRank;
                break;
            }
            case kWhiteKing:
                whiteScore += 3.2f + centerBonus * 1.5f;
                break;
            case kBlackMan: {
                const float adv = static_cast<float>(r) * 0.06f;
                const float backRank = (r == 0) ? 0.15f : 0.0f;
                blackScore += 1.0f + adv + centerBonus + backRank;
                break;
            }
            case kBlackKing:
                blackScore += 3.2f + centerBonus * 1.5f;
                break;
            default:
                break;
        }
    }

    const float diff = (perspective == Side::White) ? (whiteScore - blackScore)
                                                    : (blackScore - whiteScore);
    return std::tanh(diff / 10.0f);
}

int chooseGreedyMove(const Board& b) {
    const auto& moves = b.legalMovesRef();
    if (moves.empty()) return -1;
    if (moves.size() == 1) return moves[0];

    const Side me = b.toMove();
    Board copy = b;
    int bestMove = moves[0];
    float bestScore = -std::numeric_limits<float>::infinity();

    for (int a : moves) {
        copy.play(a);
        // If still mid-capture or opponent's turn, evaluate 1-ply minimax
        float score = 0.0f;
        if (copy.isTerminal()) {
            score = evaluateBoardHeuristic(copy, me) * 10.0f;
        } else if (copy.toMove() == me) {
            // Mid-capture continuation: take max over remaining steps
            score = evaluateBoardHeuristic(copy, me);
        } else {
            // Opponent's best immediate reply (2-ply minimax)
            const auto& oppMoves = copy.legalMovesRef();
            if (oppMoves.empty()) {
                score = 10.0f;
            } else {
                float worst = std::numeric_limits<float>::infinity();
                for (int oa : oppMoves) {
                    copy.play(oa);
                    const float s = evaluateBoardHeuristic(copy, me);
                    copy.undo();
                    if (s < worst) worst = s;
                }
                score = worst;
            }
        }
        copy.undo();

        if (score > bestScore) {
            bestScore = score;
            bestMove = a;
        }
    }
    return bestMove;
}

}  // namespace draughts
