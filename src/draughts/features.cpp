#include "draughts/features.h"

#include <algorithm>
#include <cstring>

namespace draughts {

void encodeBoard(const Board& b, float* out) {
    constexpr int kPlaneSize = kGridCells;
    std::memset(out, 0, sizeof(float) * kInputPlanes * kPlaneSize);

    const Side me = b.toMove();
    const bool flip = (me == Side::Black);

    float* pOwnMan = out + 0 * kPlaneSize;
    float* pOwnKing = out + 1 * kPlaneSize;
    float* pOppMan = out + 2 * kPlaneSize;
    float* pOppKing = out + 3 * kPlaneSize;
    float* pMidCap = out + 4 * kPlaneSize;
    float* pCapMask = out + 5 * kPlaneSize;
    float* pDark = out + 6 * kPlaneSize;
    float* pNoProg = out + 7 * kPlaneSize;

    const int midSq = b.midCaptureSq();
    const uint64_t capMask = b.capturedMask();

    for (int sq = 0; sq < kSquares; ++sq) {
        const int cSq = flip ? flipSq(sq) : sq;
        const int idx = sqRow(cSq) * kBoardSize + sqCol(cSq);
        pDark[idx] = 1.0f;

        const Piece p = b.at(sq);
        if (p != kEmpty) {
            if (isOwnPiece(p, me)) {
                if (isMan(p)) pOwnMan[idx] = 1.0f;
                else pOwnKing[idx] = 1.0f;
            } else {
                if (isMan(p)) pOppMan[idx] = 1.0f;
                else pOppKing[idx] = 1.0f;
            }
        }
        if (sq == midSq) pMidCap[idx] = 1.0f;
        if ((capMask & (1ULL << sq)) != 0) pCapMask[idx] = 1.0f;
    }

    const float noProgVal =
        std::min(1.0f, static_cast<float>(b.noProgressPlies()) /
                           static_cast<float>(kNoProgressDrawPlies));
    for (int i = 0; i < kPlaneSize; ++i) {
        pNoProg[i] = noProgVal;
    }
}

void encodeLegalMask(const Board& b, float* maskOut) {
    std::memset(maskOut, 0, sizeof(float) * kPolicySize);
    const Side me = b.toMove();
    for (int a : b.legalMovesRef()) {
        const int ca = canonicalAction(a, me);
        maskOut[ca] = 1.0f;
    }
}

Sample makeSample(const Board& b, const PolicyArray& canonicalPolicy, float value) {
    Sample s;
    encodeBoard(b, s.obs.data());
    const Side me = b.toMove();
    s.legalCanonicalActions.reserve(b.legalMovesRef().size());
    for (int a : b.legalMovesRef()) {
        s.legalCanonicalActions.push_back(canonicalAction(a, me));
    }
    s.policy = canonicalPolicy;
    s.value = value;
    return s;
}

}  // namespace draughts
