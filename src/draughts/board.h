#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace draughts {

constexpr int kBoardSize = 10;
constexpr int kGridCells = kBoardSize * kBoardSize;  // 100
constexpr int kSquares = 50;                         // 50 playable dark squares (0..49)
constexpr int kNumDirs = 4;                          // 4 diagonal directions
constexpr int kMaxDist = 9;                          // max diagonal slide distance on 10x10
constexpr int kActionsPerSq = kNumDirs * kMaxDist;   // 36
constexpr int kActionSpace = kSquares * kActionsPerSq;  // 1800
constexpr int kMaxPlies = 250;                       // ply cap for draw
constexpr int kNoProgressDrawPlies = 50;             // FMJD 25-move king-only draw rule

// Diagonal directions:
// 0: (-1, -1) up-left
// 1: (-1, +1) up-right
// 2: (+1, -1) down-left
// 3: (+1, +1) down-right
extern const int kDirs[kNumDirs][2];

enum class Side : int8_t {
    White = 0,  // moves first, starts on rows 6..9, moves up (dr = -1)
    Black = 1,  // starts on rows 0..3, moves down (dr = +1)
};

enum Piece : int8_t {
    kEmpty = 0,
    kWhiteMan = 1,
    kWhiteKing = 2,
    kBlackMan = 3,
    kBlackKing = 4,
};

enum class GameResult : int8_t {
    Ongoing = 0,
    WhiteWin = 1,
    BlackWin = 2,
    Draw = 3,
};

inline Side opponentSide(Side s) {
    return s == Side::White ? Side::Black : Side::White;
}

inline bool isWhitePiece(Piece p) {
    return p == kWhiteMan || p == kWhiteKing;
}

inline bool isBlackPiece(Piece p) {
    return p == kBlackMan || p == kBlackKing;
}

inline bool isKing(Piece p) {
    return p == kWhiteKing || p == kBlackKing;
}

inline bool isMan(Piece p) {
    return p == kWhiteMan || p == kBlackMan;
}

inline bool isOwnPiece(Piece p, Side s) {
    return s == Side::White ? isWhitePiece(p) : isBlackPiece(p);
}

inline bool isOppPiece(Piece p, Side s) {
    return s == Side::White ? isBlackPiece(p) : isWhitePiece(p);
}

inline Piece makeMan(Side s) {
    return s == Side::White ? kWhiteMan : kBlackMan;
}

inline Piece makeKing(Side s) {
    return s == Side::White ? kWhiteKing : kBlackKing;
}

inline Side winnerSide(GameResult r, bool& hasWinner) {
    if (r == GameResult::WhiteWin) {
        hasWinner = true;
        return Side::White;
    }
    if (r == GameResult::BlackWin) {
        hasWinner = true;
        return Side::Black;
    }
    hasWinner = false;
    return Side::White;
}

inline bool inBounds(int r, int c) {
    return r >= 0 && r < kBoardSize && c >= 0 && c < kBoardSize;
}

inline int sqRow(int sq) { return sq / 5; }
inline int sqCol(int sq) { return (sq % 5) * 2 + ((sq / 5) % 2 == 0 ? 1 : 0); }

inline int rcToSq(int r, int c) {
    if (!inBounds(r, c) || ((r + c) & 1) == 0) return -1;
    return r * 5 + (c >> 1);
}

inline int flipSq(int sq) { return (kSquares - 1) - sq; }
inline int flipDir(int dir) { return (kNumDirs - 1) - dir; }

inline int encodeAction(int fromSq, int dir, int dist) {
    return fromSq * kActionsPerSq + dir * kMaxDist + (dist - 1);
}

inline void decodeAction(int action, int& fromSq, int& dir, int& dist) {
    fromSq = action / kActionsPerSq;
    int rem = action % kActionsPerSq;
    dir = rem / kMaxDist;
    dist = (rem % kMaxDist) + 1;
}

inline int actionDestSq(int fromSq, int dir, int dist) {
    int r = sqRow(fromSq) + kDirs[dir][0] * dist;
    int c = sqCol(fromSq) + kDirs[dir][1] * dist;
    return rcToSq(r, c);
}

// Convert between board-space action and canonical (side-to-move moves UP)
// action. Self-inverse for a fixed side.
inline int canonicalAction(int action, Side toMove) {
    if (toMove == Side::White) return action;
    int fromSq = 0, dir = 0, dist = 0;
    decodeAction(action, fromSq, dir, dist);
    return encodeAction(flipSq(fromSq), flipDir(dir), dist);
}

const char* pieceChar(Piece p);

// Standard 10x10 International Draughts (FMJD rules):
// - 50 dark squares (0..49, FMJD 1..50), White moves first.
// - Men move 1 diagonal forward; capture forward or backward.
// - Flying kings slide any distance diagonally for quiet moves and captures.
// - Mandatory capture with maximum-capture priority (most pieces captured).
// - Multi-captures are executed as atomic steps; captured pieces remain on the
//   board as obstacles until the multi-capture ends, and crowning only occurs
//   if a man finishes its turn on the opponent's back rank.
// - 25-move king-only draw rule (50 plies), threefold repetition, and max-ply
//   draw cap.
class Board {
public:
    Board() { reset(); }

    void reset();
    void clear();
    void setPiece(int sq, Piece p);
    void setToMove(Side s);
    // Finalize custom position (recomputes hash, legal moves, terminal status).
    void finalizeSetup();

    Piece at(int sq) const { return squares_[sq]; }
    Piece atRC(int r, int c) const {
        int sq = rcToSq(r, c);
        return sq >= 0 ? squares_[sq] : kEmpty;
    }
    const std::array<Piece, kSquares>& squares() const { return squares_; }

    Side toMove() const { return toMove_; }
    int midCaptureSq() const { return midCaptureSq_; }
    uint64_t capturedMask() const { return capturedMask_; }
    int lastAction() const { return lastAction_; }
    int moveCount() const { return moveCount_; }
    int noProgressPlies() const { return noProgressPlies_; }
    GameResult result() const { return result_; }
    bool isTerminal() const { return result_ != GameResult::Ongoing; }
    uint64_t hash() const { return hash_; }

    bool isLegal(int action) const;
    bool play(int action);
    bool undo();

    // Returns all legal actions in board coordinates (0..kActionSpace-1).
    void legalMoves(std::vector<int>& out) const;
    const std::vector<int>& legalMovesRef() const { return legalMoves_; }

    // Material counts.
    int countPieces(Side s) const;
    int countMen(Side s) const;
    int countKings(Side s) const;

    std::string toString() const;

private:
    struct UndoState {
        std::array<Piece, kSquares> squares{};
        Side toMove = Side::White;
        int midCaptureSq = -1;
        uint64_t capturedMask = 0;
        int lastAction = -1;
        int moveCount = 0;
        int noProgressPlies = 0;
        GameResult result = GameResult::Ongoing;
        uint64_t hash = 0;
    };

    uint64_t computeHash() const;
    int maxCaptureFrom(int sq, Piece piece, uint64_t capMask,
                       std::vector<int>* firstSteps) const;
    void recomputeLegalMoves();
    void updateTerminal();

    std::array<Piece, kSquares> squares_{};
    Side toMove_ = Side::White;
    int midCaptureSq_ = -1;
    uint64_t capturedMask_ = 0;
    int lastAction_ = -1;
    int moveCount_ = 0;
    int noProgressPlies_ = 0;
    GameResult result_ = GameResult::Ongoing;
    uint64_t hash_ = 0;

    std::vector<int> legalMoves_;
    std::vector<uint64_t> hashHistory_;
    std::vector<UndoState> undoStack_;
};

}  // namespace draughts
