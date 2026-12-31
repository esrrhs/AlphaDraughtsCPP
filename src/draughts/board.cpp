#include "draughts/board.h"

#include <algorithm>
#include <sstream>

namespace draughts {

const int kDirs[kNumDirs][2] = {
    {-1, -1},  // 0: up-left
    {-1, +1},  // 1: up-right
    {+1, -1},  // 2: down-left
    {+1, +1},  // 3: down-right
};

const char* pieceChar(Piece p) {
    switch (p) {
        case kWhiteMan: return "w";
        case kWhiteKing: return "W";
        case kBlackMan: return "b";
        case kBlackKing: return "B";
        default: return ".";
    }
}

namespace {

struct ZobristTable {
    uint64_t piece[kSquares][5]{};
    uint64_t sideToMove = 0;

    ZobristTable() {
        uint64_t s = 0x9e3779b97f4a7c15ULL;
        auto next = [&]() {
            s += 0x9e3779b97f4a7c15ULL;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int sq = 0; sq < kSquares; ++sq) {
            for (int p = 0; p < 5; ++p) {
                piece[sq][p] = next();
            }
        }
        sideToMove = next();
    }
};

const ZobristTable& zobrist() {
    static const ZobristTable tbl;
    return tbl;
}

}  // namespace

void Board::reset() {
    squares_.fill(kEmpty);
    // Black men on squares 0..19 (rows 0..3)
    for (int sq = 0; sq < 20; ++sq) squares_[sq] = kBlackMan;
    // White men on squares 30..49 (rows 6..9)
    for (int sq = 30; sq < 50; ++sq) squares_[sq] = kWhiteMan;
    toMove_ = Side::White;
    midCaptureSq_ = -1;
    capturedMask_ = 0;
    lastAction_ = -1;
    moveCount_ = 0;
    noProgressPlies_ = 0;
    result_ = GameResult::Ongoing;
    undoStack_.clear();
    hashHistory_.clear();
    hash_ = computeHash();
    hashHistory_.push_back(hash_);
    recomputeLegalMoves();
    updateTerminal();
}

void Board::clear() {
    squares_.fill(kEmpty);
    toMove_ = Side::White;
    midCaptureSq_ = -1;
    capturedMask_ = 0;
    lastAction_ = -1;
    moveCount_ = 0;
    noProgressPlies_ = 0;
    result_ = GameResult::Ongoing;
    undoStack_.clear();
    hashHistory_.clear();
    legalMoves_.clear();
    hash_ = computeHash();
}

void Board::setPiece(int sq, Piece p) {
    if (sq >= 0 && sq < kSquares) squares_[sq] = p;
}

void Board::setToMove(Side s) {
    toMove_ = s;
}

void Board::finalizeSetup() {
    midCaptureSq_ = -1;
    capturedMask_ = 0;
    lastAction_ = -1;
    moveCount_ = 0;
    noProgressPlies_ = 0;
    result_ = GameResult::Ongoing;
    undoStack_.clear();
    hashHistory_.clear();
    hash_ = computeHash();
    hashHistory_.push_back(hash_);
    recomputeLegalMoves();
    updateTerminal();
}

uint64_t Board::computeHash() const {
    const auto& z = zobrist();
    uint64_t h = 0;
    for (int sq = 0; sq < kSquares; ++sq) {
        if (squares_[sq] != kEmpty) {
            h ^= z.piece[sq][static_cast<int>(squares_[sq])];
        }
    }
    if (toMove_ == Side::Black) h ^= z.sideToMove;
    return h;
}

int Board::maxCaptureFrom(int sq, Piece piece, uint64_t capMask,
                          std::vector<int>* firstSteps) const {
    const Side side = isWhitePiece(piece) ? Side::White : Side::Black;
    const int r0 = sqRow(sq);
    const int c0 = sqCol(sq);
    int best = 0;

    auto record = [&](int action, int total) {
        if (total > best) {
            best = total;
            if (firstSteps) {
                firstSteps->clear();
                firstSteps->push_back(action);
            }
        } else if (total == best && total > 0 && firstSteps) {
            firstSteps->push_back(action);
        }
    };

    if (isMan(piece)) {
        for (int dir = 0; dir < kNumDirs; ++dir) {
            const int dr = kDirs[dir][0];
            const int dc = kDirs[dir][1];
            const int midSq = rcToSq(r0 + dr, c0 + dc);
            const int dstSq = rcToSq(r0 + 2 * dr, c0 + 2 * dc);
            if (midSq < 0 || dstSq < 0) continue;
            const Piece midP = squares_[midSq];
            if (!isOppPiece(midP, side)) continue;
            if ((capMask & (1ULL << midSq)) != 0) continue;
            // Destination must be empty (note: starting square of a multi-jump
            // is already empty because we temporarily moved the piece when
            // recursing).
            if (squares_[dstSq] != kEmpty) continue;

            // Temporarily move piece to dstSq for recursion (FMJD: captured
            // pieces remain on board as obstacles until end of turn, and man
            // does not promote mid-capture).
            Board* self = const_cast<Board*>(this);
            self->squares_[sq] = kEmpty;
            self->squares_[dstSq] = piece;
            const int sub = maxCaptureFrom(dstSq, piece, capMask | (1ULL << midSq), nullptr);
            self->squares_[dstSq] = kEmpty;
            self->squares_[sq] = piece;

            record(encodeAction(sq, dir, 2), 1 + sub);
        }
    } else {
        // Flying king capture
        for (int dir = 0; dir < kNumDirs; ++dir) {
            const int dr = kDirs[dir][0];
            const int dc = kDirs[dir][1];
            int step = 1;
            int enemySq = -1;
            while (true) {
                const int curSq = rcToSq(r0 + dr * step, c0 + dc * step);
                if (curSq < 0) break;
                const Piece p = squares_[curSq];
                if (p == kEmpty) {
                    ++step;
                    continue;
                }
                if (isOppPiece(p, side) && (capMask & (1ULL << curSq)) == 0) {
                    enemySq = curSq;
                    ++step;
                }
                break;
            }
            if (enemySq < 0) continue;

            // Any empty square beyond enemySq along this diagonal is a valid landing.
            while (true) {
                const int dstSq = rcToSq(r0 + dr * step, c0 + dc * step);
                if (dstSq < 0 || squares_[dstSq] != kEmpty) break;

                Board* self = const_cast<Board*>(this);
                self->squares_[sq] = kEmpty;
                self->squares_[dstSq] = piece;
                const int sub = maxCaptureFrom(dstSq, piece, capMask | (1ULL << enemySq), nullptr);
                self->squares_[dstSq] = kEmpty;
                self->squares_[sq] = piece;

                record(encodeAction(sq, dir, step), 1 + sub);
                ++step;
            }
        }
    }

    return best;
}

void Board::recomputeLegalMoves() {
    legalMoves_.clear();

    if (midCaptureSq_ >= 0) {
        std::vector<int> steps;
        maxCaptureFrom(midCaptureSq_, squares_[midCaptureSq_], capturedMask_, &steps);
        legalMoves_ = std::move(steps);
        std::sort(legalMoves_.begin(), legalMoves_.end());
        legalMoves_.erase(std::unique(legalMoves_.begin(), legalMoves_.end()), legalMoves_.end());
        return;
    }

    // 1. Check captures across all own pieces (mandatory max-capture rule).
    int globalMaxCap = 0;
    std::vector<int> bestCaptures;
    std::vector<int> pieceSteps;
    for (int sq = 0; sq < kSquares; ++sq) {
        const Piece p = squares_[sq];
        if (!isOwnPiece(p, toMove_)) continue;
        pieceSteps.clear();
        const int cap = maxCaptureFrom(sq, p, 0ULL, &pieceSteps);
        if (cap > globalMaxCap) {
            globalMaxCap = cap;
            bestCaptures = pieceSteps;
        } else if (cap == globalMaxCap && cap > 0) {
            bestCaptures.insert(bestCaptures.end(), pieceSteps.begin(), pieceSteps.end());
        }
    }

    if (globalMaxCap > 0) {
        legalMoves_ = std::move(bestCaptures);
        std::sort(legalMoves_.begin(), legalMoves_.end());
        legalMoves_.erase(std::unique(legalMoves_.begin(), legalMoves_.end()), legalMoves_.end());
        return;
    }

    // 2. No captures: generate quiet moves.
    const int forwardDirStart = (toMove_ == Side::White) ? 0 : 2;
    for (int sq = 0; sq < kSquares; ++sq) {
        const Piece p = squares_[sq];
        if (!isOwnPiece(p, toMove_)) continue;
        const int r0 = sqRow(sq);
        const int c0 = sqCol(sq);
        if (isMan(p)) {
            for (int d = forwardDirStart; d < forwardDirStart + 2; ++d) {
                const int dstSq = rcToSq(r0 + kDirs[d][0], c0 + kDirs[d][1]);
                if (dstSq >= 0 && squares_[dstSq] == kEmpty) {
                    legalMoves_.push_back(encodeAction(sq, d, 1));
                }
            }
        } else {
            // Flying king quiet slides
            for (int d = 0; d < kNumDirs; ++d) {
                for (int dist = 1; dist <= kMaxDist; ++dist) {
                    const int dstSq = rcToSq(r0 + kDirs[d][0] * dist, c0 + kDirs[d][1] * dist);
                    if (dstSq < 0 || squares_[dstSq] != kEmpty) break;
                    legalMoves_.push_back(encodeAction(sq, d, dist));
                }
            }
        }
    }
    std::sort(legalMoves_.begin(), legalMoves_.end());
}

void Board::updateTerminal() {
    if (midCaptureSq_ >= 0) {
        result_ = GameResult::Ongoing;
        return;
    }
    if (legalMoves_.empty()) {
        result_ = (toMove_ == Side::White) ? GameResult::BlackWin : GameResult::WhiteWin;
        return;
    }
    if (noProgressPlies_ >= kNoProgressDrawPlies || moveCount_ >= kMaxPlies) {
        result_ = GameResult::Draw;
        return;
    }
    // Threefold repetition check
    int reps = 0;
    for (uint64_t h : hashHistory_) {
        if (h == hash_) ++reps;
    }
    if (reps >= 3) {
        result_ = GameResult::Draw;
        return;
    }
    result_ = GameResult::Ongoing;
}

bool Board::isLegal(int action) const {
    if (isTerminal()) return false;
    return std::binary_search(legalMoves_.begin(), legalMoves_.end(), action);
}

bool Board::play(int action) {
    if (!isLegal(action)) return false;

    UndoState st;
    st.squares = squares_;
    st.toMove = toMove_;
    st.midCaptureSq = midCaptureSq_;
    st.capturedMask = capturedMask_;
    st.lastAction = lastAction_;
    st.moveCount = moveCount_;
    st.noProgressPlies = noProgressPlies_;
    st.result = result_;
    st.hash = hash_;
    undoStack_.push_back(st);

    int fromSq = 0, dir = 0, dist = 0;
    decodeAction(action, fromSq, dir, dist);
    const int dstSq = actionDestSq(fromSq, dir, dist);
    const Piece piece = squares_[fromSq];

    // Check whether this step jumps over an opponent piece.
    int jumpedSq = -1;
    const int r0 = sqRow(fromSq);
    const int c0 = sqCol(fromSq);
    for (int step = 1; step < dist; ++step) {
        const int curSq = rcToSq(r0 + kDirs[dir][0] * step, c0 + kDirs[dir][1] * step);
        if (curSq >= 0 && squares_[curSq] != kEmpty) {
            jumpedSq = curSq;
            break;
        }
    }

    squares_[fromSq] = kEmpty;
    squares_[dstSq] = piece;
    lastAction_ = action;

    if (jumpedSq >= 0) {
        capturedMask_ |= (1ULL << jumpedSq);
        // Check if further captures exist from dstSq
        std::vector<int> nextCaps;
        const int rem = maxCaptureFrom(dstSq, piece, capturedMask_, &nextCaps);
        if (rem > 0) {
            midCaptureSq_ = dstSq;
            legalMoves_ = std::move(nextCaps);
            std::sort(legalMoves_.begin(), legalMoves_.end());
            legalMoves_.erase(std::unique(legalMoves_.begin(), legalMoves_.end()), legalMoves_.end());
            return true;
        }
        // Multi-capture (or single capture) finished: remove all captured pieces
        for (int sq = 0; sq < kSquares; ++sq) {
            if ((capturedMask_ & (1ULL << sq)) != 0) {
                squares_[sq] = kEmpty;
            }
        }
        capturedMask_ = 0;
        midCaptureSq_ = -1;
        noProgressPlies_ = 0;
    } else {
        if (isMan(piece)) {
            noProgressPlies_ = 0;
        } else {
            ++noProgressPlies_;
        }
    }

    // Crowning at the end of the turn
    if (isMan(squares_[dstSq])) {
        const int dstRow = sqRow(dstSq);
        if ((toMove_ == Side::White && dstRow == 0) ||
            (toMove_ == Side::Black && dstRow == kBoardSize - 1)) {
            squares_[dstSq] = makeKing(toMove_);
        }
    }

    ++moveCount_;
    toMove_ = opponentSide(toMove_);
    hash_ = computeHash();
    hashHistory_.push_back(hash_);
    recomputeLegalMoves();
    updateTerminal();
    return true;
}

bool Board::undo() {
    if (undoStack_.empty()) return false;
    const UndoState st = undoStack_.back();
    undoStack_.pop_back();
    const bool turnEnded = (moveCount_ != st.moveCount);
    squares_ = st.squares;
    toMove_ = st.toMove;
    midCaptureSq_ = st.midCaptureSq;
    capturedMask_ = st.capturedMask;
    lastAction_ = st.lastAction;
    moveCount_ = st.moveCount;
    noProgressPlies_ = st.noProgressPlies;
    result_ = st.result;
    hash_ = st.hash;
    if (turnEnded && !hashHistory_.empty()) {
        hashHistory_.pop_back();
    }
    recomputeLegalMoves();
    return true;
}

void Board::legalMoves(std::vector<int>& out) const {
    out = legalMoves_;
}

int Board::countPieces(Side s) const {
    int n = 0;
    for (Piece p : squares_) {
        if (isOwnPiece(p, s)) ++n;
    }
    return n;
}

int Board::countMen(Side s) const {
    const Piece target = makeMan(s);
    int n = 0;
    for (Piece p : squares_) {
        if (p == target) ++n;
    }
    return n;
}

int Board::countKings(Side s) const {
    const Piece target = makeKing(s);
    int n = 0;
    for (Piece p : squares_) {
        if (p == target) ++n;
    }
    return n;
}

std::string Board::toString() const {
    std::ostringstream oss;
    oss << "   0 1 2 3 4 5 6 7 8 9\n";
    for (int r = 0; r < kBoardSize; ++r) {
        oss << r << "  ";
        for (int c = 0; c < kBoardSize; ++c) {
            if (((r + c) & 1) == 0) {
                oss << "  ";
            } else {
                oss << pieceChar(atRC(r, c)) << ' ';
            }
        }
        oss << '\n';
    }
    oss << "toMove=" << (toMove_ == Side::White ? "W" : "B")
        << " plies=" << moveCount_
        << " noProg=" << noProgressPlies_;
    if (midCaptureSq_ >= 0) oss << " midCap=" << midCaptureSq_;
    return oss.str();
}

}  // namespace draughts
