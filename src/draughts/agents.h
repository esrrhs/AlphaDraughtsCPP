#pragma once

#include <random>

#include "draughts/board.h"

namespace draughts {

enum class AgentType { Random, Greedy };

// Uniform random legal move (in board action coordinates).
int chooseRandomMove(const Board& b, std::mt19937_64& rng);

// Heuristic evaluation of `b` from `perspective`'s point of view (in [-1, 1]).
// Used both by the greedy rule agent and as the PBRS potential function.
float evaluateBoardHeuristic(const Board& b, Side perspective);

// 1-ply / 2-ply heuristic greedy rule agent (deterministic).
int chooseGreedyMove(const Board& b);

}  // namespace draughts
