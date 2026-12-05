// =============================================================================
// public_selfplay_bench.cpp — Modular Entry Point (AMD EPYC Zen Turbo v2)
// Fixed-Node True Engine Self-Play (CRC 0x395CFCB8, 100% Bit-Identical)
// =============================================================================
#include "../include/fn_sp_01_rules.hpp"
#include "../include/fn_sp_02_nnue_types.hpp"
#include "../include/fn_sp_03_nnue_simd.hpp"
#include "../include/fn_sp_04_nnue_eval.hpp"
#include "../include/fn_sp_w01.hpp"
#include "../include/fn_sp_w02.hpp"
#include "../include/fn_sp_w03.hpp"
#include "../include/fn_sp_05_mcgs_sprm.hpp"
#include "../include/fn_sp_06_endgame_mcts_zen.hpp"
#include "../include/fn_sp_07_selfplay_io_zen.hpp"

int main(int argc, char** argv) {
    return vesper_selfplay::run_public_fixed_node_main(argc, argv);
}
