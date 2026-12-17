#pragma once

#include "board.hpp"
#include "types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace immortalite {

struct MctsConfig {
  int simulations = 100;
  float c_puct = 1.5f;
  float dirichlet_alpha = 0.3f;
  float dirichlet_epsilon = 0.25f;
  float gumbel_c_visit = 50.0f;
  float gumbel_c_scale = 0.1f;
  float draw_contempt = 1.0f / 3.0f;
  // false = root-relative contempt (root hates draws -c*D, opponent seeks +c*D).
  // true  = exact Football 3-1-0 MaxN (both sides score W - L - c*D).
  bool football_contempt = false;
  // Root prior softmax temperature for self-play exploration (>1 softens PUCT priors;
  // clean_priors stay untempered; ignored when add_noise == false).
  float root_policy_temp = 1.0f;
  bool claim_draw = true;
  // First-Play Urgency (FPU) reduction for unvisited children.
  // <0 = legacy FPU (0.0); >=0 = clamp(parent_eval - fpu_reduction, -1, 1).
  float fpu_reduction = -1.0f;
  // Lc0 StickyEndgames (visited-only): once PUCT visits a proven checkmate-winning
  // child, later selection at that node is restricted to visited proven mates.
  // No unvisited depth-1 lookahead. Default false keeps oracle parity bit-exact.
  bool sticky_checkmates = false;
};

struct MctsResult {
  std::vector<std::string> moves_uci;
  // Native callers can apply the selected root move without reparsing UCI and
  // rescanning the same legal move list. Python-facing result shape is unchanged.
  std::vector<Move> native_moves;
  std::vector<int> indices;
  std::vector<double> visits;
  std::vector<double> q_values;
  std::vector<double> priors;
  std::vector<double> clean_priors;
  float root_value = 0.0f;
  // True zero-sum WDL probabilities [W, D, L] in root STM perspective.
  std::array<float, 3> root_wdl = {0.5f, 0.0f, 0.5f};
  std::array<float, 3> searched_root_wdl = {0.5f, 0.0f, 0.5f};
  // Flat (num_moves * 3) [W, D, L] for each root child in root STM perspective.
  std::vector<double> child_wdl;

  // Gumbel completed-Q improved policy over considered moves.
  std::vector<double> improved_policy(const MctsConfig& cfg) const;
};

// Serializable MCTS node for Python PV reconstruction (policy index keyed).
struct ExportedNode {
  int index = -1;
  std::string move_uci;
  int N = 0;
  double W = 0.0;
  float prior = 0.0f;
  std::vector<ExportedNode> children;
};

struct MctsSessionStats {
  std::uint64_t steps = 0;
  std::uint64_t simulations_completed = 0;
  std::uint64_t nodes_expanded = 0;
  std::uint64_t reused_visits = 0;
};

class MctsSession {
 public:
  struct Node {
    float prior = 0.0f;
    Move move = NULL_MOVE;
    int N = 0;
    double W = 0.0;
    // True probability sums [W, D, L] in this node's side-to-move perspective.
    double W_w = 0.0;
    double W_d = 0.0;
    double W_l = 0.0;
    float eval_value = 0.0f;
    double eval_w = 0.5;
    double eval_d = 0.0;
    double eval_l = 0.5;
    bool terminal_checked = false;
    bool is_terminal = false;
    bool is_draw_terminal = false;
    bool has_draw_terminal = false;
    bool has_mate_child = false;
    double terminal_w = 0.0;
    double terminal_d = 0.0;
    double terminal_l = 0.0;
    // Insertion order = legal-move order (matches python-chess / Zero expand).
    std::vector<std::pair<int, std::unique_ptr<Node>>> children;

    double Q() const { return N > 0 ? W / N : 0.0; }
    bool expanded() const { return !children.empty(); }
  };

  // `fen` is the position to search. Optional `moves_from_fen` is applied first
  // (building repetition / 50-move history) when the true root is fen+moves.
  // For self-play with prior game history, pass the game's start FEN and the
  // UCI move list so claim_draw / repetition planes match python-chess.
  MctsSession(std::string_view fen, int simulations, const MctsConfig& cfg, bool add_noise,
              const std::vector<std::string>& moves_from_fen = {},
              std::uint64_t rng_seed = 0, bool use_rng_seed = false);

  // Prefer this for self-play: copies an already-advanced Position (including
  // undo/repetition history) so each ply does not replay start-FEN + UCI.
  MctsSession(const Position& root, int simulations, const MctsConfig& cfg, bool add_noise,
              std::uint64_t rng_seed = 0, bool use_rng_seed = false);

  // Reuse an expanded child subtree from the previous ply's search.
  // Falls back to a fresh search if reused_root is null or unexpanded.
  MctsSession(const Position& root, std::unique_ptr<Node> reused_root, int simulations,
              const MctsConfig& cfg, bool add_noise, std::uint64_t rng_seed = 0,
              bool use_rng_seed = false);

  bool done() const { return done_; }

  // Detach the expanded subtree for `move` from the current root for next-ply
  // reuse. Returns nullptr when unavailable or unsafe under non-zero draw_contempt.
  std::unique_ptr<Node> take_child_subtree(Move move);

  // Returns number of positions needing eval (0 if done or waiting).
  // Writes planes into out_planes as (N, 20, 8, 8) row-major float32.
  // Caller provides buffer with capacity >= N * 20 * 64; N is usually 1.
  int positions_needing_eval(float* out_planes, int max_n);

  // Apply NN outputs. logits: (N, 4672), values: (N,).
  void apply_eval(const float* logits, const float* values, int n);

  // Apply NN outputs with WDL probabilities. logits: (N, 4672), wdl: (N, 3) [W, D, L].
  void apply_eval_wdl(const float* logits, const float* wdl, int n);

  // Legal policy indices for the single position currently awaiting evaluation.
  const std::vector<int>& pending_legal_indices() const { return pending_legal_indices_; }

  // Apply logits ordered as pending_legal_indices(), avoiding a full policy transfer.
  void apply_eval_legal(const float* legal_logits, int legal_count, float value);
  void apply_eval_legal_wdl(const float* legal_logits, int legal_count,
                            float w, float d, float l);

  const MctsResult& result() const { return result_; }
  MctsSessionStats stats() const {
    return {
        steps_,
        static_cast<std::uint64_t>(sims_done_),
        nodes_expanded_,
        reused_visits_,
    };
  }
  MctsConfig& config() { return cfg_; }
  const MctsConfig& config() const { return cfg_; }

  // Export root children (and expanded subtrees) for Python PV walking.
  // max_depth = max plies below the root (default covers GUI pv_len=8).
  std::vector<ExportedNode> export_tree(int max_depth = 32) const;

 private:
  void select_to_leaf();
  void backup(double w, double d, double l, bool is_draw_terminal = false);
  void expand_from_eval(Node& node, const Position& board, const float* logits,
                        double w, double d, double l, bool is_root);
  void expand_from_legal_eval(Node& node, const Position& board, const float* legal_logits,
                              double w, double d, double l, bool is_root);
  void expand_with_priors(Node& node, const std::vector<std::pair<int, Move>>& mapping,
                          const std::vector<float>& priors);
  void cache_pending_legal_indices(const Position& board);
  void clear_pending_legal();
  void begin_search_from_root();
  void begin_search_from_reused_root(std::unique_ptr<Node> reused_root);
  void add_dirichlet_noise(Node& root);
  std::pair<bool, std::array<double, 3>> terminal_eval(Node& node, const Position& board,
                                                       bool in_search_tree);
  double wdl_utility(double w, double d, double l, Color side) const;
  std::pair<int, Node*> select_child(Node& node, Color node_turn) const;
  void collect_result();
  void advance_after_expand();
  static ExportedNode export_node(int idx, const Node& node, int depth_left);

  MctsConfig cfg_;
  int sims_target_ = 0;
  int sims_done_ = 0;
  bool add_noise_ = false;
  std::uint64_t rng_seed_ = 0;
  bool use_rng_seed_ = false;
  bool done_ = false;
  bool need_root_eval_ = true;
  bool waiting_for_eval_ = false;
  float root_value_ = 0.0f;
  std::array<double, 3> root_wdl_ = {0.5, 0.0, 0.5};
  Color root_turn_ = WHITE;

  Position root_board_;
  Position path_board_;
  std::unique_ptr<Node> root_;
  std::vector<Node*> path_;
  int path_depth_ = 0;
  std::vector<int> pending_legal_indices_;
  // Full (policy_index, Move) mapping cached with pending_legal_indices_ so
  // expand does not regenerate legal moves a second time.
  std::vector<std::pair<int, Move>> pending_legal_mapping_;
  std::unordered_map<int, float> root_clean_priors_;
  MctsResult result_;
  std::uint64_t steps_ = 0;
  std::uint64_t nodes_expanded_ = 0;
  std::uint64_t reused_visits_ = 0;
};

}  // namespace immortalite
