#pragma once

#include "mcts.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace immortalite {

enum class GameActorState { Playing, NeedTablebase, NeedEval, Completed };
enum class TablebaseOutcome { Unavailable, WinSTM, WinOpp, Draw };

struct GameActorConfig {
  int simulations = 100;
  int max_game_moves = 10000;
  bool claim_draw = true;
  float draw_contempt = 1.0f / 3.0f;
  float draw_penalty = 1.0f / 3.0f;
  std::string value_target = "outcome";
  std::string policy_target = "gumbel";  // "gumbel" (improved_policy) or "visits" (N / sum N)
  float value_q_ratio = 0.5f;  // weight on root_q when value_target == "q_z"
  float resign_threshold = -1.1f;
  int resign_plies = 0;
  int resign_min_moves = 0;
  float move_temperature = 1.0f;
  int move_temperature_plies = 0;
  int exploration_moves = 20;
  int tb_max_pieces = 5;
  float fast_mate_bonus = 0.0f;
  bool add_noise = true;
  // KataGo Playout Cap Randomization (0 = disabled, all plies run simulations).
  int fast_sims = 0;
  float full_search_prob = 1.0f;
  // Reuse the chosen child's MCTS subtree across plies (self-play only).
  bool reuse_tree = false;
  // Blunder-free opening exploration: sample moves strictly from visit counts
  // (0-visit moves get exact 0.0 probability) instead of improved_policy.
  bool sample_from_visits = false;
  // Optional early-ply root prior softmax temperature override during noisy
  // self-play (e.g. T=2.5 on ply 0 only to prevent White move-1 crowding while
  // keeping clean_priors and plies >= opening_root_policy_plies unchanged).
  float opening_root_policy_temp = 1.0f;
  int opening_root_policy_plies = 0;
};

struct TablebaseRequest {
  int actor_id;
  std::string fen;
  int piece_count;
};

struct LegalCsr {
  std::vector<int> indices;
  std::vector<int> offsets;
};

struct LegalLinearCsr {
  std::vector<std::int64_t> linear_indices;
  std::vector<int> offsets;
};

struct GameActorSample {
  std::vector<float> planes;
  std::vector<float> policy;
  Color player = WHITE;
  float root_q = 0.0f;
  float value = 0.0f;
  // True zero-sum WDL probabilities [W, D, L] in sample.player POV.
  std::array<float, 3> root_wdl = {0.5f, 0.0f, 0.5f};
  std::array<float, 3> wdl = {0.5f, 0.0f, 0.5f};
  // KL(π_target ‖ π_prior) over legal moves at write time (0 if unavailable).
  float policy_surprise = 0.0f;
};

struct CompletedGame {
  int actor_id = -1;
  std::vector<GameActorSample> samples;
  std::string termination;
  int winner = -1;
  std::vector<std::string> moves;
};

class GameActorBatch {
 public:
  GameActorBatch(int game_count, const GameActorConfig& actor_cfg, const MctsConfig& mcts_cfg,
                 std::uint64_t base_seed,
                 const std::vector<std::vector<std::string>>& start_moves = {},
                 const std::vector<std::uint8_t>& a_is_white = {});
  ~GameActorBatch();

  int actor_count() const { return static_cast<int>(actors_.size()); }
  std::vector<TablebaseRequest> tablebase_requests() const;
  void apply_tablebase(const std::vector<int>& actor_ids,
                       const std::vector<TablebaseOutcome>& outcomes);
  int positions_needing_eval(float* out_planes, int capacity, std::vector<int>& actor_ids);
  std::vector<int> pending_net_ids() const;
  LegalCsr pending_legal_csr() const;
  LegalLinearCsr pending_legal_linear_csr() const;
  void apply_eval(const std::vector<int>& actor_ids, const float* logits, const float* values,
                  int n);
  void apply_eval_wdl(const std::vector<int>& actor_ids, const float* logits, const float* wdl,
                      int n);
  void apply_eval_legal(const std::vector<int>& actor_ids, const float* legal_logits,
                        const int* offsets, const float* values, int n);
  void apply_eval_legal_wdl(const std::vector<int>& actor_ids, const float* legal_logits,
                            const int* offsets, const float* wdl, int n);
  std::vector<CompletedGame> take_completed();

 private:
  struct Actor;
  void advance(Actor& actor);
  void start_ply_search(Actor& actor);
  void complete(Actor& actor);
  void finish_search(Actor& actor);
  bool finish_search_step(Actor& actor);
  void begin_eval_validation();
  Actor& validate_pending_actor(int actor_id);
  void consume_pending_evals(const std::vector<int>& actor_ids);

  GameActorConfig actor_cfg_;
  MctsConfig mcts_cfg_;
  std::vector<std::unique_ptr<Actor>> actors_;
  std::vector<int> last_eval_actor_ids_;
  std::vector<std::uint8_t> pending_eval_actor_;
  std::vector<std::uint32_t> seen_eval_generation_;
  std::uint32_t eval_validation_generation_ = 0;
};

}  // namespace immortalite
