#include "mcts.hpp"

#include "encoding.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>

namespace immortalite {
namespace {

std::array<double, 3> scalar_to_wdl(double value) {
  const double v = std::clamp(value, -1.0, 1.0);
  const double w = 0.5 * (1.0 + v);
  const double l = 1.0 - w;
  return {w, 0.0, l};
}

std::array<double, 3> normalize_wdl(double w, double d, double l) {
  w = std::max(0.0, w);
  d = std::max(0.0, d);
  l = std::max(0.0, l);
  const double s = w + d + l;
  if (s > 0.0) {
    return {w / s, d / s, l / s};
  }
  return {0.5, 0.0, 0.5};
}

std::vector<float> softmax_raw(const std::vector<float>& vals, float temp = 1.0f) {
  std::vector<float> x(vals.size());
  const float inv_t = (temp > 0.0f) ? (1.0f / temp) : 1.0f;
  float maxv = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < vals.size(); ++i) {
    const float v = vals[i] * inv_t;
    x[i] = v;
    if (v > maxv) maxv = v;
  }
  float sum = 0.0f;
  for (float& v : x) {
    v = std::exp(v - maxv);
    sum += v;
  }
  if (sum > 0.0f) {
    for (float& v : x) v /= sum;
  }
  return x;
}

std::vector<double> softmax_d(const std::vector<double>& logits) {
  double maxv = *std::max_element(logits.begin(), logits.end());
  std::vector<double> e(logits.size());
  double sum = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    e[i] = std::exp(logits[i] - maxv);
    sum += e[i];
  }
  if (sum > 0) {
    for (double& v : e) v /= sum;
  }
  return e;
}

}  // namespace

std::vector<double> MctsResult::improved_policy(const MctsConfig& cfg) const {
  if (visits.empty()) return {};
  double max_n = *std::max_element(visits.begin(), visits.end());
  double sigma = (cfg.gumbel_c_visit + max_n) * cfg.gumbel_c_scale;
  double qmin = *std::min_element(q_values.begin(), q_values.end());
  double qmax = *std::max_element(q_values.begin(), q_values.end());
  double span = qmax - qmin;
  std::vector<double> logits(visits.size());
  for (size_t i = 0; i < visits.size(); ++i) {
    double qn = span > 0 ? (q_values[i] - qmin) / span : 0.0;
    double cp = std::max(clean_priors[i], 1e-9);
    logits[i] = std::log(cp) + sigma * qn;
  }
  return softmax_d(logits);
}

double MctsSession::wdl_utility(double w, double d, double l, Color side) const {
  const double base = w - l;
  const double c = static_cast<double>(cfg_.draw_contempt);
  if (c == 0.0) return base;
  if (cfg_.football_contempt || side == root_turn_) {
    return base - c * d;
  }
  return base + c * d;
}

void MctsSession::begin_search_from_root() {
  path_board_ = root_board_;
  root_turn_ = root_board_.side_to_move();
  root_ = std::make_unique<Node>();
  clear_pending_legal();

  auto [term, twdl] = terminal_eval(*root_, root_board_, false);
  if (term) {
    root_wdl_ = twdl;
    root_value_ = static_cast<float>(wdl_utility(twdl[0], twdl[1], twdl[2], root_turn_));
    collect_result();
    done_ = true;
    need_root_eval_ = false;
    waiting_for_eval_ = false;
    return;
  }
  need_root_eval_ = true;
  waiting_for_eval_ = true;
  cache_pending_legal_indices(root_board_);
}

MctsSession::MctsSession(std::string_view fen, int simulations, const MctsConfig& cfg,
                         bool add_noise, const std::vector<std::string>& moves_from_fen,
                         std::uint64_t rng_seed, bool use_rng_seed)
    : cfg_(cfg),
      sims_target_(simulations > 0 ? simulations : cfg.simulations),
      add_noise_(add_noise),
      rng_seed_(rng_seed),
      use_rng_seed_(use_rng_seed) {
  init_attack_tables();
  init_zobrist();
  if (!root_board_.set_fen(fen)) {
    throw std::invalid_argument("MctsSession: invalid FEN");
  }
  for (const auto& uci : moves_from_fen) {
    Move m = root_board_.parse_uci(uci);
    if (m.null()) {
      throw std::invalid_argument("MctsSession: illegal history move " + uci);
    }
    root_board_.make_move(m);
  }
  begin_search_from_root();
}

MctsSession::MctsSession(const Position& root, int simulations, const MctsConfig& cfg,
                         bool add_noise, std::uint64_t rng_seed, bool use_rng_seed)
    : cfg_(cfg),
      sims_target_(simulations > 0 ? simulations : cfg.simulations),
      add_noise_(add_noise),
      rng_seed_(rng_seed),
      use_rng_seed_(use_rng_seed),
      root_board_(root) {
  init_attack_tables();
  init_zobrist();
  begin_search_from_root();
}

void MctsSession::begin_search_from_reused_root(std::unique_ptr<Node> reused_root) {
  if (!reused_root || !reused_root->expanded()) {
    begin_search_from_root();
    return;
  }
  path_board_ = root_board_;
  root_turn_ = root_board_.side_to_move();
  root_ = std::move(reused_root);
  root_->move = NULL_MOVE;
  // Clear cached in-search terminal flag because root is now at ply_from_root == 0.
  root_->terminal_checked = false;
  clear_pending_legal();

  auto [term, twdl] = terminal_eval(*root_, root_board_, false);
  if (term) {
    root_wdl_ = twdl;
    root_value_ = static_cast<float>(wdl_utility(twdl[0], twdl[1], twdl[2], root_turn_));
    collect_result();
    done_ = true;
    need_root_eval_ = false;
    waiting_for_eval_ = false;
    return;
  }

  root_wdl_ = {root_->eval_w, root_->eval_d, root_->eval_l};
  root_value_ = static_cast<float>(wdl_utility(root_wdl_[0], root_wdl_[1], root_wdl_[2], root_turn_));
  root_->eval_value = root_value_;
  if (root_->N == 0) {
    root_->N = 1;
    root_->W_w = root_wdl_[0];
    root_->W_d = root_wdl_[1];
    root_->W_l = root_wdl_[2];
    root_->W = static_cast<double>(root_wdl_[0]) - static_cast<double>(root_wdl_[2]);
  }
  root_clean_priors_.clear();
  int child_visits = 0;
  for (auto& [idx, child] : root_->children) {
    root_clean_priors_[idx] = child->prior;
    child_visits += child->N;
  }
  if (add_noise_) {
    add_dirichlet_noise(*root_);
    sims_done_ = std::min(child_visits, sims_target_ / 2);
  } else {
    sims_done_ = std::min(child_visits, sims_target_);
  }
  reused_visits_ = static_cast<std::uint64_t>(sims_done_);
  need_root_eval_ = false;
  waiting_for_eval_ = false;
  advance_after_expand();
}

MctsSession::MctsSession(const Position& root, std::unique_ptr<Node> reused_root, int simulations,
                         const MctsConfig& cfg, bool add_noise, std::uint64_t rng_seed,
                         bool use_rng_seed)
    : cfg_(cfg),
      sims_target_(simulations > 0 ? simulations : cfg.simulations),
      add_noise_(add_noise),
      rng_seed_(rng_seed),
      use_rng_seed_(use_rng_seed),
      root_board_(root) {
  init_attack_tables();
  init_zobrist();
  begin_search_from_reused_root(std::move(reused_root));
}

std::unique_ptr<MctsSession::Node> MctsSession::take_child_subtree(Move move) {
  if (!root_ || move.null()) return nullptr;
  for (auto& [idx, child] : root_->children) {
    (void)idx;
    if (child && child->move == move) {
      if (!child->expanded()) return nullptr;
      return std::move(child);
    }
  }
  return nullptr;
}

std::pair<bool, std::array<double, 3>> MctsSession::terminal_eval(
    Node& node, const Position& board, bool in_search_tree) {
  if (node.terminal_checked) {
    return {node.is_terminal, {node.terminal_w, node.terminal_d, node.terminal_l}};
  }
  Outcome o = board.mcts_outcome(cfg_.claim_draw, in_search_tree);
  node.is_terminal = o.is_terminal();
  if (node.is_terminal) {
    if (o.termination == Termination::Checkmate) {
      node.is_draw_terminal = false;
      const bool stm_won = (o.winner == static_cast<int>(board.side_to_move()));
      node.terminal_w = stm_won ? 1.0 : 0.0;
      node.terminal_d = 0.0;
      node.terminal_l = stm_won ? 0.0 : 1.0;
    } else {
      node.is_draw_terminal = true;
      node.terminal_w = 0.0;
      node.terminal_d = 1.0;
      node.terminal_l = 0.0;
    }
  } else {
    node.is_draw_terminal = false;
    node.terminal_w = 0.0;
    node.terminal_d = 0.0;
    node.terminal_l = 0.0;
  }
  node.terminal_checked = true;
  return {node.is_terminal, {node.terminal_w, node.terminal_d, node.terminal_l}};
}

std::pair<int, MctsSession::Node*> MctsSession::select_child(Node& node, Color node_turn) const {
  const double c_puct = static_cast<double>(cfg_.c_puct);
  const double sqrt_n = std::sqrt(static_cast<double>(node.N));
  const bool use_fpu = cfg_.fpu_reduction >= 0.0f;
  const double parent_eval_u =
      wdl_utility(node.eval_w, node.eval_d, node.eval_l, node_turn);
  const double fpu_q =
      use_fpu ? std::clamp(parent_eval_u - static_cast<double>(cfg_.fpu_reduction), -1.0, 1.0)
              : 0.0;
  const bool restrict_mates = cfg_.sticky_checkmates && node.has_mate_child;
  auto score_child = [&](Node& child) {
    double q = fpu_q;
    if (child.N > 0) {
      const double inv_n = 1.0 / static_cast<double>(child.N);
      // Child stores WDL in child STM POV -> swap W and L for parent POV.
      const double p_w = child.W_l * inv_n;
      const double p_d = child.W_d * inv_n;
      const double p_l = child.W_w * inv_n;
      q = wdl_utility(p_w, p_d, p_l, node_turn);
    }
    const double u = c_puct * static_cast<double>(child.prior) * sqrt_n /
                     (1.0 + static_cast<double>(child.N));
    return q + u;
  };
  auto pick_best = [&](bool mates_only) {
    double best = -std::numeric_limits<double>::infinity();
    int best_idx = -1;
    Node* best_child = nullptr;
    bool found = false;
    for (auto& [idx, child] : node.children) {
      if (mates_only &&
          !(child->terminal_checked && child->is_terminal && !child->is_draw_terminal &&
            child->terminal_l > 0.5)) {
        continue;
      }
      found = true;
      const double score = score_child(*child);
      if (score > best) {
        best = score;
        best_idx = idx;
        best_child = child.get();
      }
    }
    return std::tuple<bool, int, Node*>{found, best_idx, best_child};
  };
  if (restrict_mates) {
    auto [found, best_idx, best_child] = pick_best(true);
    if (found && best_child != nullptr) return {best_idx, best_child};
  }
  auto [found, best_idx, best_child] = pick_best(false);
  (void)found;
  return {best_idx, best_child};
}

void MctsSession::expand_from_eval(Node& node, const Position& board, const float* logits,
                                   double w, double d, double l, bool is_root) {
  node.eval_w = w;
  node.eval_d = d;
  node.eval_l = l;
  node.eval_value = static_cast<float>(wdl_utility(w, d, l, board.side_to_move()));
  const std::vector<std::pair<int, Move>>* mapping_ptr = &pending_legal_mapping_;
  std::vector<std::pair<int, Move>> generated;
  if (pending_legal_mapping_.empty()) {
    generated = legal_move_indices(board);
    mapping_ptr = &generated;
  }
  const auto& mapping = *mapping_ptr;
  if (mapping.empty()) {
    return;
  }
  ++nodes_expanded_;
  std::vector<float> raw;
  raw.reserve(mapping.size());
  for (const auto& [idx, mv] : mapping) {
    (void)mv;
    raw.push_back(logits[idx]);
  }
  const auto clean = softmax_raw(raw, 1.0f);
  if (is_root) {
    root_clean_priors_.clear();
    for (size_t i = 0; i < mapping.size(); ++i) {
      root_clean_priors_[mapping[i].first] = clean[i];
    }
    if (add_noise_ && cfg_.root_policy_temp > 0.0f &&
        std::abs(cfg_.root_policy_temp - 1.0f) > 1e-6f) {
      expand_with_priors(node, mapping, softmax_raw(raw, cfg_.root_policy_temp));
      return;
    }
  }
  expand_with_priors(node, mapping, clean);
}

void MctsSession::expand_from_legal_eval(Node& node, const Position& board,
                                         const float* legal_logits, double w, double d, double l,
                                         bool is_root) {
  node.eval_w = w;
  node.eval_d = d;
  node.eval_l = l;
  node.eval_value = static_cast<float>(wdl_utility(w, d, l, board.side_to_move()));
  if (pending_legal_mapping_.empty()) {
    throw std::logic_error("expand_from_legal_eval without cached legal mapping");
  }
  const auto& mapping = pending_legal_mapping_;
  if (mapping.size() != pending_legal_indices_.size()) {
    throw std::logic_error("pending legal mapping/index size mismatch");
  }
  for (size_t i = 0; i < mapping.size(); ++i) {
    if (mapping[i].first != pending_legal_indices_[i]) {
      throw std::logic_error("pending legal move indices no longer match leaf");
    }
  }
  if (mapping.empty()) {
    return;
  }
  ++nodes_expanded_;
  std::vector<float> raw(legal_logits, legal_logits + mapping.size());
  const auto clean = softmax_raw(raw, 1.0f);
  if (is_root) {
    root_clean_priors_.clear();
    for (size_t i = 0; i < mapping.size(); ++i) {
      root_clean_priors_[mapping[i].first] = clean[i];
    }
    if (add_noise_ && cfg_.root_policy_temp > 0.0f &&
        std::abs(cfg_.root_policy_temp - 1.0f) > 1e-6f) {
      expand_with_priors(node, mapping, softmax_raw(raw, cfg_.root_policy_temp));
      return;
    }
  }
  expand_with_priors(node, mapping, clean);
}

void MctsSession::expand_with_priors(
    Node& node, const std::vector<std::pair<int, Move>>& mapping,
    const std::vector<float>& priors) {
  if (mapping.size() != priors.size()) {
    throw std::logic_error("policy priors do not match legal moves");
  }
  node.children.reserve(mapping.size());
  for (size_t i = 0; i < mapping.size(); ++i) {
    auto child = std::make_unique<Node>();
    child->prior = priors[i];
    child->move = mapping[i].second;
    node.children.emplace_back(mapping[i].first, std::move(child));
  }
}

void MctsSession::cache_pending_legal_indices(const Position& board) {
  pending_legal_mapping_ = legal_move_indices(board);
  pending_legal_indices_.clear();
  pending_legal_indices_.reserve(pending_legal_mapping_.size());
  for (const auto& [idx, move] : pending_legal_mapping_) {
    (void)move;
    pending_legal_indices_.push_back(idx);
  }
}

void MctsSession::clear_pending_legal() {
  pending_legal_indices_.clear();
  pending_legal_mapping_.clear();
}

void MctsSession::add_dirichlet_noise(Node& root) {
  if (root.children.empty()) return;
  std::mt19937_64 gen(use_rng_seed_ ? rng_seed_ : static_cast<std::uint64_t>(std::random_device{}()));
  std::gamma_distribution<double> gamma(cfg_.dirichlet_alpha, 1.0);
  std::vector<double> noise(root.children.size());
  double sum = 0;
  for (size_t i = 0; i < root.children.size(); ++i) {
    noise[i] = gamma(gen);
    if (noise[i] <= 0) noise[i] = 1e-20;
    sum += noise[i];
  }
  float eps = cfg_.dirichlet_epsilon;
  for (size_t i = 0; i < root.children.size(); ++i) {
    float n = static_cast<float>(noise[i] / sum);
    auto& child = root.children[i].second;
    child->prior = (1.0f - eps) * child->prior + eps * n;
  }
}

void MctsSession::backup(double w, double d, double l, bool is_draw_terminal) {
  for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
    Node* n = *it;
    n->N += 1;
    n->W_w += w;
    n->W_d += d;
    n->W_l += l;
    n->W += (w - l);
    if (is_draw_terminal) n->has_draw_terminal = true;
    std::swap(w, l);
  }
  for (int i = 0; i < path_depth_; ++i) path_board_.unmake_move();
  path_.clear();
  path_depth_ = 0;
  assert(path_board_.transposition_key() == root_board_.transposition_key());
}

void MctsSession::select_to_leaf() {
  assert(path_board_.transposition_key() == root_board_.transposition_key());
  path_.clear();
  path_.push_back(root_.get());
  path_depth_ = 0;

  Node* node = root_.get();
  bool is_terminal = false;
  std::array<double, 3> terminal_wdl = {0.0, 0.0, 0.0};

  while (node->expanded() && !is_terminal) {
    auto [idx, child] = select_child(*node, path_board_.side_to_move());
    if (child == nullptr) break;
    Move move = child->move;
    if (move.null()) {
      move = index_to_move(path_board_, idx);
    }
    if (move.null()) break;
    path_board_.make_move(move);
    ++path_depth_;
    node = child;
    path_.push_back(node);
    auto te = terminal_eval(*node, path_board_, true);
    is_terminal = te.first;
    terminal_wdl = te.second;
    if (is_terminal && cfg_.sticky_checkmates && !node->is_draw_terminal &&
        node->terminal_l > 0.5 && path_.size() >= 2) {
      path_[path_.size() - 2]->has_mate_child = true;
    }
  }

  if (is_terminal) {
    backup(terminal_wdl[0], terminal_wdl[1], terminal_wdl[2], node->is_draw_terminal);
    ++sims_done_;
    waiting_for_eval_ = false;
  } else {
    waiting_for_eval_ = true;
    cache_pending_legal_indices(path_board_);
  }
}

void MctsSession::advance_after_expand() {
  while (sims_done_ < sims_target_) {
    select_to_leaf();
    if (waiting_for_eval_) return;
  }
  collect_result();
  done_ = true;
  waiting_for_eval_ = false;
}

int MctsSession::positions_needing_eval(float* out_planes, int max_n) {
  if (done_ || !waiting_for_eval_ || max_n <= 0) return 0;
  if (pending_legal_indices_.empty()) cache_pending_legal_indices(path_board_);
  fill_planes(path_board_, out_planes);
  return 1;
}

void MctsSession::apply_eval(const float* logits, const float* values, int n) {
  if (done_ || !waiting_for_eval_) return;
  if (n < 1 || logits == nullptr || values == nullptr) {
    throw std::invalid_argument("apply_eval requires n>=1");
  }
  ++steps_;
  auto wdl = scalar_to_wdl(static_cast<double>(values[0]));

  if (need_root_eval_) {
    root_wdl_ = wdl;
    root_value_ = static_cast<float>(wdl_utility(wdl[0], wdl[1], wdl[2], root_turn_));
    expand_from_eval(*root_, root_board_, logits, wdl[0], wdl[1], wdl[2], true);
    clear_pending_legal();
    root_->N = 1;
    root_->W_w = wdl[0];
    root_->W_d = wdl[1];
    root_->W_l = wdl[2];
    root_->W = wdl[0] - wdl[2];
    if (add_noise_) add_dirichlet_noise(*root_);
    need_root_eval_ = false;
    waiting_for_eval_ = false;
    path_board_ = root_board_;
    advance_after_expand();
    return;
  }

  Node* leaf = path_.back();
  expand_from_eval(*leaf, path_board_, logits, wdl[0], wdl[1], wdl[2], false);
  clear_pending_legal();
  backup(wdl[0], wdl[1], wdl[2]);
  ++sims_done_;
  waiting_for_eval_ = false;

  if (sims_done_ >= sims_target_) {
    collect_result();
    done_ = true;
    return;
  }
  advance_after_expand();
}

void MctsSession::apply_eval_wdl(const float* logits, const float* wdl_ptr, int n) {
  if (done_ || !waiting_for_eval_) return;
  if (n < 1 || logits == nullptr || wdl_ptr == nullptr) {
    throw std::invalid_argument("apply_eval_wdl requires n>=1");
  }
  ++steps_;
  auto wdl = normalize_wdl(
      static_cast<double>(wdl_ptr[0]),
      static_cast<double>(wdl_ptr[1]),
      static_cast<double>(wdl_ptr[2]));

  if (need_root_eval_) {
    root_wdl_ = wdl;
    root_value_ = static_cast<float>(wdl_utility(wdl[0], wdl[1], wdl[2], root_turn_));
    expand_from_eval(*root_, root_board_, logits, wdl[0], wdl[1], wdl[2], true);
    clear_pending_legal();
    // Seed root with virtual visit N=1 so simulation #1 uses PUCT priors instead
    // of sqrt(0)=0 argmax tie-breaking on legal move index 0.
    root_->N = 1;
    root_->W_w = wdl[0];
    root_->W_d = wdl[1];
    root_->W_l = wdl[2];
    root_->W = wdl[0] - wdl[2];
    if (add_noise_) add_dirichlet_noise(*root_);
    need_root_eval_ = false;
    waiting_for_eval_ = false;
    path_board_ = root_board_;
    advance_after_expand();
    return;
  }

  Node* leaf = path_.back();
  expand_from_eval(*leaf, path_board_, logits, wdl[0], wdl[1], wdl[2], false);
  clear_pending_legal();
  backup(wdl[0], wdl[1], wdl[2]);
  ++sims_done_;
  waiting_for_eval_ = false;

  if (sims_done_ >= sims_target_) {
    collect_result();
    done_ = true;
    return;
  }
  advance_after_expand();
}

void MctsSession::apply_eval_legal(const float* legal_logits, int legal_count, float value) {
  if (done_ || !waiting_for_eval_) return;
  if (legal_logits == nullptr || legal_count != static_cast<int>(pending_legal_indices_.size())) {
    throw std::invalid_argument("legal logits must match pending legal move count");
  }
  ++steps_;
  auto wdl = scalar_to_wdl(static_cast<double>(value));

  if (need_root_eval_) {
    root_wdl_ = wdl;
    root_value_ = static_cast<float>(wdl_utility(wdl[0], wdl[1], wdl[2], root_turn_));
    expand_from_legal_eval(*root_, root_board_, legal_logits, wdl[0], wdl[1], wdl[2], true);
    clear_pending_legal();
    root_->N = 1;
    root_->W_w = wdl[0];
    root_->W_d = wdl[1];
    root_->W_l = wdl[2];
    root_->W = wdl[0] - wdl[2];
    if (add_noise_) add_dirichlet_noise(*root_);
    need_root_eval_ = false;
    waiting_for_eval_ = false;
    path_board_ = root_board_;
    advance_after_expand();
    return;
  }

  Node* leaf = path_.back();
  expand_from_legal_eval(*leaf, path_board_, legal_logits, wdl[0], wdl[1], wdl[2], false);
  clear_pending_legal();
  backup(wdl[0], wdl[1], wdl[2]);
  ++sims_done_;
  waiting_for_eval_ = false;

  if (sims_done_ >= sims_target_) {
    collect_result();
    done_ = true;
    return;
  }
  advance_after_expand();
}

void MctsSession::apply_eval_legal_wdl(const float* legal_logits, int legal_count,
                                       float w_in, float d_in, float l_in) {
  if (done_ || !waiting_for_eval_) return;
  if (legal_logits == nullptr || legal_count != static_cast<int>(pending_legal_indices_.size())) {
    throw std::invalid_argument("legal logits must match pending legal move count");
  }
  ++steps_;
  auto wdl = normalize_wdl(
      static_cast<double>(w_in), static_cast<double>(d_in), static_cast<double>(l_in));

  if (need_root_eval_) {
    root_wdl_ = wdl;
    root_value_ = static_cast<float>(wdl_utility(wdl[0], wdl[1], wdl[2], root_turn_));
    expand_from_legal_eval(*root_, root_board_, legal_logits, wdl[0], wdl[1], wdl[2], true);
    clear_pending_legal();
    root_->N = 1;
    root_->W_w = wdl[0];
    root_->W_d = wdl[1];
    root_->W_l = wdl[2];
    root_->W = wdl[0] - wdl[2];
    if (add_noise_) add_dirichlet_noise(*root_);
    need_root_eval_ = false;
    waiting_for_eval_ = false;
    path_board_ = root_board_;
    advance_after_expand();
    return;
  }

  Node* leaf = path_.back();
  expand_from_legal_eval(*leaf, path_board_, legal_logits, wdl[0], wdl[1], wdl[2], false);
  clear_pending_legal();
  backup(wdl[0], wdl[1], wdl[2]);
  ++sims_done_;
  waiting_for_eval_ = false;

  if (sims_done_ >= sims_target_) {
    collect_result();
    done_ = true;
    return;
  }
  advance_after_expand();
}

void MctsSession::collect_result() {
  result_ = MctsResult{};
  result_.root_value = root_value_;
  result_.root_wdl = {
      static_cast<float>(root_wdl_[0]),
      static_cast<float>(root_wdl_[1]),
      static_cast<float>(root_wdl_[2]),
  };

  bool has_visited = false;
  double max_visited_q = -std::numeric_limits<double>::infinity();
  double sum_w = 0.0, sum_d = 0.0, sum_l = 0.0, total_visits = 0.0;

  for (auto& [idx, child] : root_->children) {
    (void)idx;
    if (child->move.null() || child->N <= 0) continue;
    const double inv_n = 1.0 / static_cast<double>(child->N);
    const double p_w = child->W_l * inv_n;
    const double p_d = child->W_d * inv_n;
    const double p_l = child->W_w * inv_n;
    const double q = wdl_utility(p_w, p_d, p_l, root_turn_);
    if (!has_visited || q > max_visited_q) {
      max_visited_q = q;
      has_visited = true;
    }
    sum_w += child->N * p_w;
    sum_d += child->N * p_d;
    sum_l += child->N * p_l;
    total_visits += child->N;
  }

  if (total_visits > 0.0) {
    result_.searched_root_wdl = {
        static_cast<float>(sum_w / total_visits),
        static_cast<float>(sum_d / total_visits),
        static_cast<float>(sum_l / total_visits),
    };
  } else {
    result_.searched_root_wdl = result_.root_wdl;
  }

  // Clamp unvisited fallback Q so an optimistic raw root NN eval can never
  // beat every searched child and hijack improved_policy mass onto 0-visit moves.
  const double root_u_d = wdl_utility(root_wdl_[0], root_wdl_[1], root_wdl_[2], root_turn_);
  const double unvisited_q = has_visited ? std::min(root_u_d, max_visited_q) : root_u_d;

  for (auto& [idx, child] : root_->children) {
    if (child->move.null()) continue;
    result_.moves_uci.push_back(move_to_uci(child->move));
    result_.native_moves.push_back(child->move);
    result_.indices.push_back(idx);
    result_.visits.push_back(static_cast<double>(child->N));
    if (child->N > 0) {
      const double inv_n = 1.0 / static_cast<double>(child->N);
      const double p_w = child->W_l * inv_n;
      const double p_d = child->W_d * inv_n;
      const double p_l = child->W_w * inv_n;
      result_.q_values.push_back(wdl_utility(p_w, p_d, p_l, root_turn_));
      result_.child_wdl.push_back(p_w);
      result_.child_wdl.push_back(p_d);
      result_.child_wdl.push_back(p_l);
    } else {
      result_.q_values.push_back(unvisited_q);
      result_.child_wdl.push_back(root_wdl_[0]);
      result_.child_wdl.push_back(root_wdl_[1]);
      result_.child_wdl.push_back(root_wdl_[2]);
    }
    result_.priors.push_back(static_cast<double>(child->prior));
    auto it = root_clean_priors_.find(idx);
    result_.clean_priors.push_back(it != root_clean_priors_.end() ? it->second
                                                                  : child->prior);
  }
}

ExportedNode MctsSession::export_node(int idx, const Node& node, int depth_left) {
  ExportedNode out;
  out.index = idx;
  if (!node.move.null()) out.move_uci = move_to_uci(node.move);
  out.N = node.N;
  out.W = node.W;
  out.prior = node.prior;
  if (depth_left <= 0) return out;
  out.children.reserve(node.children.size());
  for (const auto& [cidx, child] : node.children) {
    if (!child) continue;
    out.children.push_back(export_node(cidx, *child, depth_left - 1));
  }
  return out;
}

std::vector<ExportedNode> MctsSession::export_tree(int max_depth) const {
  std::vector<ExportedNode> out;
  if (!root_ || max_depth <= 0) return out;
  out.reserve(root_->children.size());
  for (const auto& [idx, child] : root_->children) {
    if (!child) continue;
    out.push_back(export_node(idx, *child, max_depth - 1));
  }
  return out;
}

}  // namespace immortalite
