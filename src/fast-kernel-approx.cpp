#include "fast-kernel-approx.h"
#include <algorithm>
#include <limits>
#include <cmath>
#include <utility>
#include "utils.h"
#include <functional>
#include "misc.h"

#ifdef MSSM_PROF
#include "profile.h"
#endif

template<bool has_extra>
using get_X_root_output =
  std::tuple<std::unique_ptr<KD_note>, std::unique_ptr<source_node<has_extra > >,
             arma::uvec>;

/* the function computes the k-d tree and permutate the input matrix
 * and weights. It returns a permutation vector to undo the permutation */
template<bool has_extra>
get_X_root_output<has_extra> get_X_root
  (arma::mat &X, arma::vec &ws, const arma::uword N_min, arma::mat *xtra,
   thread_pool &pool)
{
  get_X_root_output<has_extra> out;
  auto &node = std::get<0>(out);
  auto &snode = std::get<1>(out);
  auto &old_idx = std::get<2>(out);

  node.reset(new KD_note(get_KD_tree(X, N_min, pool)));

  /* make permutation to get original order */
  arma::uvec new_idx = node->get_indices_parent();
  old_idx.resize(X.n_cols);
  std::iota(old_idx.begin(), old_idx.end(), 0L);
  node->set_indices(old_idx);
  arma::uword i = 0L;
  for(auto n : new_idx)
    old_idx[n] = i++;

  /* permutate */
  X = X.cols(new_idx);
  ws = ws(new_idx);
  if(has_extra)
    *xtra = xtra->cols(new_idx);

  snode.reset(new source_node<has_extra>(X, ws, *node, xtra));

  return out;
}

using get_Y_root_output =
  std::tuple<std::unique_ptr<KD_note>, std::unique_ptr<query_node>,
             arma::uvec>;

/* the function computes the k-d tree and permutate the input matrix.
 * It returns a permutation vector to undo the permutation */
template<bool has_extra>
get_Y_root_output get_Y_root
  (arma::mat &Y, const arma::uword N_min, arma::mat *xtra,
   thread_pool &pool)
{
  get_Y_root_output out;
  auto &node  = std::get<0L>(out);
  auto &snode = std::get<1L>(out);
  auto &old_idx = std::get<2>(out);

  node.reset(new KD_note(get_KD_tree(Y, N_min, pool)));

  /* make permutation to get original order */
  arma::uvec new_idx = node->get_indices_parent();
  old_idx.resize(Y.n_cols);
  std::iota(old_idx.begin(), old_idx.end(), 0L);
  node->set_indices(old_idx);
  arma::uword i = 0L;
  for(auto n : new_idx)
    old_idx[n] = i++;

  /* permutate */
  Y = Y.cols(new_idx);
  if(has_extra)
    *xtra = xtra->cols(new_idx);

  snode.reset(new query_node(Y, *node));

  return out;
}

template<bool has_extra>
struct comp_weights {
  arma::vec &log_weights;
  const arma::mat &X;
  const arma::vec &ws_log;
  const arma::mat &Y;
  const double eps;
  const trans_obj &kernel;
  const arma::mat *X_extra;
  arma::mat *Y_extra;
  const FSKA_cpp_xtra_func &extra_func;

  void add_centroid(const source_node<has_extra> &source,
                    arma::uword first, arma::uword last) const
  {
    const double *xp = source.centroid.memptr();
    const double *xp_extra = has_extra ? source.extra->memptr() : nullptr;
    const double source_weight = std::log(source.weight);
    for(arma::uword i = first; i < last; ++i){
      const double *yp = Y.colptr(i);
      const double term = kernel(xp, yp, Y.n_rows, source_weight);
      log_weights[i] = log_sum_log(log_weights[i], term);
      if(has_extra && term != -std::numeric_limits<double>::infinity())
        extra_func(xp, yp, xp_extra, Y_extra->colptr(i), term);
    }
  }

  void add_leaf(const source_node<has_extra> &source,
                arma::uword first, arma::uword last) const
  {
    const arma::uword source_first = source.node.get_start(),
      source_last = source.node.get_end(),
      n_sources = source_last - source_first,
      n_stats = has_extra ? Y_extra->n_rows : 0L;

    M_THREAD_LOCAL std::vector<double> mem;
    if(mem.size() < n_sources + n_stats)
      mem.resize(n_sources + n_stats);
    arma::vec terms(mem.data(), n_sources, false);
    arma::vec stats(mem.data() + n_sources, n_stats, false);

    for(arma::uword j = first; j < last; ++j){
      const double *yp = Y.colptr(j);
      double max_term = std::numeric_limits<double>::lowest();
      if(has_extra)
        stats.zeros();

      for(arma::uword i = source_first; i < source_last; ++i){
        const double *xp = X.colptr(i);
        const double term = kernel(xp, yp, Y.n_rows, ws_log[i]);
        terms[i - source_first] = term;
        max_term = std::max(max_term, term);
        if(has_extra && term != -std::numeric_limits<double>::infinity())
          extra_func(xp, yp, X_extra->colptr(i), stats.memptr(), term);
      }

      log_weights[j] = log_sum_log(log_weights[j], log_sum_log(terms, max_term));
      if(has_extra)
        Y_extra->col(j) += stats;
    }
  }

  void do_work(const source_node<has_extra> &source, const query_node &query,
               arma::uword first, arma::uword last) const
  {
    first = std::max(first, query.start);
    last = std::min(last, query.end);
    if(first >= last || source.zero_mass)
      return;

    // Keep finite log weights on the exact path if their linear sum underflows.
    if(source.weight > 0.){
      // Use the full node bounds for the same approximation in every block.
      auto log_dens = kernel(query.borders, source.borders);
      double k_min = std::exp(log_dens[0L]), k_max = std::exp(log_dens[1L]);
      if(source.weight *
         (k_max - k_min) / ((k_max + k_min) / 2. + 1e-16) < 2. * eps){
        add_centroid(source, first, last);
        return;
      }
    }

    if(source.is_leaf && query.is_leaf){
      add_leaf(source, first, last);
      return;
    }

    if(query.is_leaf){
      do_work(*source.left, query, first, last);
      do_work(*source.right, query, first, last);
      return;
    }

    if(source.is_leaf){
      do_work(source, *query.left, first, last);
      do_work(source, *query.right, first, last);
      return;
    }

    do_work(*source.left, *query.left, first, last);
    do_work(*source.left, *query.right, first, last);
    do_work(*source.right, *query.left, first, last);
    do_work(*source.right, *query.right, first, last);
  }
};

template<bool has_extra>
FSKA_cpp_permutation FSKA_cpp(
    arma::vec &log_weights, arma::mat &X, arma::mat &Y, arma::vec &ws_log,
    const arma::uword N_min, const double eps, const trans_obj &kernel,
    thread_pool &pool, const bool has_transformed, arma::mat *X_extra,
    arma::mat *Y_extra, FSKA_cpp_xtra_func extra_func)
{
#ifdef MSSM_DEBUG
  if(log_weights.n_elem != Y.n_cols)
    throw std::invalid_argument(
        "Dimensions of 'log_weights' and 'Y' do not match");
  if(has_extra != (bool)X_extra or has_extra != (bool)Y_extra)
    throw std::invalid_argument(
        "'has_extra' not equal to 'X_extra' or 'Y_extra'");
  if(Y_extra and Y_extra->n_cols != Y.n_cols)
    throw std::invalid_argument(
        "invalid 'Y_extra' and 'Y'");
  if(X_extra and X_extra->n_cols != X.n_cols)
    throw std::invalid_argument(
        "invalid 'X_extra' and 'X'");
  if((bool)extra_func != has_extra)
    throw std::invalid_argument(
      "invalid 'extra_func' and 'has_extra'");
#endif

#ifdef MSSM_PROF
  // profiler prof("FSKA_cpp");
#endif

  /* transform X and Y before doing any computation */
  if(!has_transformed){
    auto t1 = pool.submit(std::bind(
      &trans_obj::trans_X, &kernel, std::ref(X)));
    auto t2 = pool.submit(std::bind(
      &trans_obj::trans_Y, &kernel, std::ref(Y)));
    t1.get();
    t2.get();
  }

  /* form trees */
  auto X_root = get_X_root<has_extra>(X, ws_log, N_min, X_extra, pool);
  auto Y_root = get_Y_root<has_extra>(Y,         N_min, Y_extra, pool);

  const auto &source = *std::get<1L>(X_root);
  const auto &query = *std::get<1L>(Y_root);
  const comp_weights<has_extra> worker{
    log_weights, X, ws_log, Y, eps, kernel, X_extra, Y_extra, extra_func};

  if(!pool.has_threads)
    worker.do_work(source, query, 0L, Y.n_cols);
  else {
    // Each task writes to a disjoint range of query weights and statistics.
    const arma::uword block_size = get_inc_n_block<8L>(Y.n_cols, pool).inc;
    std::vector<std::future<void> > futures;
    futures.reserve(1L + (Y.n_cols - 1L) / block_size);
    try {
      for(arma::uword first = 0L, last = 0L; first < Y.n_cols; first = last){
        last = first + std::min(block_size, Y.n_cols - first);
        futures.push_back(pool.submit([&, first, last]{
          worker.do_work(source, query, first, last);
        }));
      }
      for(auto &task : futures)
        task.get();
    } catch(...) {
      for(auto &task : futures)
        if(task.valid())
          task.wait();
      throw;
    }
  }

  /* transform back */
  if(!has_transformed){
    auto ta = pool.submit(std::bind(
      &trans_obj::trans_inv_X, &kernel, std::ref(X)));
    kernel.trans_inv_Y(Y);
    ta.get();
  }

  return
  { std::move(std::get<2L>(X_root)) , std::move(std::get<2L>(Y_root)) };
}

template FSKA_cpp_permutation FSKA_cpp<true>(
    arma::vec&, arma::mat&, arma::mat&, arma::vec&, const arma::uword,
    const double, const trans_obj&, thread_pool&, const bool,
    arma::mat*, arma::mat*, FSKA_cpp_xtra_func);
template FSKA_cpp_permutation FSKA_cpp<false>(
    arma::vec&, arma::mat&, arma::mat&, arma::vec&, const arma::uword,
    const double, const trans_obj&, thread_pool&, const bool,
    arma::mat*, arma::mat*, FSKA_cpp_xtra_func);

template<bool has_extra>
std::unique_ptr<const source_node<has_extra> > set_child
  (const arma::mat &X, const arma::vec &ws, const KD_note &node,
   const arma::mat *extra, const bool is_left)
{
  typedef std::unique_ptr<const source_node<has_extra> > ptr_out;
  if(node.is_leaf())
    return ptr_out();
  if(is_left)
    return ptr_out(
      new source_node<has_extra>(X, ws, node.get_left (), extra));
  return ptr_out(
      new source_node<has_extra>(X, ws, node.get_right(), extra));
}

template<bool has_extra>
arma::vec set_centroid
  (const source_node<has_extra> &snode, const arma::mat &X, const arma::vec &ws)
{
  if(snode.weight == 0.)
    return arma::vec(X.n_rows, arma::fill::zeros);

  if(snode.is_leaf){
    arma::vec centroid(X.n_rows, arma::fill::zeros);
    const auto &indices = snode.node.get_indices();
    for(auto idx : indices){
      const double w = std::exp(ws[idx]);
      centroid += w * X.unsafe_col(idx);
    }
    centroid /= snode.weight;

    return centroid;
  }

  double w1 = snode.left->weight, w2 = snode.right->weight;
  return
    (w1 / (w1 + w2)) * snode.left->centroid +
    (w2 / (w1 + w2)) * snode.right->centroid;
}

template<bool has_extra>
double set_weight(const source_node<has_extra> &snode, const arma::vec &ws)
{
  if(snode.is_leaf){
    const auto &indices = snode.node.get_indices();
    double weight = 0.;
    for(auto idx : indices)
      weight += std::exp(ws[idx]);

    return weight;
  }

  return snode.left->weight + snode.right->weight;
}

template<bool has_extra>
bool has_zero_mass(const source_node<has_extra> &snode, const arma::vec &ws)
{
  if(snode.weight != 0.)
    return false;
  if(!snode.is_leaf)
    return snode.left->zero_mass && snode.right->zero_mass;

  const auto &indices = snode.node.get_indices();
  return std::all_of(indices.begin(), indices.end(), [&](arma::uword idx){
    return ws[idx] == -std::numeric_limits<double>::infinity();
  });
}

template<class T>
hyper_rectangle set_borders(const T &snode, const arma::mat &X){
  if(snode.is_leaf)
    return hyper_rectangle(X, snode.node.get_indices());

  return hyper_rectangle(snode.left->borders, snode.right->borders);
}

template<bool has_extra>
std::unique_ptr<arma::vec> set_extra
  (const source_node<has_extra> &snode, const arma::mat *extra,
   const arma::vec &ws)
{
#ifdef MSSM_DEBUG
  if((bool)extra != has_extra)
    throw std::invalid_argument("invalid 'has_extra' and 'extra'");
#endif

  typedef std::unique_ptr<arma::vec> ptr_out;

  if(!has_extra)
    return ptr_out();
  if(snode.weight == 0.)
    return ptr_out(new arma::vec(extra->n_rows, arma::fill::zeros));

  ptr_out out(new arma::vec(extra->n_rows, arma::fill::none));
  arma::vec &xtr = *out;

  if(snode.is_leaf){
    xtr.zeros();
    const auto &indices = snode.node.get_indices();
    for(auto idx : indices){
      const double w = std::exp(ws[idx]);
      if(w != 0.)
        xtr += w * extra->unsafe_col(idx);
    }
    xtr /= snode.weight;

    return out;
  }

  double w1 = snode.left->weight, w2 = snode.right->weight;
  xtr =
    (w1 / (w1 + w2)) * *snode.left->extra +
      (w2 / (w1 + w2)) * *snode.right->extra;
  return out;
}

template<bool has_extra>
source_node<has_extra>::source_node
  (const arma::mat &X, const arma::vec &ws, const KD_note &node,
   const arma::mat *extra):
  node(node), left(set_child<has_extra>(X, ws, node, extra, true)),
  right(set_child<has_extra>(X, ws, node, extra, false)),
  weight(set_weight(*this, ws)), zero_mass(has_zero_mass(*this, ws)),
  centroid(set_centroid<has_extra>(*this, X, ws)),
  borders(set_borders(*this, X)), extra(set_extra<has_extra>(*this, extra, ws))
  { }

template class source_node<true >;
template class source_node<false>;

inline std::unique_ptr<const query_node> set_child_query
  (const arma::mat &X, const KD_note &node, const bool is_left)
{
  if(node.is_leaf())
    return std::unique_ptr<query_node>();
  if(is_left)
    return std::unique_ptr<query_node>(
      new query_node(X, node.get_left ()));
  return std::unique_ptr<query_node>(
    new query_node(X, node.get_right()));
}

query_node::query_node(const arma::mat &Y, const KD_note &node):
  node(node), left(set_child_query(Y, node, true)),
  right(set_child_query(Y, node, false)), borders(set_borders(*this, Y)),
  start(is_leaf ? node.get_start() : left->start),
  end(is_leaf ? node.get_end() : right->end) { }
