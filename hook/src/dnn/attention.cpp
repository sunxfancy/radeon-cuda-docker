// SPDX-License-Identifier: MPL-2.0
// Match cuDNN Frontend's dense, zero-dropout SDPA lowering. Symbols are
// local tensor roles, never frontend-assigned UIDs. Require every edge.
#include "graph_internal.h"
extern "C" int rcd_flash_strided(int, int, int, float, int, int, int, int, int,
                                 int, intptr_t *, const int *)
    __attribute__((weak));
extern "C" int hipMemsetAsync(P, int, size_t, P);
#include <atomic>
static std::atomic<unsigned long long> launches[2]{};
extern "C" unsigned long long rcd_sdpa_launches(int backward) {
  return launches[backward != 0].load(std::memory_order_relaxed);
}

bool Attention::match(const std::vector<Ref> &graph,
                      const std::map<I, Tensor> &tensors) {
  if (!rcd_flash_strided || graph.size() < 10)
    return false;
  // In newer zero-dropout backward graphs the frontend subtracts LSE
  // before masking and omits multiplication of dP by the dropout scale.
  const bool compact = graph.size() == 18 || graph.size() == 22;
  backward = compact || graph.size() == 19 || graph.size() == 23;
  causal = graph.size() == 14 || graph.size() == 23 || graph.size() == 22;
  size_t i = 0;
  auto bind = [&](char name, const Tensor &t) {
    if (roles.count(name))
      return roles.at(name) == t.uid;
    for (auto pair : roles)
      if (pair.second == t.uid)
        return false;
    roles[name] = t.uid;
    return true;
  };
  enum { mm = -1, transpose = -2, sum = -3, maximum = -4 };
  auto step = [&](int mode, const char *inputs, char output, int axis = -1) {
    if (i >= graph.size())
      return false;
    auto r = graph[i++];
    if (mode == mm) {
      if (r->kind != D(OPERATION_MATMUL) ||
          r->child(A(OPERATION_MATMUL_DESC))->mode(A(MATMUL_COMP_TYPE)) != 0)
        return false;
    } else if (mode == transpose) {
      if (r->kind != D(OPERATION_RESHAPE))
        return false;
    } else if (mode == sum || mode == maximum) {
      if (r->kind != D(OPERATION_REDUCTION) ||
          r->child(A(OPERATION_REDUCTION_DESC))->mode(A(REDUCTION_OPERATOR)) !=
              (mode == sum ? 0 : 3))
        return false;
    } else {
      if (r->kind != D(OPERATION_POINTWISE))
        return false;
      auto spec = r->child(A(OPERATION_POINTWISE_PW_DESCRIPTOR));
      if (spec->mode(A(POINTWISE_MODE)) != mode ||
          spec->num(A(POINTWISE_AXIS), -1) != axis ||
          r->scalar(A(OPERATION_POINTWISE_ALPHA1), 1) != 1 ||
          r->scalar(A(OPERATION_POINTWISE_ALPHA2), 1) != 1)
        return false;
    }
    auto edges = graph_edges(r);
    if (edges.inputs.size() != strlen(inputs))
      return false;
    for (size_t j = 0; j < edges.inputs.size(); j++)
      if (!bind(inputs[j], edges.inputs[j]))
        return false;
    return bind(output, edges.output);
  };
#define PW(name) CUDNN_POINTWISE_##name
  // Backward first computes the row-wise dot product of dO and O.
  if (backward && !(step(PW(MUL), "go", 'a') && step(sum, "a", 'b') &&
                    step(PW(MUL), "bu", 'c')))
    return false;
  // Both passes form scaled QK^T and optionally a top-left causal mask.
  if (!step(mm, "qk", 'x') || !step(PW(MUL), "xt", 'y'))
    return false;
  if (compact && !step(PW(SUB), "yL", 'f'))
    return false;
  const char *scores = compact ? "f" : "y";
  if (causal &&
      !(step(PW(GEN_INDEX), scores, 'i', 2) &&
        step(PW(GEN_INDEX), scores, 'j', 3) && step(PW(CMP_GE), "ij", 'z') &&
        step(PW(BINARY_SELECT), compact ? "fnz" : "ynz", 'w')))
    return false;
  // Forward normalizes by row. Backward reconstructs P from saved LSE.
  if (!backward) {
    if (!(step(maximum, causal ? "w" : "y", 'r') &&
          step(PW(SUB), causal ? "wr" : "yr", 'f') && step(PW(EXP), "f", 'e') &&
          step(sum, "e", 'l') && step(PW(LOG), "l", 'p') &&
          step(PW(ADD), "rp", 'L') && step(PW(DIV), "el", 'P') &&
          step(mm, "Pv", 'o')))
      return false;
  } else if (!((compact || step(PW(SUB), causal ? "wL" : "yL", 'f')) &&
               step(PW(EXP), compact && causal ? "w" : "f", 'e') &&
               step(transpose, "e", 'E') && step(mm, "Eg", 'V') &&
               step(mm, "gv", 'A') && (compact || step(PW(MUL), "Au", 'B')) &&
               step(PW(SUB), compact ? "Ac" : "Bc", 'C') &&
               step(PW(MUL), "Ce", 'D') && step(PW(MUL), "Dt", 'F') &&
               step(transpose, "F", 'G') && step(mm, "Gq", 'K') &&
               step(transpose, "k", 'H') && step(mm, "FH", 'J') &&
               step(PW(IDENTITY), "J", 'Q')))
    return false;
#undef PW
  if (i != graph.size())
    return false;
  auto tensor = [&](char c) -> const Tensor & {
    return tensors.at(roles.at(c));
  };
  const auto &q = tensor('q');
  if (q.shape.size() != 4 || tensor('v').shape.size() != 4)
    return false;
  b = q.shape[0];
  h = q.shape[1];
  s = q.shape[2];
  d = q.shape[3];
  m = tensor('v').shape[backward ? 3 : 2];
  bf = q.type == 9;
  if ((!bf && q.type != 2) || (d != 32 && d != 64 && d != 128) ||
      (causal && m != s))
    return false;
  stats = !tensor('L').temp;
  if (backward && !stats)
    return false;
  for (auto [c, id] : roles) {
    const auto &t = tensors.at(id);
    if (t.byValue) {
      if (!strchr("tnu", c) || t.type != 0 || t.bytes != 4)
        return false;
    } else if (strchr("tnu", c))
      return false;
    else if (c == 'L' || c == 'c' || c == 'J') {
      if (t.type != 0 ||
          t.shape != std::vector<int>{b, h, s, c == 'J' ? d : 1} || !t.dense())
        return false;
    } else if (!strchr("qkvogQKV", c)) {
      if (!t.temp)
        return false;
      std::vector<int> shape = {b, h, s, m};
      if (strchr("rlpb", c))
        shape[3] = 1;
      if (c == 'a')
        shape[3] = d;
      if (c == 'E' || c == 'G')
        std::swap(shape[2], shape[3]);
      if (c == 'H')
        shape = {b, h, m, d};
      if (t.shape != shape)
        return false;
    }
  }
  const char *layout = "qkvoLgQKV";
  for (int j = 0; j < (backward ? 9 : 4); j++) {
    if (j == 4)
      continue;
    auto t = tensor(layout[j]);
    if (j == 1 || (backward && j == 2)) {
      if (t.shape.size() != 4)
        return false;
      std::swap(t.stride[2], t.stride[3]);
      std::swap(t.shape[2], t.shape[3]);
    }
    int len = (j == 1 || j == 2 || j >= 7) ? m : s;
    if (t.type != q.type || t.temp ||
        t.shape != std::vector<int>{b, h, len, d} || t.stride[3] != 1 ||
        !(t.dense() || (t.stride[1] == d && t.stride[2] == h * d &&
                        (b == 1 || t.stride[0] == h * len * d))))
      return false;
    std::copy(t.stride.begin(), t.stride.end(), strides + 4 * j);
  }
  rows = (size_t(b) * h * s * 4 + 255) & ~size_t(255);
  acc = size_t(b) * h * s * d * 4;
  return true;
}

size_t Attention::workspace() const {
  return backward ? rows + acc : 256 + (stats ? 0 : rows);
}

void Attention::run(const Bindings &bindings, P base,
                    cudaStream_t stream) const {
  SUPPORT(!stream);
  auto ptr = [&](char c) { return bindings.at(roles.at(c)); };
  auto value = [&](char c) {
    float x;
    memcpy(&x, ptr(c), 4);
    return x;
  };
  float scale = value('t');
  SUPPORT(std::isfinite(scale) && (!causal || value('n') <= -1e20f) &&
          (!backward || value('u') == 1));
  intptr_t args[11]{};
  for (int j = 0; j < (backward ? 9 : 4); j++)
    if (j != 4)
      args[j] = intptr_t(ptr("qkvoLgQKV"[j]));
  args[4] = stats ? intptr_t(ptr('L')) : intptr_t(base) + 256;
  if (backward) {
    args[9] = intptr_t(base);
    args[10] = intptr_t(base) + rows;
  } else
    args[5] = intptr_t(base);
  RUN(hipMemsetAsync(base, 0, workspace(), nullptr));
  RUN(rcd_flash_strided(backward, bf, causal, scale, b, h, s, d, h, m, args,
                        strides));
  launches[backward].fetch_add(1, std::memory_order_relaxed);
  fprintf(stderr, "[sdpa] AOTriton %s %s B=%d H=%d S=%d KV=%d D=%d causal=%d\n",
          backward ? "backward" : "forward", bf ? "bf16" : "fp16", b, h, s, m,
          d, causal);
}
