// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <cstddef>
// cuDNN 9.1 backend descriptor ABI for the pinned ZLUDA/ROCm runtime.
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cudnn_graph.h>
#include <exception>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>
using P = void *;
using Status = cudnnStatus_t;
using Name = cudnnBackendAttributeName_t;
using Type = cudnnBackendAttributeType_t;
using Kind = cudnnBackendDescriptorType_t;
using I = int64_t;
#define A(x) CUDNN_ATTR_##x
#define D(x) CUDNN_BACKEND_##x##_DESCRIPTOR
#define T(x) CUDNN_TYPE_##x
#define OK CUDNN_STATUS_SUCCESS
#define BAD CUDNN_STATUS_BAD_PARAM
#define NO CUDNN_STATUS_NOT_SUPPORTED
#define REQUIRE(x)                                                             \
  do {                                                                         \
    if (!(x))                                                                  \
      throw Failure{BAD, #x};                                                  \
  } while (0)
#define SUPPORT(x)                                                             \
  do {                                                                         \
    if (!(x))                                                                  \
      throw Failure{NO, #x};                                                   \
  } while (0)
#define RUN(x)                                                                 \
  do {                                                                         \
    if ((x) != 0)                                                              \
      throw Failure{CUDNN_STATUS_EXECUTION_FAILED, #x};                        \
  } while (0)
struct Failure {
  Status code;
  const char *message;
};

struct Descriptor;
using Ref = std::shared_ptr<Descriptor>;
struct Attribute {
  Type type{};
  std::vector<unsigned char> bytes;
  std::vector<Ref> refs;
  template <class V> V get(size_t i = 0) const {
    REQUIRE(i < bytes.size() / sizeof(V));
    V v;
    memcpy(&v, bytes.data() + sizeof(V) * i, sizeof(V));
    return v;
  }
};
struct Plan;
struct Descriptor {
  Kind kind;
  bool ready = false;
  std::map<Name, Attribute> attrs;
  std::shared_ptr<Plan> plan;
  explicit Descriptor(Kind k) : kind(k) {}
  bool has(Name a) const { return attrs.count(a); }
  const Attribute &at(Name a) const {
    auto i = attrs.find(a);
    if (i == attrs.end())
      fprintf(stderr, "[graph] missing descriptor=%d attr=%d\n", int(kind),
              int(a));
    REQUIRE(i != attrs.end());
    return i->second;
  }
  Ref child(Name a) const {
    const auto &v = at(a).refs;
    REQUIRE(v.size() == 1);
    return v.front();
  }
  int mode(Name a) const { return at(a).get<int>(); }
  I num(Name a, I def = 0) const { return has(a) ? at(a).get<I>() : def; }
  double scalar(Name a, double def) const {
    if (!has(a))
      return def;
    auto &v = at(a);
    return v.type == T(FLOAT) ? v.get<float>() : v.get<double>();
  }
  bool flag(Name a) const { return has(a) && at(a).get<unsigned char>(); }
  void link(Name a, Ref ref) { attrs[a] = {T(BACKEND_DESCRIPTOR), {}, {ref}}; }
  void number(Name a, I n) {
    Attribute z;
    z.type = T(INT64);
    z.bytes.resize(sizeof n);
    memcpy(z.bytes.data(), &n, sizeof n);
    attrs[a] = std::move(z);
  }
};
struct Tensor {
  I uid;
  int type;
  bool temp, byValue;
  std::vector<int> shape, stride;
  size_t bytes;
  explicit Tensor(const Descriptor &t) {
    REQUIRE(t.kind == D(TENSOR) && t.has(A(TENSOR_UNIQUE_ID)));
    uid = t.num(A(TENSOR_UNIQUE_ID));
    type = t.mode(A(TENSOR_DATA_TYPE));
    temp = t.flag(A(TENSOR_IS_VIRTUAL));
    byValue = t.flag(A(TENSOR_IS_BY_VALUE));
    SUPPORT((type == 0 || type == 2 || type == 9 || type == 4 || type == 10 ||
             (type == 11 && temp) || (type == 1 && byValue)) &&
            !(temp && byValue) && t.num(A(TENSOR_VECTOR_COUNT), 1) == 1);
    auto &dims = t.at(A(TENSOR_DIMENSIONS)), &str = t.at(A(TENSOR_STRIDES));
    REQUIRE(dims.bytes.size() == str.bytes.size());
    size_t length = 1;
    for (size_t i = 0; i < dims.bytes.size() / 8; i++) {
      I d = dims.get<I>(i), s = str.get<I>(i);
      REQUIRE(d > 0 && d <= INT_MAX && s > 0 && s <= INT_MAX &&
              length <= size_t(INT_MAX / d));
      shape.push_back(d);
      stride.push_back(s);
      length *= d;
    }
    bytes = length * ((type == 0 || type == 4)    ? 4
                      : (type == 1 || type == 10) ? 8
                                                  : 2);
  }
  bool dense() const {
    int n = 1;
    for (int i = int(shape.size()) - 1; i >= 0; i--) {
      if (shape[i] != 1 && stride[i] != n)
        return false;
      n *= shape[i];
    }
    return true;
  }
  bool nhwc() const {
    return shape.size() == 4 && stride[1] == 1 && stride[3] == shape[1] &&
           stride[2] == shape[1] * shape[3] &&
           (shape[0] == 1 || stride[0] == shape[1] * shape[2] * shape[3]);
  }
  Tensor packed() const {
    auto t = *this;
    int s = 1;
    for (int i = int(shape.size()) - 1; i >= 0; i--) {
      t.stride[i] = s;
      s *= shape[i];
    }
    return t;
  }
  bool same(const Tensor &t) const {
    return type == t.type && shape == t.shape && stride == t.stride &&
           temp == t.temp && byValue == t.byValue;
  }
};
using Bindings = std::map<I, P>;

struct Attention {
  // q,k,v,o,L = inputs, output and log-sum-exp. g = output gradient.
  // Q,K,V = gradients. t,n,u = scale, mask fill, dropout multiplier.
  std::map<char, I> roles;
  int b, h, s, d, m;
  bool backward, causal, bf, stats;
  int strides[9 * 4]{};
  size_t rows, acc;
  __attribute__((visibility("hidden"))) bool
  match(const std::vector<Ref> &graph, const std::map<I, Tensor> &tensors);
  __attribute__((visibility("hidden"))) size_t workspace() const;
  __attribute__((visibility("hidden"))) void
  run(const Bindings &bindings, P base, cudaStream_t stream) const;
};

struct __attribute__((visibility("hidden"))) GraphEdges {
  std::vector<Tensor> inputs;
  Tensor output;
};
__attribute__((visibility("hidden"))) GraphEdges graph_edges(const Ref &op);
