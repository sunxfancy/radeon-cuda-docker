// SPDX-License-Identifier: MPL-2.0
#include "graph_internal.h"

static thread_local char errorText[512];
template <class F> static Status api(F f) noexcept {
  try {
    f();
    return OK;
  } catch (const Failure &e) {
    snprintf(errorText, sizeof errorText, "rcd: %s", e.message);
    fprintf(stderr, "[graph] %s\n", errorText);
    return e.code;
  } catch (const std::bad_alloc &) {
    return CUDNN_STATUS_ALLOC_FAILED;
  } catch (...) {
    return CUDNN_STATUS_INTERNAL_ERROR;
  }
}
extern "C" void cudnnGetLastErrorString(char *dst, size_t n) {
  if (dst && n) {
    snprintf(dst, n, "%s", errorText);
    errorText[0] = 0;
  }
}

static Ref &get(P p) {
  REQUIRE(p && *static_cast<Ref *>(p));
  return *static_cast<Ref *>(p);
}
static size_t width(Type t) {
  switch (t) {
  case T(BOOLEAN):
  case T(CHAR):
    return 1;
  case T(INT64):
  case T(VOID_PTR):
  case T(HANDLE):
  case T(DOUBLE):
    return 8;
  case T(FRACTION):
    return 16;
  default:
    return 4;
  }
}
struct Perf {
  int algo, status;
  float time;
  size_t memory;
  int det, math, res[3];
};
static_assert(sizeof(Perf) == 48);
extern "C" {

int cudnnCreateTensorDescriptor(P *), cudnnCreateFilterDescriptor(P *),
    cudnnCreateConvolutionDescriptor(P *);
int cudnnDestroyTensorDescriptor(P), cudnnDestroyFilterDescriptor(P),
    cudnnDestroyConvolutionDescriptor(P);
int cudnnSetTensorNdDescriptor(P, int, int, const int *, const int *);
int cudnnSetFilterNdDescriptor(P, int, int, int, const int *);
int cudnnSetConvolutionNdDescriptor(P, int, const int *, const int *,
                                    const int *, int, int);
int cudnnSetConvolutionGroupCount(P, int);
#define CONV_API(name)                                                         \
  int cudnnGetConvolution##name##Algorithm_v7(P, P, P, P, P, int, int *,       \
                                              Perf *);                         \
  int cudnnConvolution##name(P, P, P, P, P, P, P, int, P, size_t, P, P, P)
CONV_API(Forward);
CONV_API(BackwardData);
CONV_API(BackwardFilter);
int rcdMiAcquire(P, P, P *, P *) __attribute__((weak));
int rcdMiRelease(P, int) __attribute__((weak));
int miopenCreate(P *), miopenSetStream(P, P), miopenDestroy(P);
int miopenCreateActivationDescriptor(P *), miopenDestroyActivationDescriptor(P);
int miopenSetActivationDescriptor(P, int, double, double, double);
int rocrand_create_generator(P *, int), rocrand_destroy_generator(P);
int rocrand_set_seed(P, unsigned long long), rocrand_set_stream(P, P);
int rocrand_generate_uniform(P, P, size_t),
    rocrand_generate_normal(P, P, size_t, float, float);
int miopenSetTensor(P, P, P, P);
int miopenActivationBackward(P, P, P, P, P, P, P, P, P, P, P, P);
int miopenActivationForward(P, P, P, P, P, P, P, P);
int miopenTransformTensor(P, P, P, P, P, P, P);
int miopenOpTensor(P, int, P, P, P, P, P, P, P, P, P);
int miopenCreateReduceTensorDescriptor(P *),
    miopenDestroyReduceTensorDescriptor(P);
int miopenSetReduceTensorDescriptor(P, int, int, int, int, int);
int miopenGetReductionWorkspaceSize(P, P, P, P, size_t *);
int miopenReduceTensor(P, P, P, size_t, P, size_t, P, P, P, P, P, P);
int hipStreamWaitValue32(P, P, uint32_t, unsigned, uint32_t),
    hipStreamWaitValue64(P, P, uint64_t, unsigned, uint64_t);
int hipStreamWriteValue32(P, P, uint32_t, unsigned),
    hipStreamWriteValue64(P, P, uint64_t, unsigned);
int hipMemcpy2DAsync(P, size_t, const void *, size_t, size_t, size_t, int, P);
int hipMemcpyAsync(P, const void *, size_t, int, P);
int rocblas_create_handle(P *), rocblas_destroy_handle(P),
    rocblas_set_stream(P, P);
int rocblas_gemm_strided_batched_ex(P, int, int, int, int, int, P, P, int, int,
                                    I, P, int, int, I, P, P, int, int, I, P,
                                    int, int, I, int, int, int, int, unsigned);
int miopenCreatePoolingDescriptor(P *), miopenDestroyPoolingDescriptor(P);
int miopenSet2dPoolingDescriptor(P, int, int, int, int, int, int, int);
int miopenPoolingGetWorkSpaceSizeV2(P, P, size_t *);
int miopenPoolingForward(P, P, P, P, P, P, P, P, bool, P, size_t);
int miopenPoolingBackward(P, P, P, P, P, P, P, P, P, P, P, P, P);
int miopenBatchNormalizationForwardInference(P, int, P, P, P, P, P, P, P, P, P,
                                             P, P, double);
int miopenBatchNormalizationForwardTraining(P, int, P, P, P, P, P, P, P, P, P,
                                            double, P, P, double, P, P);
int miopenBatchNormalizationBackward(P, int, P, P, P, P, P, P, P, P, P, P, P, P,
                                     P, P, double, P, P);
}
struct Resource {
  P p = nullptr;
  int (*destroy)(P) = nullptr;
  Resource() = default;
  Resource(const Resource &) = delete;
  ~Resource() {
    if (p)
      destroy(p);
  }
  void make(int (*create)(P *), int (*release)(P)) {
    destroy = release;
    RUN(create(&p));
  }
  void tensor(const Tensor &t) {
    make(cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor);
    RUN(cudnnSetTensorNdDescriptor(p, t.type, t.shape.size(), t.shape.data(),
                                   t.stride.data()));
  }
};
struct Context {
  P handle;
  cudaStream_t stream = nullptr;
  Resource mi, blas;
  P token = nullptr, borrowed = nullptr;
  ~Context() {
    if (token)
      rcdMiRelease(token, std::uncaught_exceptions() != 0);
  }
  explicit Context(P h) : handle(h) {
    REQUIRE(h);
    RUN(cudnnGetStream(static_cast<cudnnHandle_t>(h), &stream));
  }
  P miopen() {
    if (rcdMiAcquire && rcdMiRelease) {
      if (!token)
        RUN(rcdMiAcquire(handle, stream, &token, &borrowed));
      return borrowed;
    }
    if (!mi.p) {
      mi.make(miopenCreate, miopenDestroy);
      RUN(miopenSetStream(mi.p, stream));
    }
    return mi.p;
  }
  P roc() {
    if (!blas.p) {
      blas.make(rocblas_create_handle, rocblas_destroy_handle);
      RUN(rocblas_set_stream(blas.p, stream));
    }
    return blas.p;
  }
};
struct Node {
  Ref op;
  std::vector<Tensor> in;
  Tensor out;
  std::vector<Tensor> aux;
  size_t extra = 0;
  Resource a, b, c, config;
  struct Conversion {
    Resource orig, packed;
    size_t offset = 0;
  };
  std::array<Conversion, 3> conversions;
  size_t scratch = 0;
  int algorithm = 0;
  float scale = 1, scale2 = 1;
  explicit Node(Ref r, std::vector<Tensor> inputs, Tensor output)
      : op(r), in(inputs), out(output) {}
  void prepare(Context &ctx);
  void run(Context &ctx, const Bindings &data, P workspace) const;
};
static bool convolution(Kind k) {
  return k == D(OPERATION_CONVOLUTION_FORWARD) ||
         k == D(OPERATION_CONVOLUTION_BACKWARD_DATA) ||
         k == D(OPERATION_CONVOLUTION_BACKWARD_FILTER);
}
static std::unique_ptr<Node> node(Ref op) {
  std::vector<Tensor> inputs;
  Name output;
  auto add = [&](Name a) { inputs.emplace_back(*op->child(a)); };
  switch (op->kind) {
  case D(OPERATION_BN_FINALIZE_STATISTICS):
    add(A(OPERATION_BN_FINALIZE_SCALE_DESC));
    add(A(OPERATION_BN_FINALIZE_BIAS_DESC));
    add(A(OPERATION_BN_FINALIZE_EPSILON_DESC));
    if (op->mode(A(OPERATION_BN_FINALIZE_STATS_MODE)) == 0) {
      add(A(OPERATION_BN_FINALIZE_Y_SUM_DESC));
      add(A(OPERATION_BN_FINALIZE_Y_SQ_SUM_DESC));
      add(A(OPERATION_BN_FINALIZE_ACCUM_COUNT_DESC));
      if (op->has(A(OPERATION_BN_FINALIZE_EXP_AVERATE_FACTOR_DESC))) {
        add(A(OPERATION_BN_FINALIZE_EXP_AVERATE_FACTOR_DESC));
        add(A(OPERATION_BN_FINALIZE_PREV_RUNNING_MEAN_DESC));
        add(A(OPERATION_BN_FINALIZE_PREV_RUNNING_VAR_DESC));
      }
    } else {
      add(A(OPERATION_BN_FINALIZE_PREV_RUNNING_MEAN_DESC));
      add(A(OPERATION_BN_FINALIZE_PREV_RUNNING_VAR_DESC));
    }
    output = A(OPERATION_BN_FINALIZE_EQ_SCALE_DESC);
    break;
  case D(OPERATION_BN_BWD_WEIGHTS):
    add(A(OPERATION_BN_BWD_WEIGHTS_X_DESC));
    add(A(OPERATION_BN_BWD_WEIGHTS_DY_DESC));
    add(A(OPERATION_BN_BWD_WEIGHTS_MEAN_DESC));
    add(A(OPERATION_BN_BWD_WEIGHTS_INVSTD_DESC));
    add(A(OPERATION_BN_BWD_WEIGHTS_BN_SCALE_DESC));
    output = A(OPERATION_BN_BWD_WEIGHTS_DBN_SCALE_DESC);
    break;
  case D(OPERATION_SIGNAL):
    add(A(OPERATION_SIGNAL_XDESC));
    add(A(OPERATION_SIGNAL_FLAGDESC));
    output = A(OPERATION_SIGNAL_YDESC);
    break;
  case D(OPERATION_RNG):
    output = A(OPERATION_RNG_YDESC);
    break;
  case D(OPERATION_RESAMPLE_FWD):
    add(A(OPERATION_RESAMPLE_FWD_XDESC));
    output = A(OPERATION_RESAMPLE_FWD_YDESC);
    break;
  case D(OPERATION_RESAMPLE_BWD):
    add(A(OPERATION_RESAMPLE_BWD_XDESC));
    add(A(OPERATION_RESAMPLE_BWD_YDESC));
    add(A(OPERATION_RESAMPLE_BWD_DYDESC));
    output = A(OPERATION_RESAMPLE_BWD_DXDESC);
    break;
  case D(OPERATION_GEN_STATS):
    add(A(OPERATION_GENSTATS_XDESC));
    output = A(OPERATION_GENSTATS_SUMDESC);
    break;
  case D(OPERATION_NORM_FORWARD):
    if (op->mode(A(OPERATION_NORM_FWD_PHASE)) == CUDNN_NORM_FWD_INFERENCE)
      SUPPORT(!op->has(A(OPERATION_NORM_FWD_MEAN_DESC)) &&
              !op->has(A(OPERATION_NORM_FWD_INV_VARIANCE_DESC)));
    else
      SUPPORT(!op->has(A(OPERATION_NORM_FWD_INPUT_RUNNING_MEAN_DESC)) &&
              !op->has(A(OPERATION_NORM_FWD_INPUT_RUNNING_VAR_DESC)));
    add(A(OPERATION_NORM_FWD_XDESC));
    add(A(OPERATION_NORM_FWD_SCALE_DESC));
    add(A(OPERATION_NORM_FWD_BIAS_DESC));
    if (op->mode(A(OPERATION_NORM_FWD_PHASE)) == CUDNN_NORM_FWD_INFERENCE) {
      add(A(OPERATION_NORM_FWD_INPUT_RUNNING_MEAN_DESC));
      add(A(OPERATION_NORM_FWD_INPUT_RUNNING_VAR_DESC));
    }
    add(A(OPERATION_NORM_FWD_EPSILON_DESC));
    output = A(OPERATION_NORM_FWD_YDESC);
    break;
  case D(OPERATION_NORM_BACKWARD):
    add(A(OPERATION_NORM_BWD_XDESC));
    add(A(OPERATION_NORM_BWD_SCALE_DESC));
    add(A(OPERATION_NORM_BWD_DYDESC));
    add(A(OPERATION_NORM_BWD_MEAN_DESC));
    add(A(OPERATION_NORM_BWD_INV_VARIANCE_DESC));
    add(A(OPERATION_NORM_BWD_EPSILON_DESC));
    output = A(OPERATION_NORM_BWD_DXDESC);
    break;
  case D(OPERATION_CONVOLUTION_FORWARD):
    add(A(OPERATION_CONVOLUTION_FORWARD_X));
    add(A(OPERATION_CONVOLUTION_FORWARD_W));
    output = A(OPERATION_CONVOLUTION_FORWARD_Y);
    break;
  case D(OPERATION_CONVOLUTION_BACKWARD_DATA):
    add(A(OPERATION_CONVOLUTION_BWD_DATA_W));
    add(A(OPERATION_CONVOLUTION_BWD_DATA_DY));
    output = A(OPERATION_CONVOLUTION_BWD_DATA_DX);
    break;
  case D(OPERATION_CONVOLUTION_BACKWARD_FILTER):
    add(A(OPERATION_CONVOLUTION_BWD_FILTER_X));
    add(A(OPERATION_CONVOLUTION_BWD_FILTER_DY));
    output = A(OPERATION_CONVOLUTION_BWD_FILTER_DW);
    break;
  case D(OPERATION_POINTWISE):
    REQUIRE(op->child(A(OPERATION_POINTWISE_PW_DESCRIPTOR))->kind ==
            D(POINTWISE));
    if (op->has(A(OPERATION_POINTWISE_DYDESC)))
      REQUIRE(!op->has(A(OPERATION_POINTWISE_YDESC)) &&
              !op->has(A(OPERATION_POINTWISE_BDESC)));
    else
      REQUIRE(!op->has(A(OPERATION_POINTWISE_DXDESC)));
    add(A(OPERATION_POINTWISE_XDESC));
    if (op->has(A(OPERATION_POINTWISE_BDESC)))
      add(A(OPERATION_POINTWISE_BDESC));
    if(op->has(A(OPERATION_POINTWISE_TDESC))) add(A(OPERATION_POINTWISE_TDESC));
    if (op->has(A(OPERATION_POINTWISE_DYDESC))) {
      add(A(OPERATION_POINTWISE_DYDESC));
      output = A(OPERATION_POINTWISE_DXDESC);
    } else
      output = A(OPERATION_POINTWISE_YDESC);
    break;
  case D(OPERATION_MATMUL):
    add(A(OPERATION_MATMUL_ADESC));
    add(A(OPERATION_MATMUL_BDESC));
    output = A(OPERATION_MATMUL_CDESC);
    break;
  case D(OPERATION_REDUCTION):
    add(A(OPERATION_REDUCTION_XDESC));
    output = A(OPERATION_REDUCTION_YDESC);
    break;
  case D(OPERATION_RESHAPE):
    add(A(OPERATION_RESHAPE_XDESC));
    output = A(OPERATION_RESHAPE_YDESC);
    break;
  case D(OPERATION_CONCAT):
    for (auto &s : op->at(A(OPERATION_CONCAT_INPUT_DESCS)).refs)
      inputs.emplace_back(*s);
    output = A(OPERATION_CONCAT_OUTPUT_DESC);
    break;
  default:
    throw Failure{NO, "operation kind"};
  }
  auto result = std::make_unique<Node>(op, inputs, Tensor(*op->child(output)));
  auto aux = [&](Name a) { result->aux.emplace_back(*op->child(a)); };
  if (op->kind == D(OPERATION_BN_FINALIZE_STATISTICS)) {
    aux(A(OPERATION_BN_FINALIZE_EQ_BIAS_DESC));
    if (op->mode(A(OPERATION_BN_FINALIZE_STATS_MODE)) == 0) {
      aux(A(OPERATION_BN_FINALIZE_SAVED_MEAN_DESC));
      aux(A(OPERATION_BN_FINALIZE_SAVED_INV_STD_DESC));
      if (op->has(A(OPERATION_BN_FINALIZE_EXP_AVERATE_FACTOR_DESC))) {
        aux(A(OPERATION_BN_FINALIZE_UPDATED_RUNNING_MEAN_DESC));
        aux(A(OPERATION_BN_FINALIZE_UPDATED_RUNNING_VAR_DESC));
      } else
        SUPPORT(!op->has(A(OPERATION_BN_FINALIZE_UPDATED_RUNNING_MEAN_DESC)) &&
                !op->has(A(OPERATION_BN_FINALIZE_UPDATED_RUNNING_VAR_DESC)));
    }
  }
  if (op->kind == D(OPERATION_BN_BWD_WEIGHTS)) {
    aux(A(OPERATION_BN_BWD_WEIGHTS_DBN_BIAS_DESC));
    aux(A(OPERATION_BN_BWD_WEIGHTS_EQ_DY_SCALE_DESC));
    aux(A(OPERATION_BN_BWD_WEIGHTS_EQ_X_SCALE_DESC));
    aux(A(OPERATION_BN_BWD_WEIGHTS_EQ_BIAS));
  }
  if (op->kind == D(OPERATION_GEN_STATS))
    aux(A(OPERATION_GENSTATS_SQSUMDESC));
  if (op->kind == D(OPERATION_NORM_FORWARD) &&
      op->mode(A(OPERATION_NORM_FWD_PHASE)) == CUDNN_NORM_FWD_TRAINING) {
    aux(A(OPERATION_NORM_FWD_MEAN_DESC));
    aux(A(OPERATION_NORM_FWD_INV_VARIANCE_DESC));
  }
  if (op->kind == D(OPERATION_NORM_BACKWARD)) {
    aux(A(OPERATION_NORM_BWD_DSCALE_DESC));
    aux(A(OPERATION_NORM_BWD_DBIAS_DESC));
  }
  return result;
}
static int product(const std::vector<int> &s, size_t first, size_t end) {
  int n = 1;
  for (size_t i = first; i < end; i++)
    n *= s[i];
  return n;
}
void Node::prepare(Context &ctx) {
  auto k = op->kind;
  if (k == D(OPERATION_SIGNAL)) {
    auto &flag = in[1];
    auto &x = in[0];
    REQUIRE(!flag.byValue && !flag.temp &&
            ((flag.type == 4 && flag.bytes == 4) ||
             (flag.type == 10 && flag.bytes == 8)));
    REQUIRE(!x.byValue && !out.byValue && x.shape == out.shape &&
            x.type == out.type && x.dense() && out.dense());
    REQUIRE(op->has(A(OPERATION_SIGNAL_VALUE)));
    algorithm = op->mode(A(OPERATION_SIGNAL_MODE));
    SUPPORT(algorithm == 0 || algorithm == 1);
    return;
  }
  SUPPORT(out.type == 0 || out.type == 2 || out.type == 9);
  if (k == D(OPERATION_RNG)) {
    SUPPORT(out.dense() && !out.byValue && out.type == 0);
    auto spec = op->child(A(OPERATION_RNG_DESC));
    REQUIRE(spec->kind == D(RNG) && op->has(A(OPERATION_RNG_SEED)));
    algorithm = spec->mode(A(RNG_DISTRIBUTION));
    if (algorithm == CUDNN_RNG_DISTRIBUTION_UNIFORM) {
      SUPPORT(spec->scalar(A(RNG_UNIFORM_DIST_MINIMUM), 0) == 0 &&
              spec->scalar(A(RNG_UNIFORM_DIST_MAXIMUM), 1) == 1);
    } else {
      SUPPORT(algorithm == CUDNN_RNG_DISTRIBUTION_NORMAL && out.bytes % 8 == 0);
      scale = spec->scalar(A(RNG_NORMAL_DIST_MEAN), 0);
      scale2 = spec->scalar(A(RNG_NORMAL_DIST_STANDARD_DEVIATION), 1);
      REQUIRE(scale2 > 0 && std::isfinite(scale) && std::isfinite(scale2));
    }
    return;
  }
  const Tensor &x = in.front();
  SUPPORT(!out.byValue && (out.dense() || (convolution(k) && out.nhwc())));
  auto channel = [&](const Tensor &t) {
    REQUIRE(t.type == 0 && !t.byValue && t.dense() &&
            t.shape == std::vector<int>({1, x.shape[1], 1, 1}));
  };
  if (k == D(OPERATION_BN_FINALIZE_STATISTICS) ||
      k == D(OPERATION_BN_BWD_WEIGHTS)) {
    bool back = k == D(OPERATION_BN_BWD_WEIGHTS);
    SUPPORT(op->mode(back ? A(OPERATION_BN_BWD_WEIGHTS_MATH_PREC)
                          : A(OPERATION_BN_FINALIZE_MATH_PREC)) == 0);
    REQUIRE(x.shape.size() == 4);
    channel(out);
    for (auto &t : aux)
      channel(t);
    a.tensor(out);
    extra = (out.bytes + 255) & ~size_t(255);
    scratch = extra * 6;
    if (back) {
      REQUIRE(x.type == 0 && in[1].type == 0 && !x.byValue && !in[1].byValue &&
              x.dense() && in[1].dense() && in[1].shape == x.shape);
      b.tensor(x);
      scratch += x.bytes;
      for (size_t i = 2; i < in.size(); i++)
        channel(in[i]);
    } else {
      algorithm = op->mode(A(OPERATION_BN_FINALIZE_STATS_MODE));
      REQUIRE(algorithm == 0 || algorithm == 1);
      for (size_t i = 0; i < in.size(); i++) {
        if (i == 2 || i == 5 || i == 6)
          REQUIRE(in[i].byValue && in[i].bytes == 8 &&
                  in[i].type == (i == 5 ? 10 : 1));
        else
          channel(in[i]);
      }
      config.make(miopenCreateActivationDescriptor,
                  miopenDestroyActivationDescriptor);
      // MIOpen POWER evaluates (alpha + beta*x)^gamma.
      RUN(miopenSetActivationDescriptor(config.p, 6, 0, 1, -0.5));
    }
    return;
  }
  if (k == D(OPERATION_NORM_FORWARD) || k == D(OPERATION_NORM_BACKWARD)) {
    bool back = k == D(OPERATION_NORM_BACKWARD);
    SUPPORT(op->mode(back ? A(OPERATION_NORM_BWD_MODE)
                          : A(OPERATION_NORM_FWD_MODE)) == CUDNN_BATCH_NORM);
    if (!back)
      REQUIRE(op->mode(A(OPERATION_NORM_FWD_PHASE)) == 0 ||
              op->mode(A(OPERATION_NORM_FWD_PHASE)) == 1);
    REQUIRE(x.shape.size() == 4 && x.shape == out.shape && x.dense() &&
            x.type == 0 && out.type == 0 && !x.byValue);
    REQUIRE(in.back().byValue && in.back().bytes == 8 && in.back().type == 1);
    for (size_t i = 1; i + 1 < in.size(); i++) {
      if (back && i == 2)
        REQUIRE(in[i].shape == x.shape && in[i].type == 0 && !in[i].byValue &&
                in[i].dense());
      else
        channel(in[i]);
    }
    for (auto &t : aux)
      channel(t);
    a.tensor(x);
    b.tensor(in[1]);
    c.tensor(out);
    return;
  }
  for (const auto &t : in)
    SUPPORT(!t.byValue && (t.dense() || (convolution(k) && t.nhwc())) &&
            t.type == out.type);
  if (k == D(OPERATION_GEN_STATS)) {
    SUPPORT(x.shape.size() == 4 && op->mode(A(OPERATION_GENSTATS_MODE)) == 0 &&
            op->mode(A(OPERATION_GENSTATS_MATH_PREC)) == 0);
    channel(out);
    channel(aux.at(0));
    a.tensor(x);
    c.tensor(out);
    config.make(miopenCreateReduceTensorDescriptor,
                miopenDestroyReduceTensorDescriptor);
    RUN(miopenSetReduceTensorDescriptor(config.p, 0, 1, 0, 0, 0));
    RUN(miopenGetReductionWorkspaceSize(ctx.miopen(), config.p, a.p, c.p,
                                        &scratch));
    extra = (scratch + 255) & ~size_t(255);
    scratch = extra + x.bytes;
    return;
  }
  if (k == D(OPERATION_RESAMPLE_FWD) || k == D(OPERATION_RESAMPLE_BWD)) {
    bool back = k == D(OPERATION_RESAMPLE_BWD);
    auto spec = op->child(back ? A(OPERATION_RESAMPLE_BWD_DESC)
                               : A(OPERATION_RESAMPLE_FWD_DESC));
    const Tensor &y = back ? in[1] : out;
    REQUIRE(x.shape.size() == 4 && y.shape.size() == 4 &&
            x.shape[0] == y.shape[0] && x.shape[1] == y.shape[1]);
    if (back)
      REQUIRE(in[2].shape == y.shape && out.shape == x.shape);
    auto val = [&](Name key, int i) {
      auto &z = spec->at(key);
      I v = z.type == T(FRACTION) ? z.get<I>(2 * i) : z.get<I>(i);
      if (z.type == T(FRACTION))
        SUPPORT(z.get<I>(2 * i + 1) == 1);
      REQUIRE(v >= 0 && v <= INT_MAX);
      return int(v);
    };
    int mode = spec->mode(A(RESAMPLE_MODE));
    SUPPORT((mode == 2 || mode == 3 || mode == 4) &&
            spec->mode(A(RESAMPLE_COMP_TYPE)) == 0 &&
            spec->num(A(RESAMPLE_SPATIAL_DIMS)) == 2);
    int win[2], pad[2], step[2];
    for (int i = 0; i < 2; i++) {
      win[i] = val(A(RESAMPLE_WINDOW_DIMS), i);
      pad[i] = val(A(RESAMPLE_PRE_PADDINGS), i);
      step[i] = val(A(RESAMPLE_STRIDES), i);
      SUPPORT(pad[i] == val(A(RESAMPLE_POST_PADDINGS), i) && win[i] > 0 &&
              step[i] > 0 && pad[i] < win[i]);
      I extent = x.shape[i + 2] + 2L * pad[i] - win[i];
      REQUIRE(extent >= 0 && extent / step[i] + 1 == y.shape[i + 2]);
      if (pad[i])
        SUPPORT(spec->mode(A(RESAMPLE_PADDING_MODE)) == (mode == 3 ? 1 : 0));
    }
    a.tensor(x);
    c.tensor(y);
    config.make(miopenCreatePoolingDescriptor, miopenDestroyPoolingDescriptor);
    RUN(miopenSet2dPoolingDescriptor(config.p,
                                     mode == 3   ? 0
                                     : mode == 2 ? 2
                                                 : 1,
                                     win[0], win[1], pad[0], pad[1], step[0],
                                     step[1]));
    if (back && mode == 3) {
      RUN(miopenPoolingGetWorkSpaceSizeV2(config.p, c.p, &extra));
      scratch = ((extra + 255) & ~size_t(255)) + y.bytes;
    }
    return;
  }

  if (convolution(k)) {
    bool dx = k == D(OPERATION_CONVOLUTION_BACKWARD_DATA),
         dw = k == D(OPERATION_CONVOLUTION_BACKWARD_FILTER);
    const auto &src = dx ? out : x,
               &filter = dw   ? out
                         : dx ? x
                              : in[1],
               &dest = dx || dw ? in[1] : out;
    auto spec = op->child(dx   ? A(OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC)
                          : dw ? A(OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC)
                               : A(OPERATION_CONVOLUTION_FORWARD_CONV_DESC));
    SUPPORT(spec->mode(A(CONVOLUTION_COMP_TYPE)) == 0 &&
            spec->mode(A(CONVOLUTION_CONV_MODE)) == 1);
    REQUIRE(src.shape.size() == 4 && filter.shape.size() == 4 &&
            dest.shape.size() == 4);
    REQUIRE(src.shape[0] == dest.shape[0] &&
            src.shape[1] % filter.shape[1] == 0 &&
            dest.shape[1] == filter.shape[0]);
    int groups = src.shape[1] / filter.shape[1];
    REQUIRE(filter.shape[0] % groups == 0);
    int pad[2], stride[2], dilation[2];
    for (int i = 0; i < 2; i++) {
      I p = spec->at(A(CONVOLUTION_PRE_PADDINGS)).get<I>(i);
      I s = spec->at(A(CONVOLUTION_FILTER_STRIDES)).get<I>(i);
      I d = spec->at(A(CONVOLUTION_DILATIONS)).get<I>(i);
      SUPPORT(p == spec->at(A(CONVOLUTION_POST_PADDINGS)).get<I>(i));
      REQUIRE(p >= 0 && p <= INT_MAX && s > 0 && s <= INT_MAX && d > 0 &&
              d <= INT_MAX);
      I num = src.shape[i + 2] + 2 * p - d * (filter.shape[i + 2] - 1) - 1;
      REQUIRE(num >= 0 && num / s + 1 == dest.shape[i + 2]);
      pad[i] = p;
      stride[i] = s;
      dilation[i] = d;
    }
    Resource &f = dx ? a : dw ? c : b;
    f.make(cudnnCreateFilterDescriptor, cudnnDestroyFilterDescriptor);
    RUN(cudnnSetFilterNdDescriptor(f.p, filter.type, 0, 4,
                                   filter.shape.data()));
    (dx ? c : a).tensor(src.packed());
    (dx || dw ? b : c).tensor(dest.packed());
    config.make(cudnnCreateConvolutionDescriptor,
                cudnnDestroyConvolutionDescriptor);
    RUN(cudnnSetConvolutionNdDescriptor(config.p, 2, pad, stride, dilation, 1,
                                        0));
    RUN(cudnnSetConvolutionGroupCount(config.p, groups));
    auto query = dx   ? cudnnGetConvolutionBackwardDataAlgorithm_v7
                 : dw ? cudnnGetConvolutionBackwardFilterAlgorithm_v7
                      : cudnnGetConvolutionForwardAlgorithm_v7;
    Perf options[8] = {};
    int count = 0;
    RUN(query(ctx.handle, a.p, b.p, config.p, c.p, 8, &count, options));
    algorithm = dx || dw ? 0 : 2;
    for (int i = 0; i < count && i < 8; i++)
      if (!options[i].status && options[i].algo == algorithm) {
        scratch = options[i].memory;
        for (int j = 0; j < 3; j++) {
          const auto &t = j == 2 ? out : in[j];
          if (t.dense())
            continue;
          auto &cv = conversions[j];
          cv.orig.tensor(t);
          cv.packed.tensor(t.packed());
          REQUIRE(scratch <= size_t(INT64_MAX) - 255 - t.bytes);
          cv.offset = (scratch + 255) & ~size_t(255);
          scratch = cv.offset + t.bytes;
        }
        return;
      }
    throw Failure{NO, "no compatible convolution solution"};
  }
  if (k == D(OPERATION_RESHAPE)) {
    REQUIRE(x.bytes == out.bytes);
    return;
  }
  if (k == D(OPERATION_CONCAT)) {
    I axis = op->num(A(OPERATION_CONCAT_AXIS), -1);
    REQUIRE(axis >= 0 && size_t(axis) < out.shape.size());
    I sum = 0;
    for (auto &t : in) {
      REQUIRE(t.shape.size() == out.shape.size());
      for (size_t j = 0; j < t.shape.size(); j++)
        if (j != size_t(axis))
          REQUIRE(t.shape[j] == out.shape[j]);
      sum += t.shape[axis];
    }
    REQUIRE(sum == out.shape[axis]);
    return;
  }
  if (k == D(OPERATION_MATMUL)) {
    const auto &s = x.shape, &t = in[1].shape, &u = out.shape;
    size_t n = s.size();
    SUPPORT(op->child(A(OPERATION_MATMUL_DESC))->mode(A(MATMUL_COMP_TYPE)) ==
            0);
    REQUIRE(n >= 2 && t.size() == n && u.size() == n && s[n - 1] == t[n - 2] &&
            s[n - 2] == u[n - 2] && t[n - 1] == u[n - 1]);
    for (size_t i = 0; i < n - 2; i++)
      SUPPORT(s[i] == t[i] && s[i] == u[i]);
    return;
  }
  REQUIRE(x.shape.size() == out.shape.size());
  a.tensor(x);
  c.tensor(out);
  if (k == D(OPERATION_REDUCTION)) {
    auto spec = op->child(A(OPERATION_REDUCTION_DESC));
    algorithm = spec->mode(A(REDUCTION_OPERATOR));
    SUPPORT(algorithm >= 0 && algorithm <= 7 &&
            spec->mode(A(REDUCTION_COMP_TYPE)) == 0);
    for (size_t i = 0; i < x.shape.size(); i++)
      REQUIRE(out.shape[i] == x.shape[i] || out.shape[i] == 1);
    config.make(miopenCreateReduceTensorDescriptor,
                miopenDestroyReduceTensorDescriptor);
    RUN(miopenSetReduceTensorDescriptor(config.p, algorithm, 1, 0, 0, 0));
    RUN(miopenGetReductionWorkspaceSize(ctx.miopen(), config.p, a.p, c.p,
                                        &scratch));
    return;
  }
  auto spec = op->child(A(OPERATION_POINTWISE_PW_DESCRIPTOR));
  algorithm = spec->mode(A(POINTWISE_MODE));
  REQUIRE(x.shape == out.shape);
  SUPPORT(!spec->has(A(POINTWISE_MATH_PREC)) ||
          spec->mode(A(POINTWISE_MATH_PREC)) == 0);
  scale = op->scalar(A(OPERATION_POINTWISE_ALPHA1), 1);
  scale2 = op->scalar(A(OPERATION_POINTWISE_ALPHA2), 1);
  if (algorithm >= 0 && algorithm <= 3) {
    REQUIRE(!op->has(A(OPERATION_POINTWISE_DYDESC)));
    REQUIRE(in.size() == 2 && in[1].shape.size() == x.shape.size());
    for (size_t i = 0; i < x.shape.size(); i++)
      REQUIRE(in[1].shape[i] == 1 || in[1].shape[i] == x.shape[i]);
    b.tensor(in[1]);
    return;
  }
  if (algorithm >= 200 && algorithm <= 203) {
    REQUIRE(in.size() == 2 && op->has(A(OPERATION_POINTWISE_DYDESC)) &&
            in[1].shape == out.shape);
    scratch = out.bytes;
    algorithm -= 100;
  } else
    REQUIRE(in.size() == 1);
  SUPPORT(scale == 1 && scale2 == 1);
  if (algorithm == CUDNN_POINTWISE_IDENTITY)
    return;
  int mode;
  switch (algorithm) {
  case CUDNN_POINTWISE_RELU_FWD:
    SUPPORT(spec->scalar(A(POINTWISE_RELU_LOWER_CLIP), 0) == 0 &&
            spec->scalar(A(POINTWISE_RELU_LOWER_CLIP_SLOPE), 0) == 0 &&
            spec->scalar(A(POINTWISE_RELU_UPPER_CLIP), 1e40) >= 3.4e38);
    mode = 3;
    break;
  case CUDNN_POINTWISE_ABS:
    mode = 5;
    break;
  case CUDNN_POINTWISE_ELU_FWD:
    mode = 9;
    break;
  case CUDNN_POINTWISE_TANH_FWD:
    mode = 2;
    break;
  case CUDNN_POINTWISE_SIGMOID_FWD:
    mode = 1;
    break;
  default:
    throw Failure{NO, "pointwise mode"};
  }
  config.make(miopenCreateActivationDescriptor,
              miopenDestroyActivationDescriptor);
  RUN(miopenSetActivationDescriptor(
      config.p, mode,
      mode == 9   ? spec->scalar(A(POINTWISE_ELU_ALPHA), 1)
      : mode == 2 ? 1
                  : 0,
      mode == 2 ? 1 : 0, 0));
}
void Node::run(Context &ctx, const Bindings &data, P workspace) const {
  if (op->kind == D(OPERATION_RNG)) {
    Resource rng;
    rng.destroy = rocrand_destroy_generator;
    RUN(rocrand_create_generator(&rng.p, 404)); // rocRAND Philox4x32-10
    RUN(rocrand_set_stream(rng.p, ctx.stream));
    RUN(rocrand_set_seed(rng.p, op->num(A(OPERATION_RNG_SEED))));
    if (algorithm == CUDNN_RNG_DISTRIBUTION_UNIFORM)
      RUN(rocrand_generate_uniform(rng.p, data.at(out.uid), out.bytes / 4));
    else
      RUN(rocrand_generate_normal(rng.p, data.at(out.uid), out.bytes / 4, scale,
                                  scale2));
    return;
  }
  P x = data.at(in[0].uid), y = data.at(out.uid),
    w = in.size() > 1 ? data.at(in[1].uid) : nullptr;
  float one = 1, zero = 0, s1 = scale, s2 = scale2;
  auto k = op->kind;
  if (k == D(OPERATION_BN_FINALIZE_STATISTICS) ||
      k == D(OPERATION_BN_BWD_WEIGHTS)) {
    auto src = [&](size_t j) { return data.at(in.at(j).uid); };
    auto dst = [&](size_t j) { return data.at(aux.at(j).uid); };
    auto tmp = [&](size_t j) -> P { return (char *)workspace + j * extra; };
    P m = ctx.miopen();
    auto elt = [&](int mode, P u, P v, P z, float left = 1, float right = 1) {
      RUN(miopenOpTensor(m, mode, &left, a.p, u, &right, a.p, v, &zero, a.p,
                         z));
    };
    if (k == D(OPERATION_BN_BWD_WEIGHTS)) {
      // MIOpen computes dScale and dBias from saved stats. Build the
      // coefficients for dx = dy * eqDy + x * eqX + eqBias.
      P mean = src(2), inv = src(3), gamma = src(4);
      RUN(miopenBatchNormalizationBackward(m, 1, &one, &zero, &one, &zero, b.p,
                                           x, b.p, w, b.p, tmp(6), a.p, gamma,
                                           y, dst(0), 1e-5, mean, inv));
      float factor = -float(in[0].shape[1]) / product(in[0].shape, 0, 4);
      elt(1, gamma, inv, dst(1));
      elt(1, dst(1), inv, tmp(0));
      elt(1, tmp(0), y, dst(2), factor);
      elt(1, dst(1), dst(0), tmp(1));
      elt(1, dst(2), mean, tmp(2));
      elt(0, tmp(1), tmp(2), dst(3), factor, -1);
    } else {
      double eps;
      memcpy(&eps, src(2), 8);
      REQUIRE(eps > 0 && std::isfinite(eps));
      float epsilon = eps;
      P mean = src(3), var = src(4), inv = tmp(5);
      if (algorithm == 0) {
        I count;
        memcpy(&count, src(5), 8);
        REQUIRE(count > 0);
        mean = dst(1);
        inv = dst(2);
        var = tmp(1);
        elt(0, src(3), src(3), mean, 1.f / count, 0);
        elt(1, mean, mean, tmp(0));
        elt(0, src(4), tmp(0), var, 1.f / count, -1);
        if (in.size() == 9) {
          double rate;
          memcpy(&rate, src(6), 8);
          REQUIRE(count > 1 && rate >= 0 && rate <= 1);
          elt(0, src(7), mean, dst(3), 1 - rate, rate);
          elt(0, src(8), var, dst(4), 1 - rate, rate * count / (count - 1));
        }
      }
      RUN(miopenSetTensor(m, a.p, tmp(2), &epsilon));
      elt(0, var, tmp(2), tmp(3));
      RUN(miopenActivationForward(m, config.p, &one, a.p, tmp(3), &zero, a.p,
                                  inv));
      elt(1, x, inv, y);
      elt(1, y, mean, tmp(4));
      elt(0, w, tmp(4), dst(0), 1, -1);
    }
  } else if (k == D(OPERATION_SIGNAL)) {
    I val = op->num(A(OPERATION_SIGNAL_VALUE));
    bool narrow = in[1].type == 4;
    if (algorithm == CUDNN_SIGNAL_WAIT) {
      if (narrow)
        RUN(hipStreamWaitValue32(ctx.stream, w, val, 1, UINT32_MAX));
      else
        RUN(hipStreamWaitValue64(ctx.stream, w, val, 1, UINT64_MAX));
    }
    if (x != y)
      RUN(hipMemcpyAsync(y, x, out.bytes, 3, ctx.stream));
    if (algorithm == CUDNN_SIGNAL_SET) {
      if (narrow)
        RUN(hipStreamWriteValue32(ctx.stream, w, val, 0));
      else
        RUN(hipStreamWriteValue64(ctx.stream, w, val, 0));
    }
  } else if (k == D(OPERATION_NORM_FORWARD) ||
             k == D(OPERATION_NORM_BACKWARD)) {
    auto value = [&](int i) { return data.at(in.at(i).uid); };
    auto dest = [&](int i) { return data.at(aux.at(i).uid); };
    double epsilon;
    memcpy(&epsilon, data.at(in.back().uid), 8);
    REQUIRE(epsilon > 0 && std::isfinite(epsilon));
    if (k == D(OPERATION_NORM_BACKWARD)) {
      RUN(miopenBatchNormalizationBackward(
          ctx.miopen(), 1, &one, &zero, &one, &zero, a.p, x, a.p, value(2), c.p,
          y, b.p, w, dest(0), dest(1), epsilon, value(3), value(4)));
    } else if (aux.empty()) {
      RUN(miopenBatchNormalizationForwardInference(
          ctx.miopen(), 1, &one, &zero, a.p, x, c.p, y, b.p, w, value(2),
          value(3), value(4), epsilon));
    } else {
      RUN(miopenBatchNormalizationForwardTraining(
          ctx.miopen(), 1, &one, &zero, a.p, x, c.p, y, b.p, w, value(2), 0,
          nullptr, nullptr, epsilon, dest(0), dest(1)));
    }
  } else if (k == D(OPERATION_GEN_STATS)) {
    P square = (char *)workspace + extra;
    RUN(miopenOpTensor(ctx.miopen(), 1, &one, a.p, x, &one, a.p, x, &zero, a.p,
                       square));
    RUN(miopenReduceTensor(ctx.miopen(), config.p, nullptr, 0, workspace, extra,
                           &one, a.p, x, &zero, c.p, y));
    RUN(miopenReduceTensor(ctx.miopen(), config.p, nullptr, 0, workspace, extra,
                           &one, a.p, square, &zero, c.p, data.at(aux[0].uid)));
  } else if (k == D(OPERATION_RESAMPLE_FWD)) {
    RUN(miopenPoolingForward(ctx.miopen(), config.p, &one, a.p, x, &zero, c.p,
                             y, false, nullptr, 0));
  } else if (k == D(OPERATION_RESAMPLE_BWD)) {
    if (scratch) {
      P tmp = (char *)workspace + ((extra + 255) & ~size_t(255));
      RUN(miopenPoolingForward(ctx.miopen(), config.p, &one, a.p, x, &zero, c.p,
                               tmp, true, workspace, extra));
    }
    RUN(miopenPoolingBackward(ctx.miopen(), config.p, &one, c.p, w, c.p,
                              data.at(in[2].uid), a.p, x, &zero, a.p, y,
                              extra ? workspace : nullptr));
  } else if (convolution(k)) {
    auto execute = k == D(OPERATION_CONVOLUTION_FORWARD)
                       ? cudnnConvolutionForward
                   : k == D(OPERATION_CONVOLUTION_BACKWARD_DATA)
                       ? cudnnConvolutionBackwardData
                       : cudnnConvolutionBackwardFilter;
    auto convert = [&](const Conversion &cv, const Tensor &t, P src, P dst,
                       bool toPacked) {
      if (t.type != CUDNN_DATA_BFLOAT16) {
        RUN(miopenTransformTensor(
            ctx.miopen(), &one, toPacked ? cv.orig.p : cv.packed.p, src, &zero,
            toPacked ? cv.packed.p : cv.orig.p, dst));
        return;
      }
      // MIOpen 3.5.1 lacks the BF16 transform kernel. A pitched HIP
      // copy preserves the original 16 bits, including NaN payloads.
      size_t channels = t.shape[1], pixels = t.shape[2] * t.shape[3];
      for (int batch = 0; batch < t.shape[0]; batch++)
        for (size_t ch = 0; ch < channels; ch++) {
          size_t start = batch * channels * pixels;
          size_t nhwc = 2 * (start + ch), nchw = 2 * (start + ch * pixels);
          RUN(hipMemcpy2DAsync((char *)dst + (toPacked ? nchw : nhwc),
                               toPacked ? 2 : channels * 2,
                               (char *)src + (toPacked ? nhwc : nchw),
                               toPacked ? channels * 2 : 2, 2, pixels, 3,
                               ctx.stream));
        }
    };
    P bindings[3] = {x, w, y};
    size_t convBytes = scratch;
    for (int j = 0; j < 3; j++) {
      auto &cv = conversions[j];
      if (!cv.orig.p)
        continue;
      convBytes = std::min(convBytes, cv.offset);
      bindings[j] = (char *)workspace + cv.offset;
      if (j != 2)
        convert(cv, in[j], j ? w : x, bindings[j], true);
    }
    RUN(execute(ctx.handle, &one, a.p, bindings[0], b.p, bindings[1], config.p,
                algorithm, workspace, convBytes, &zero, c.p, bindings[2]));
    auto &cv = conversions[2];
    if (cv.orig.p)
      convert(cv, out, bindings[2], y, false);
  } else if (k == D(OPERATION_CONCAT)) {
    size_t axis = op->num(A(OPERATION_CONCAT_AXIS)),
           rows = product(out.shape, 0, axis), offset = 0;
    for (auto &t : in) {
      size_t chunk = t.bytes / rows;
      for (size_t r = 0; r < rows; r++)
        RUN(hipMemcpyAsync((char *)y + r * (out.bytes / rows) + offset,
                           (char *)data.at(t.uid) + r * chunk, chunk, 3,
                           ctx.stream));
      offset += chunk;
    }
  } else if (k == D(OPERATION_RESHAPE) ||
             (k == D(OPERATION_POINTWISE) &&
              algorithm == CUDNN_POINTWISE_IDENTITY)) {
    if (x != y)
      RUN(hipMemcpyAsync(y, x, out.bytes, 3, ctx.stream));
  } else if (k == D(OPERATION_MATMUL)) {
    size_t rank = out.shape.size();
    int m = out.shape[rank - 2], n = out.shape.back(),
        inner = in[0].shape.back();
    int type = out.type == 0 ? 151 : out.type == 2 ? 150 : 168;
    RUN(rocblas_gemm_strided_batched_ex(
        ctx.roc(), 111, 111, n, m, inner, &one, w, type, n, n * inner, x, type,
        inner, inner * m, &zero, y, type, n, m * n, y, type, n, m * n,
        product(out.shape, 0, rank - 2), 151, 0, 0, 0));
  } else if (k == D(OPERATION_REDUCTION)) {
    RUN(miopenReduceTensor(ctx.miopen(), config.p, nullptr, 0, workspace,
                           scratch, &one, a.p, x, &zero, c.p, y));
  } else if (op->has(A(OPERATION_POINTWISE_DYDESC))) {
    RUN(miopenActivationForward(ctx.miopen(), config.p, &one, a.p, x, &zero,
                                c.p, workspace));
    RUN(miopenActivationBackward(ctx.miopen(), config.p, &one, c.p, workspace,
                                 c.p, w, a.p, x, &zero, c.p, y));
  } else if (in.size() == 2) {
    RUN(miopenOpTensor(ctx.miopen(), algorithm, &s1, a.p, x, &s2, b.p, w, &zero,
                       c.p, y));
  } else
    RUN(miopenActivationForward(ctx.miopen(), config.p, &one, a.p, x, &zero,
                                c.p, y));
}
struct Plan {
  std::unique_ptr<Attention> attention;
  std::vector<std::unique_ptr<Node>> ops;
  std::map<I, Tensor> tensors;
  std::map<I, size_t> offsets;
  size_t bytes = 0;
  Plan(const Descriptor &graph, P handle) {
    Context ctx(handle);
    std::map<I, std::unique_ptr<Node>> pending;
    std::set<I> produced;
    auto remember = [&](const Tensor &t) {
      auto entry = tensors.emplace(t.uid, t);
      REQUIRE(entry.first->second.same(t));
    };
    for (auto &r : graph.at(A(OPERATIONGRAPH_OPS)).refs) {
      auto op = node(r);
      remember(op->out);
      for (auto &i : op->in)
        remember(i);
      auto id = op->out.uid;
      REQUIRE(produced.insert(id).second);
      for (auto &o : op->aux) {
        remember(o);
        REQUIRE(produced.insert(o.uid).second);
      }
      REQUIRE(pending.emplace(id, std::move(op)).second);
    }
    for (auto &pair : tensors)
      if (pair.second.temp)
        REQUIRE(produced.count(pair.first));
    auto candidate = std::make_unique<Attention>();
    if(candidate->match(graph.at(A(OPERATIONGRAPH_OPS)).refs,tensors)) {
      SUPPORT(!ctx.stream);
      bytes=candidate->workspace();
      attention=std::move(candidate);
      for(auto it=tensors.begin();it!=tensors.end();)
        if(it->second.temp) it=tensors.erase(it); else ++it;
      return;
    }
    // Boolean intermediates and ternary selection are fusion-only.
    for(const auto &entry:tensors) SUPPORT(entry.second.type!=CUDNN_DATA_BOOLEAN);
    for(const auto &r:graph.at(A(OPERATIONGRAPH_OPS)).refs)
      SUPPORT(!r->has(A(OPERATION_POINTWISE_TDESC)));
    while (!pending.empty()) {
      // An input is available when its producer is no longer pending.
      auto it = std::find_if(pending.begin(), pending.end(), [&](auto &pair) {
        for (auto &t : pair.second->in)
          if (produced.count(t.uid))
            return false;
        return true;
      });
      REQUIRE(it != pending.end());
      produced.erase(it->first);
      for (auto &t : it->second->aux)
        produced.erase(t.uid);
      ops.push_back(std::move(it->second));
      pending.erase(it);
    }
    for (auto &op : ops) {
      op->prepare(ctx);
      bytes = std::max(bytes, op->scratch);
    }
    // Per-op scratch is reused. Intermediate tensors get disjoint, aligned
    // regions.
    for (auto &entry : tensors)
      if (entry.second.temp) {
        REQUIRE(bytes <= size_t(INT64_MAX) - entry.second.bytes - 255);
        bytes = (bytes + 255) & ~size_t(255);
        offsets[entry.first] = bytes;
        bytes += entry.second.bytes;
      }
  }
  void execute(P handle, const Descriptor &pack) const {
    auto &ids = pack.at(A(VARIANT_PACK_UNIQUE_IDS)),
         &data = pack.at(A(VARIANT_PACK_DATA_POINTERS));
    P base = pack.has(A(VARIANT_PACK_WORKSPACE))
                 ? pack.at(A(VARIANT_PACK_WORKSPACE)).get<P>()
                 : nullptr;
    REQUIRE(!bytes || base);
    Bindings binding;
    for (size_t i = 0; i < ids.bytes.size() / 8; i++) {
      auto id = ids.get<I>(i);
      P p = data.get<P>(i);
      REQUIRE(p && tensors.count(id) && !offsets.count(id) &&
              binding.emplace(id, p).second);
    }
    // Validate the whole pack before issuing work on the caller's stream.
    for (auto &entry : offsets)
      binding.emplace(entry.first, (char *)base + entry.second);
    REQUIRE(binding.size() == tensors.size());
    Context ctx(handle);
    if(attention) return attention->run(binding,base,ctx.stream);
    for (auto &op : ops)
      op->run(ctx, binding, base);
    fprintf(stderr, "[graph] execute dtype=%d status=0 nodes=%zu kind=%d\n",
            ops.front()->out.type, ops.size(), int(ops.front()->op->kind));
  }
};
// Check the descriptor/attribute pairing before reading the caller's buffer.
static void validate(Kind k, Name a, Type t, I n) {
  REQUIRE(n > 0 && n <= 1024);
  auto field = [&](Kind kind, Type type, int len = 1) {
    REQUIRE(k == kind && t == type && (len == 0 || n == len));
  };
  if (a >= 700 && a <= 717) {
    int slot = (int(a) - 700) % 6;
    Kind kind = a < 706   ? D(OPERATION_CONVOLUTION_FORWARD)
                : a < 712 ? D(OPERATION_CONVOLUTION_BACKWARD_DATA)
                          : D(OPERATION_CONVOLUTION_BACKWARD_FILTER);
    field(kind, slot < 2 ? T(FLOAT) : T(BACKEND_DESCRIPTOR));
    return;
  }
  if (a >= 780 && a <= 796) {
    field(D(OPERATION_BN_FINALIZE_STATISTICS),
          a == 780   ? T(BN_FINALIZE_STATS_MODE)
          : a == 781 ? T(DATA_TYPE)
                     : T(BACKEND_DESCRIPTOR));
    return;
  }
  if (a >= 1620 && a <= 1630) {
    field(D(OPERATION_BN_BWD_WEIGHTS),
          a == 1620 ? T(DATA_TYPE) : T(BACKEND_DESCRIPTOR));
    return;
  }
  switch (a) {
  case A(OPERATION_SIGNAL_MODE):
    field(D(OPERATION_SIGNAL), T(SIGNAL_MODE));
    break;
  case A(OPERATION_SIGNAL_VALUE):
    field(D(OPERATION_SIGNAL), T(INT64));
    break;
  case A(OPERATION_SIGNAL_XDESC):
  case A(OPERATION_SIGNAL_FLAGDESC):
  case A(OPERATION_SIGNAL_YDESC):
    field(D(OPERATION_SIGNAL), T(BACKEND_DESCRIPTOR));
    break;
  case A(RNG_DISTRIBUTION):
    field(D(RNG), T(RNG_DISTRIBUTION));
    break;
  case A(RNG_NORMAL_DIST_MEAN):
  case A(RNG_NORMAL_DIST_STANDARD_DEVIATION):
  case A(RNG_UNIFORM_DIST_MAXIMUM):
  case A(RNG_UNIFORM_DIST_MINIMUM):
    field(D(RNG), T(DOUBLE));
    break;
  case A(OPERATION_RNG_DESC):
  case A(OPERATION_RNG_YDESC):
    field(D(OPERATION_RNG), T(BACKEND_DESCRIPTOR));
    break;
  case A(OPERATION_RNG_SEED):
    field(D(OPERATION_RNG), T(INT64));
    break;
  case A(KNOB_CHOICE_KNOB_TYPE):
    field(D(KNOB_CHOICE), T(KNOB_TYPE));
    break;
  case A(KNOB_CHOICE_KNOB_VALUE):
    field(D(KNOB_CHOICE), T(INT64));
    break;
  case A(KNOB_INFO_TYPE):
    field(D(KNOB_INFO), T(KNOB_TYPE));
    break;
  case A(KNOB_INFO_MAXIMUM_VALUE):
  case A(KNOB_INFO_MINIMUM_VALUE):
  case A(KNOB_INFO_STRIDE):
    field(D(KNOB_INFO), T(INT64));
    break;
  case A(LAYOUT_INFO_TENSOR_UID):
    field(D(LAYOUT_INFO), T(INT64));
    break;
  case A(LAYOUT_INFO_TYPES):
    field(D(LAYOUT_INFO), T(LAYOUT_TYPE), 0);
    break;
  case A(INTERMEDIATE_INFO_UNIQUE_ID):
  case A(INTERMEDIATE_INFO_SIZE):
    field(D(INTERMEDIATE_INFO), T(INT64));
    break;
  case A(INTERMEDIATE_INFO_DEPENDENT_DATA_UIDS):
    field(D(INTERMEDIATE_INFO), T(INT64), 0);
    break;
  case A(INTERMEDIATE_INFO_DEPENDENT_ATTRIBUTES):
    field(D(INTERMEDIATE_INFO), T(ATTRIB_NAME), 0);
    break;
  case A(RESAMPLE_MODE):
    field(D(RESAMPLE), T(RESAMPLE_MODE));
    break;
  case A(RESAMPLE_COMP_TYPE):
    field(D(RESAMPLE), T(DATA_TYPE));
    break;
  case A(RESAMPLE_SPATIAL_DIMS):
    field(D(RESAMPLE), T(INT64));
    break;
  case A(RESAMPLE_PADDING_MODE):
    field(D(RESAMPLE), T(PADDING_MODE));
    break;
  case A(RESAMPLE_PRE_PADDINGS):
  case A(RESAMPLE_POST_PADDINGS):
  case A(RESAMPLE_WINDOW_DIMS):
  case A(RESAMPLE_STRIDES):
    field(D(RESAMPLE), t == T(FRACTION) ? T(FRACTION) : T(INT64), 2);
    break;
  case A(OPERATION_RESAMPLE_FWD_DESC):
  case A(OPERATION_RESAMPLE_FWD_XDESC):
  case A(OPERATION_RESAMPLE_FWD_YDESC):
    field(D(OPERATION_RESAMPLE_FWD), T(BACKEND_DESCRIPTOR));
    break;
  case A(OPERATION_RESAMPLE_BWD_DESC):
  case A(OPERATION_RESAMPLE_BWD_XDESC):
  case A(OPERATION_RESAMPLE_BWD_YDESC):
  case A(OPERATION_RESAMPLE_BWD_DXDESC):
  case A(OPERATION_RESAMPLE_BWD_DYDESC):
    field(D(OPERATION_RESAMPLE_BWD), T(BACKEND_DESCRIPTOR));
    break;
  case A(OPERATION_GENSTATS_MODE):
    field(D(OPERATION_GEN_STATS), T(GENSTATS_MODE));
    break;
  case A(OPERATION_GENSTATS_MATH_PREC):
    field(D(OPERATION_GEN_STATS), T(DATA_TYPE));
    break;
  case A(OPERATION_GENSTATS_XDESC):
  case A(OPERATION_GENSTATS_SUMDESC):
  case A(OPERATION_GENSTATS_SQSUMDESC):
    field(D(OPERATION_GEN_STATS), T(BACKEND_DESCRIPTOR));
    break;
  case A(OPERATION_NORM_FWD_MODE):
    field(D(OPERATION_NORM_FORWARD), T(NORM_MODE));
    break;
  case A(OPERATION_NORM_FWD_PHASE):
    field(D(OPERATION_NORM_FORWARD), T(NORM_FWD_PHASE));
    break;
  case A(OPERATION_NORM_FWD_XDESC):
  case A(OPERATION_NORM_FWD_YDESC):
  case A(OPERATION_NORM_FWD_SCALE_DESC):
  case A(OPERATION_NORM_FWD_BIAS_DESC):
  case A(OPERATION_NORM_FWD_EPSILON_DESC):
  case A(OPERATION_NORM_FWD_MEAN_DESC):
  case A(OPERATION_NORM_FWD_INV_VARIANCE_DESC):
  case A(OPERATION_NORM_FWD_INPUT_RUNNING_MEAN_DESC):
  case A(OPERATION_NORM_FWD_INPUT_RUNNING_VAR_DESC):
    field(D(OPERATION_NORM_FORWARD), T(BACKEND_DESCRIPTOR));
    break;
  case A(OPERATION_NORM_BWD_MODE):
    field(D(OPERATION_NORM_BACKWARD), T(NORM_MODE));
    break;
  case A(OPERATION_NORM_BWD_XDESC):
  case A(OPERATION_NORM_BWD_SCALE_DESC):
  case A(OPERATION_NORM_BWD_DYDESC):
  case A(OPERATION_NORM_BWD_MEAN_DESC):
  case A(OPERATION_NORM_BWD_INV_VARIANCE_DESC):
  case A(OPERATION_NORM_BWD_EPSILON_DESC):
  case A(OPERATION_NORM_BWD_DXDESC):
  case A(OPERATION_NORM_BWD_DSCALE_DESC):
  case A(OPERATION_NORM_BWD_DBIAS_DESC):
    field(D(OPERATION_NORM_BACKWARD), T(BACKEND_DESCRIPTOR));
    break;
  case A(TENSOR_DIMENSIONS):
  case A(TENSOR_STRIDES):
    field(D(TENSOR), T(INT64), 0);
    REQUIRE(n <= 8);
    break;
  case A(TENSOR_UNIQUE_ID):
  case A(TENSOR_BYTE_ALIGNMENT):
  case A(TENSOR_VECTOR_COUNT):
    field(D(TENSOR), T(INT64));
    break;
  case A(TENSOR_IS_VIRTUAL):
  case A(TENSOR_IS_BY_VALUE):
    field(D(TENSOR), T(BOOLEAN));
    break;
  case A(TENSOR_DATA_TYPE):
    field(D(TENSOR), T(DATA_TYPE));
    break;
  case A(CONVOLUTION_COMP_TYPE):
    field(D(CONVOLUTION), T(DATA_TYPE));
    break;
  case A(CONVOLUTION_CONV_MODE):
    field(D(CONVOLUTION), T(CONVOLUTION_MODE));
    break;
  case A(CONVOLUTION_SPATIAL_DIMS):
    field(D(CONVOLUTION), T(INT64));
    break;
  case A(CONVOLUTION_PRE_PADDINGS):
  case A(CONVOLUTION_POST_PADDINGS):
  case A(CONVOLUTION_FILTER_STRIDES):
  case A(CONVOLUTION_DILATIONS):
    field(D(CONVOLUTION), T(INT64), 2);
    break;
  case A(MATMUL_PADDING_VALUE): field(D(MATMUL), T(DOUBLE)); break;
  case A(POINTWISE_AXIS): field(D(POINTWISE), T(INT64)); break;
  case A(POINTWISE_MODE):
    field(D(POINTWISE), T(POINTWISE_MODE));
    break;
  case A(POINTWISE_MATH_PREC):
    field(D(POINTWISE), T(DATA_TYPE));
    break;
  case A(POINTWISE_ELU_ALPHA):
  case A(POINTWISE_RELU_LOWER_CLIP):
  case A(POINTWISE_RELU_UPPER_CLIP):
  case A(POINTWISE_RELU_LOWER_CLIP_SLOPE):
    field(D(POINTWISE), T(DOUBLE));
    break;
  case A(OPERATION_POINTWISE_ALPHA1):
  case A(OPERATION_POINTWISE_ALPHA2):
    field(D(OPERATION_POINTWISE), T(FLOAT));
    break;
  case A(OPERATION_POINTWISE_DXDESC):
  case A(OPERATION_POINTWISE_DYDESC):
  case A(OPERATION_POINTWISE_XDESC):
  case A(OPERATION_POINTWISE_TDESC):
  case A(OPERATION_POINTWISE_BDESC):
  case A(OPERATION_POINTWISE_YDESC):
  case A(OPERATION_POINTWISE_PW_DESCRIPTOR):
    field(D(OPERATION_POINTWISE), T(BACKEND_DESCRIPTOR));
    break;
  case A(MATMUL_COMP_TYPE):
    field(D(MATMUL), T(DATA_TYPE));
    break;
  case A(OPERATION_MATMUL_ADESC):
  case A(OPERATION_MATMUL_BDESC):
  case A(OPERATION_MATMUL_CDESC):
  case A(OPERATION_MATMUL_DESC):
    field(D(OPERATION_MATMUL), T(BACKEND_DESCRIPTOR));
    break;
  case A(REDUCTION_COMP_TYPE):
    field(D(REDUCTION), T(DATA_TYPE));
    break;
  case A(REDUCTION_OPERATOR):
    field(D(REDUCTION), T(REDUCTION_OPERATOR_TYPE));
    break;
  case A(OPERATION_REDUCTION_DESC):
  case A(OPERATION_REDUCTION_XDESC):
  case A(OPERATION_REDUCTION_YDESC):
    field(D(OPERATION_REDUCTION), T(BACKEND_DESCRIPTOR));
    break;
  case A(OPERATION_RESHAPE_XDESC):
  case A(OPERATION_RESHAPE_YDESC):
    field(D(OPERATION_RESHAPE), T(BACKEND_DESCRIPTOR));
    break;
  case A(OPERATION_CONCAT_AXIS):
    field(D(OPERATION_CONCAT), T(INT64));
    break;
  case A(OPERATION_CONCAT_INPUT_DESCS):
    field(D(OPERATION_CONCAT), T(BACKEND_DESCRIPTOR), 0);
    break;
  case A(OPERATION_CONCAT_OUTPUT_DESC):
    field(D(OPERATION_CONCAT), T(BACKEND_DESCRIPTOR));
    break;
  case A(OPERATIONGRAPH_OPS):
    field(D(OPERATIONGRAPH), T(BACKEND_DESCRIPTOR), 0);
    break;
  case A(OPERATIONGRAPH_HANDLE):
    field(D(OPERATIONGRAPH), T(HANDLE));
    break;
  case A(ENGINEHEUR_MODE):
    field(D(ENGINEHEUR), T(HEUR_MODE));
    break;
  case A(ENGINEHEUR_OPERATION_GRAPH):
    field(D(ENGINEHEUR), T(BACKEND_DESCRIPTOR));
    break;
  case A(ENGINE_GLOBAL_INDEX):
    field(D(ENGINE), T(INT64));
    break;
  case A(ENGINE_OPERATION_GRAPH):
    field(D(ENGINE), T(BACKEND_DESCRIPTOR));
    break;
  case A(ENGINECFG_ENGINE):
    field(D(ENGINECFG), T(BACKEND_DESCRIPTOR));
    break;
  case A(EXECUTION_PLAN_ENGINE_CONFIG):
    field(D(EXECUTION_PLAN), T(BACKEND_DESCRIPTOR));
    break;
  case A(EXECUTION_PLAN_HANDLE):
    field(D(EXECUTION_PLAN), T(HANDLE));
    break;
  case A(VARIANT_PACK_UNIQUE_IDS):
    field(D(VARIANT_PACK), T(INT64), 0);
    break;
  case A(VARIANT_PACK_DATA_POINTERS):
    field(D(VARIANT_PACK), T(VOID_PTR), 0);
    break;
  case A(VARIANT_PACK_WORKSPACE):
    field(D(VARIANT_PACK), T(VOID_PTR));
    break;
  default:
    fprintf(stderr, "[graph] unsupported attribute %d\n", int(a));
    throw Failure{NO, "attribute"};
  }
}
extern "C" Status cudnnBackendCreateDescriptor(Kind k, P *out) {
  return api([&] {
    REQUIRE(out);
    *out = nullptr;
    switch (k) {
    case D(OPERATION_BN_FINALIZE_STATISTICS):
    case D(OPERATION_BN_BWD_WEIGHTS):
    case D(OPERATION_SIGNAL):
    case D(RNG):
    case D(OPERATION_RNG):
    case D(INTERMEDIATE_INFO):
    case D(LAYOUT_INFO):
    case D(RESAMPLE):
    case D(OPERATION_RESAMPLE_FWD):
    case D(OPERATION_RESAMPLE_BWD):
    case D(OPERATION_GEN_STATS):
    case D(OPERATION_NORM_FORWARD):
    case D(OPERATION_NORM_BACKWARD):
    case D(TENSOR):
    case D(CONVOLUTION):
    case D(ENGINEHEUR):
    case D(ENGINECFG):
    case D(ENGINE):
    case D(VARIANT_PACK):
    case D(EXECUTION_PLAN):
    case D(KNOB_CHOICE):
    case D(KNOB_INFO):
    case D(OPERATIONGRAPH):
    case D(OPERATION_CONVOLUTION_FORWARD):
    case D(OPERATION_CONVOLUTION_BACKWARD_DATA):
    case D(OPERATION_CONVOLUTION_BACKWARD_FILTER):
    case D(POINTWISE):
    case D(OPERATION_POINTWISE):
    case D(MATMUL):
    case D(OPERATION_MATMUL):
    case D(REDUCTION):
    case D(OPERATION_REDUCTION):
    case D(OPERATION_RESHAPE):
    case D(OPERATION_CONCAT):
      *out = new Ref(std::make_shared<Descriptor>(k));
      break;
    default:
      throw Failure{NO, "unsupported descriptor"};
    }
  });
}
extern "C" Status cudnnBackendDestroyDescriptor(P p) {
  return api([&] {
    REQUIRE(p);
    delete static_cast<Ref *>(p);
  });
}
extern "C" Status cudnnBackendInitialize(P p) {
  return api([&] {
    auto &d = get(p);
    d = std::make_shared<Descriptor>(d->kind);
  });
}
extern "C" Status cudnnBackendSetAttribute(P p, Name a, Type t, I n,
                                           const void *v) {
  return api([&] {
    auto &d = *get(p);
    REQUIRE(!d.ready && v);
    validate(d.kind, a, t, n);
    Attribute attr;
    attr.type = t;
    if (t == T(BACKEND_DESCRIPTOR)) {
      for (I i = 0; i < n; i++) {
        auto r = get(static_cast<P const *>(v)[i]);
        REQUIRE(r->ready);
        attr.refs.push_back(r);
      }
    } else {
      attr.bytes.resize(width(t) * n);
      memcpy(attr.bytes.data(), v, attr.bytes.size());
    }
    d.attrs[a] = std::move(attr);
  });
}
extern "C" Status cudnnBackendFinalize(P p) {
  return api([&] {
    auto ref = get(p);
    auto &d = *ref;
    REQUIRE(!d.ready);
    if (convolution(d.kind)) {
      int a = d.kind == D(OPERATION_CONVOLUTION_FORWARD)         ? 700
              : d.kind == D(OPERATION_CONVOLUTION_BACKWARD_DATA) ? 706
                                                                 : 712;
      SUPPORT(d.scalar(Name(a), 1) == 1 && d.scalar(Name(a + 1), 0) == 0);
      REQUIRE(d.child(Name(a + 2))->kind == D(CONVOLUTION));
      node(ref);
    } else
      switch (d.kind) {
      case D(TENSOR): {
        I align = d.num(A(TENSOR_BYTE_ALIGNMENT), 1);
        REQUIRE(align > 0 && align <= 256 && !(align & (align - 1)));
        (void)Tensor(d);
        break;
      }
      case D(CONVOLUTION):
        SUPPORT(d.num(A(CONVOLUTION_SPATIAL_DIMS)) == 2);
        d.at(A(CONVOLUTION_COMP_TYPE));
        d.at(A(CONVOLUTION_CONV_MODE));
        d.at(A(CONVOLUTION_FILTER_STRIDES));
        d.at(A(CONVOLUTION_DILATIONS));
        d.at(A(CONVOLUTION_PRE_PADDINGS));
        d.at(A(CONVOLUTION_POST_PADDINGS));
        break;
      case D(RNG):
        d.at(A(RNG_DISTRIBUTION));
        break;
      case D(KNOB_CHOICE):
        d.at(A(KNOB_CHOICE_KNOB_TYPE));
        d.at(A(KNOB_CHOICE_KNOB_VALUE));
        break;
      case D(KNOB_INFO):
        d.at(A(KNOB_INFO_TYPE));
        d.at(A(KNOB_INFO_MAXIMUM_VALUE));
        d.at(A(KNOB_INFO_MINIMUM_VALUE));
        REQUIRE(d.num(A(KNOB_INFO_STRIDE)) > 0);
        break;
      case D(INTERMEDIATE_INFO):
        d.at(A(INTERMEDIATE_INFO_UNIQUE_ID));
        REQUIRE(d.num(A(INTERMEDIATE_INFO_SIZE), -1) >= 0);
        break;
      case D(LAYOUT_INFO):
        d.at(A(LAYOUT_INFO_TENSOR_UID));
        d.at(A(LAYOUT_INFO_TYPES));
        break;
      case D(RESAMPLE):
        d.at(A(RESAMPLE_MODE));
        d.at(A(RESAMPLE_COMP_TYPE));
        break;
      case D(POINTWISE):
        d.at(A(POINTWISE_MODE));
        break;
      case D(MATMUL):
        d.at(A(MATMUL_COMP_TYPE));
        break;
      case D(REDUCTION):
        d.at(A(REDUCTION_COMP_TYPE));
        d.at(A(REDUCTION_OPERATOR));
        break;
      case D(OPERATIONGRAPH):
        REQUIRE(d.at(A(OPERATIONGRAPH_HANDLE)).get<P>());
        for (auto &r : d.at(A(OPERATIONGRAPH_OPS)).refs)
          node(r);
        d.number(A(OPERATIONGRAPH_ENGINE_GLOBAL_COUNT), 1);
        break;
      case D(ENGINEHEUR): {
        auto graph = d.child(A(ENGINEHEUR_OPERATION_GRAPH));
        REQUIRE(graph->kind == D(OPERATIONGRAPH));
        auto engine = std::make_shared<Descriptor>(D(ENGINE));
        engine->link(A(ENGINE_OPERATION_GRAPH), graph);
        engine->number(A(ENGINE_GLOBAL_INDEX), 0);
        engine->ready = true;
        auto cfg = std::make_shared<Descriptor>(D(ENGINECFG));
        cfg->link(A(ENGINECFG_ENGINE), engine);
        cfg->ready = true;
        d.link(A(ENGINEHEUR_RESULTS), cfg);
        break;
      }
      case D(ENGINE):
        REQUIRE(d.child(A(ENGINE_OPERATION_GRAPH))->kind == D(OPERATIONGRAPH));
        SUPPORT(d.num(A(ENGINE_GLOBAL_INDEX), -1) == 0);
        break;
      case D(ENGINECFG):
        REQUIRE(d.child(A(ENGINECFG_ENGINE))->kind == D(ENGINE));
        break;
      case D(EXECUTION_PLAN): {
        auto cfg = d.child(A(EXECUTION_PLAN_ENGINE_CONFIG));
        REQUIRE(cfg->kind == D(ENGINECFG));
        auto graph =
            cfg->child(A(ENGINECFG_ENGINE))->child(A(ENGINE_OPERATION_GRAPH));
        auto plan = std::make_shared<Plan>(
            *graph, d.at(A(EXECUTION_PLAN_HANDLE)).get<P>());
        d.number(A(EXECUTION_PLAN_WORKSPACE_SIZE), plan->bytes);
        Attribute ids;
        ids.type = T(INT64);
        for (auto &pair : plan->offsets) {
          size_t pos = ids.bytes.size();
          ids.bytes.resize(pos + 8);
          memcpy(ids.bytes.data() + pos, &pair.first, 8);
        }
        d.attrs[A(EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS)] = std::move(ids);
        d.attrs[A(EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS)] = {
            T(INT64), {}, {}};
        d.plan = std::move(plan);
        break;
      }
      case D(VARIANT_PACK): {
        auto &ids = d.at(A(VARIANT_PACK_UNIQUE_IDS));
        REQUIRE(ids.bytes.size() ==
                d.at(A(VARIANT_PACK_DATA_POINTERS)).bytes.size());
        std::set<I> unique;
        for (size_t i = 0; i < ids.bytes.size() / 8; i++)
          REQUIRE(unique.insert(ids.get<I>(i)).second);
        break;
      }
      default:
        node(ref);
      }
    d.ready = true;
  });
}
extern "C" Status cudnnBackendGetAttribute(P p, Name a, Type t, I n, I *count,
                                           void *v) {
  return api([&] {
    auto &d = *get(p);
    REQUIRE(d.ready && n >= 0);
    // cuDNN 9.x ENGINECFG_WORKSPACE_SIZE is newer than our pinned headers.
    // Include internal conversion buffers, just as execution-plan creation does.
    if (d.kind == D(ENGINECFG) && int(a) == 303 && !d.has(a)) {
      auto graph = d.child(A(ENGINECFG_ENGINE))->child(A(ENGINE_OPERATION_GRAPH));
      Plan candidate(*graph, graph->at(A(OPERATIONGRAPH_HANDLE)).get<P>());
      d.number(a, candidate.bytes);
    }
    if ((d.kind == D(ENGINE) &&
         (a == A(ENGINE_NUMERICAL_NOTE) || a == A(ENGINE_BEHAVIOR_NOTE) ||
          a == A(ENGINE_KNOB_INFO) || a == A(ENGINE_LAYOUT_INFO))) ||
        (d.kind == D(ENGINECFG) && (a == A(ENGINECFG_KNOB_CHOICES) ||
                                    a == A(ENGINECFG_INTERMEDIATE_INFO)))) {
      if (count)
        *count = 0;
      return;
    }
    const auto &attr = d.at(a);
    REQUIRE(t == attr.type);
    I total = t == T(BACKEND_DESCRIPTOR) ? attr.refs.size()
                                         : attr.bytes.size() / width(t);
    if (count)
      *count = total;
    if (!v || !n || !total)
      return;
    I amount = std::min(total, n);
    if (t == T(BACKEND_DESCRIPTOR)) {
      for (I i = 0; i < amount; i++) {
        auto &out = get(static_cast<P *>(v)[i]);
        REQUIRE(out->kind == attr.refs[i]->kind && !out->ready);
        out = attr.refs[i];
      }
    } else
      memcpy(v, attr.bytes.data(), amount * width(t));
  });
}
extern "C" Status cudnnBackendExecute(cudnnHandle_t h, P plan, P pack) {
  return api([&] {
    auto &d = *get(plan), &v = *get(pack);
    REQUIRE(h && d.ready && d.plan && v.ready && v.kind == D(VARIANT_PACK));
    d.plan->execute(h, v);
  });
}

GraphEdges graph_edges(const Ref &op) {
  auto parsed = node(op);
  return {std::move(parsed->in), std::move(parsed->out)};
}
