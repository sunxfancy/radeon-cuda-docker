// SPDX-License-Identifier: MPL-2.0
// PyTorch 2.6 CUDA-only adapter. Keep the standard Flash autograd contract
// and route dense calls through PyTorch's own cuDNN frontend.
#include <ATen/ops/_scaled_dot_product_cudnn_attention_backward_native.h>
#include <ATen/ops/_scaled_dot_product_cudnn_attention_native.h>
#include <ATen/ops/_scaled_dot_product_flash_attention_backward_native.h>
#include <ATen/ops/_scaled_dot_product_flash_attention_native.h>
#include <dlfcn.h>
#include <stdexcept>

namespace at::native {
template <typename Function> static Function resolve(const char *name) {
  static auto handle = dlopen("libtorch_cuda.so", RTLD_NOLOAD | RTLD_LAZY);
  if (!handle)
    throw std::runtime_error("rcd: missing libtorch_cuda");
  auto target = reinterpret_cast<Function>(dlsym(handle, name));
  if (!target)
    throw std::runtime_error("rcd: incompatible torch CUDA ABI");
  return target;
}
using T = const Tensor &;
using Scale = std::optional<double>;
using Forward = decltype(_scaled_dot_product_flash_attention_cuda);

std::invoke_result_t<Forward *, T, T, T, double, bool, bool, Scale>
_scaled_dot_product_flash_attention_cuda(T q, T k, T v, double dropout,
                                         bool causal, bool debug, Scale scale) {
  static auto run =
      resolve<decltype(&_scaled_dot_product_cudnn_attention_cuda)>(
          "_ZN2at6native40_scaled_dot_product_cudnn_attention_cudaERKNS_"
          "6TensorES3_S3_RKSt8optionalIS1_EbdbbS4_IdE");
  if (dropout || debug)
    throw std::runtime_error("rcd: unsupported dropout or debug mask");
  return run(q, k, v, std::nullopt, true, dropout, causal, debug, scale);
}
std::tuple<Tensor, Tensor, Tensor>
_scaled_dot_product_flash_attention_backward_cuda(T grad, T q, T k, T v, T out,
                                                  T lse, T cq, T ck, int64_t mq,
                                                  int64_t mk, double dropout,
                                                  bool causal, T seed, T offset,
                                                  Scale scale) {
  static auto run =
      resolve<decltype(&_scaled_dot_product_cudnn_attention_backward_cuda)>(
          "_ZN2at6native49_scaled_dot_product_cudnn_attention_backward_"
          "cudaERKNS_6TensorES3_S3_S3_S3_S3_S3_S3_S3_S3_S3_lldbSt8optionalIdE");
  return run(grad, q, k, v, out, lse, seed, offset, Tensor{}, cq, ck, mq, mk,
             dropout, causal, scale);
}
} // namespace at::native
