// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Bring-up demo: Paddle-Lite kNPU elementwise_add via holo / qemu-riscv64.
// Expects HOLO_DEVICE_BIN → device_torch_npu_vec_add (or equivalent guest ELF).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "lite/core/context.h"
#include "lite/core/tensor.h"
#include "lite/kernels/npu/elementwise_add_compute.h"
#include "lite/operators/op_params.h"

namespace {

constexpr int64_t kNumel = 32768;  // 32 tiles × 1024 fp16

}  // namespace

int main() {
  using paddle::lite::DDim;
  using paddle::lite::Tensor;
  using paddle::lite::kernels::npu::ElementwiseAddCompute;
  using paddle::lite::operators::ElementwiseParam;

  if (!std::getenv("HOLO_DEVICE_BIN")) {
    std::fprintf(stderr,
                 "HOLO_DEVICE_BIN is not set. Export it to the guest ELF, e.g.\n"
                 "  export HOLO_DEVICE_BIN=$HOLO_NPU_ROOT/torch_npu/bin/"
                 "device_torch_npu_vec_add\n");
    return EXIT_FAILURE;
  }

  Tensor x, y, out;
  x.Resize(DDim({kNumel}));
  y.Resize(DDim({kNumel}));
  out.Resize(DDim({kNumel}));

  auto* x_data = x.mutable_data<float>(TARGET(kNPU));
  auto* y_data = y.mutable_data<float>(TARGET(kNPU));
  for (int64_t i = 0; i < kNumel; ++i) {
    x_data[i] = 1.0f;
    y_data[i] = 2.0f;
  }

  ElementwiseParam param;
  param.X = &x;
  param.Y = &y;
  param.Out = &out;
  param.axis = -1;

  ElementwiseAddCompute kernel;
  std::unique_ptr<paddle::lite::KernelContext> ctx(
      new paddle::lite::KernelContext);
  // Touch NPU context specialization.
  (void)ctx->As<paddle::lite::NPUContext>();
  kernel.SetParam(param);
  kernel.SetContext(std::move(ctx));
  kernel.Launch();

  const float* out_data = out.data<float>();
  int mismatches = 0;
  for (int64_t i = 0; i < kNumel; ++i) {
    if (std::fabs(out_data[i] - 3.0f) > 1e-3f) {
      if (mismatches < 8) {
        std::fprintf(stderr,
                     "mismatch at %lld: got %f expect 3.0\n",
                     static_cast<long long>(i),
                     out_data[i]);
      }
      ++mismatches;
    }
  }
  if (mismatches) {
    std::fprintf(stderr, "FAIL: %d / %lld mismatches\n",
                 mismatches,
                 static_cast<long long>(kNumel));
    return EXIT_FAILURE;
  }

  std::printf("ok paddle-lite npu elementwise_add (n=%lld)\n",
              static_cast<long long>(kNumel));
  std::printf("ALL PASS\n");
  return EXIT_SUCCESS;
}
