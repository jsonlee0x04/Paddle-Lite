// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// NPU elementwise_add: float host tensors → fp16 holo launch (vec_add_kernel).

#pragma once

#include "lite/core/kernel.h"
#include "lite/core/op_registry.h"
#include "lite/operators/op_params.h"

namespace paddle {
namespace lite {
namespace kernels {
namespace npu {

class ElementwiseAddCompute
    : public KernelLite<TARGET(kNPU), PRECISION(kFloat), DATALAYOUT(kNCHW)> {
 public:
  using param_t = operators::ElementwiseParam;

  void Run() override;

  std::string doc() const override {
    return "elementwise_add for NPU (holo vec_add_kernel, n=32768)";
  }
};

}  // namespace npu
}  // namespace kernels
}  // namespace lite
}  // namespace paddle
