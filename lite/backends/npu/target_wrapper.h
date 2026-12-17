// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// TargetWrapper for TargetType::kNPU backed by npu-device holo runtime.

#pragma once

#include "lite/core/target_wrapper.h"

namespace paddle {
namespace lite {

using TargetWrapperNPU = TargetWrapper<TARGET(kNPU)>;

template <>
class TargetWrapper<TARGET(kNPU)> {
 public:
  static size_t num_devices() { return 1; }
  static size_t maximum_stream() { return 0; }

  static void* Malloc(size_t size);
  static void Free(void* ptr);
  static void MemcpySync(void* dst,
                         const void* src,
                         size_t size,
                         IoDirection dir);
};

}  // namespace lite
}  // namespace paddle
