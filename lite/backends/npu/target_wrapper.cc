// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "lite/backends/npu/target_wrapper.h"

#include "holo_runtime.h"

namespace paddle {
namespace lite {

void* TargetWrapper<TARGET(kNPU)>::Malloc(size_t size) {
  if (size == 0) {
    return nullptr;
  }
  void* ptr = nullptr;
  CHECK_EQ(holoMalloc(&ptr, size), holoSuccess)
      << "holoMalloc failed for " << size << " bytes";
  return ptr;
}

void TargetWrapper<TARGET(kNPU)>::Free(void* ptr) {
  if (ptr) {
    CHECK_EQ(holoFree(ptr), holoSuccess) << "holoFree failed";
  }
}

void TargetWrapper<TARGET(kNPU)>::MemcpySync(void* dst,
                                             const void* src,
                                             size_t size,
                                             IoDirection dir) {
  if (size == 0) {
    return;
  }
  CHECK(dst) << "NPU MemcpySync dst is null";
  CHECK(src) << "NPU MemcpySync src is null";
  holoMemcpyKind kind = holoMemcpyDefault;
  switch (dir) {
    case IoDirection::HtoD:
      kind = holoMemcpyHostToDevice;
      break;
    case IoDirection::DtoH:
      kind = holoMemcpyDeviceToHost;
      break;
    case IoDirection::DtoD:
      kind = holoMemcpyDeviceToDevice;
      break;
    case IoDirection::HtoH:
      kind = holoMemcpyDefault;
      break;
    default:
      LOG(FATAL) << "Unsupported IoDirection " << static_cast<int>(dir);
  }
  CHECK_EQ(holoMemcpy(dst, src, size, kind), holoSuccess)
      << "holoMemcpy failed: " << holoGetErrorString(holoGetLastError());
}

}  // namespace lite
}  // namespace paddle
