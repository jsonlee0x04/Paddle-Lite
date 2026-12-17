// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "lite/kernels/npu/elementwise_add_compute.h"

#include <cstdint>
#include <cstring>
#include <vector>

#include "holo_crt.h"
#include "holo_runtime.h"
#include "lite/backends/npu/target_wrapper.h"

namespace paddle {
namespace lite {
namespace kernels {
namespace npu {
namespace {

// Bring-up shape: 32 Tile Cores × 1024 fp16 = 32768.
constexpr int64_t kNpuVecAddNumel = 32768;

// Host stub registered with holo; guest ELF provides the real body.
extern "C" void vec_add_kernel(void*, void*, void*, int32_t) {}

int RegisterVecAddOnce() {
  holoRegisterKernel("vec_add_kernel",
                     reinterpret_cast<const void*>(vec_add_kernel),
                     4);
  return 0;
}
const int kVecAddRegistered = RegisterVecAddOnce();

// Minimal IEEE754 float32 → float16 (round-to-nearest-even not required for
// exact values 1/2/3 used by the bring-up demo).
uint16_t FloatToFp16Bits(float f) {
  union {
    float f32;
    uint32_t u32;
  } v;
  v.f32 = f;
  uint32_t sign = (v.u32 >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((v.u32 >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = v.u32 & 0x7fffffu;
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               (mant >> 13));
}

float Fp16BitsToFloat(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  int32_t exp = (h >> 10) & 0x1f;
  uint32_t mant = h & 0x3ffu;
  uint32_t u;
  if (exp == 0) {
    u = sign;
  } else if (exp == 31) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (mant << 13);
  }
  union {
    float f32;
    uint32_t u32;
  } v;
  v.u32 = u;
  return v.f32;
}

void CheckHolo(holoError_t err, const char* what) {
  CHECK_EQ(err, holoSuccess) << what << ": " << holoGetErrorString(err);
}

}  // namespace

void ElementwiseAddCompute::Run() {
  auto& param = *param_.get_mutable<param_t>();
  CHECK(param.X);
  CHECK(param.Y);
  CHECK(param.Out);

  const auto numel = param.X->numel();
  CHECK_EQ(numel, param.Y->numel()) << "elementwise_add X/Y numel mismatch";
  CHECK_EQ(numel, kNpuVecAddNumel)
      << "NPU elementwise_add bring-up only supports numel=" << kNpuVecAddNumel
      << " (32 tiles × 1024), got " << numel;

  param.Out->Resize(param.X->dims());
  auto* out_data = param.Out->mutable_data<float>(TARGET(kNPU));
  CHECK(out_data);

  // Device buffers may already be on NPU (after io_copy) or still host-visible
  // if callers placed tensors directly with TARGET(kNPU).
  const float* x_f = param.X->data<float>();
  const float* y_f = param.Y->data<float>();
  CHECK(x_f);
  CHECK(y_f);

  const size_t bytes_fp16 = static_cast<size_t>(numel) * sizeof(uint16_t);
  std::vector<uint16_t> h_x(static_cast<size_t>(numel));
  std::vector<uint16_t> h_y(static_cast<size_t>(numel));
  std::vector<uint16_t> h_out(static_cast<size_t>(numel));
  for (int64_t i = 0; i < numel; ++i) {
    h_x[static_cast<size_t>(i)] = FloatToFp16Bits(x_f[i]);
    h_y[static_cast<size_t>(i)] = FloatToFp16Bits(y_f[i]);
  }

  void* d_x = nullptr;
  void* d_y = nullptr;
  void* d_o = nullptr;
  CheckHolo(holoMalloc(&d_x, bytes_fp16), "holoMalloc d_x");
  CheckHolo(holoMalloc(&d_y, bytes_fp16), "holoMalloc d_y");
  CheckHolo(holoMalloc(&d_o, bytes_fp16), "holoMalloc d_o");

  CheckHolo(holoMemcpy(d_x, h_x.data(), bytes_fp16, holoMemcpyHostToDevice),
            "H2D x");
  CheckHolo(holoMemcpy(d_y, h_y.data(), bytes_fp16, holoMemcpyHostToDevice),
            "H2D y");

  int32_t n = static_cast<int32_t>(numel);
  dim3 grid(8, 4, 1);
  dim3 block(1, 1, 1);
  void* args[4] = {&d_x, &d_y, &d_o, &n};
  CheckHolo(holoLaunchKernel(reinterpret_cast<const void*>(vec_add_kernel),
                             grid,
                             block,
                             args,
                             /*sharedMem=*/0,
                             /*stream=*/nullptr),
            "holoLaunchKernel");
  CheckHolo(holoDeviceSynchronize(), "holoDeviceSynchronize");
  CheckHolo(holoMemcpy(h_out.data(), d_o, bytes_fp16, holoMemcpyDeviceToHost),
            "D2H out");

  for (int64_t i = 0; i < numel; ++i) {
    out_data[i] = Fp16BitsToFloat(h_out[static_cast<size_t>(i)]);
  }

  holoFree(d_x);
  holoFree(d_y);
  holoFree(d_o);

  (void)kVecAddRegistered;
}

}  // namespace npu
}  // namespace kernels
}  // namespace lite
}  // namespace paddle

REGISTER_LITE_KERNEL(elementwise_add,
                     kNPU,
                     kFloat,
                     kNCHW,
                     paddle::lite::kernels::npu::ElementwiseAddCompute,
                     def)
    .BindInput("X", {LiteType::GetTensorTy(TARGET(kNPU), PRECISION(kFloat))})
    .BindInput("Y", {LiteType::GetTensorTy(TARGET(kNPU), PRECISION(kFloat))})
    .BindOutput("Out", {LiteType::GetTensorTy(TARGET(kNPU), PRECISION(kFloat))})
    .Finalize();
