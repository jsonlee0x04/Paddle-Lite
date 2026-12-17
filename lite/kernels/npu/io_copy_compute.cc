// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "lite/backends/npu/target_wrapper.h"
#include "lite/core/kernel.h"
#include "lite/core/op_registry.h"

namespace paddle {
namespace lite {
namespace kernels {
namespace npu {

class IoCopyHostToNPUCompute
    : public KernelLite<TARGET(kNPU), PRECISION(kAny), DATALAYOUT(kAny)> {
 public:
  void IoCopyHostToDevice(const Tensor* x, Tensor* y) {
    auto mem_size = x->memory_size();
    auto* data = y->mutable_data(TARGET(kNPU), mem_size);
    VLOG(4) << "host to npu, copy size " << mem_size;
    if (mem_size > 0) {
      if (x->target() == TARGET(kHost) || x->target() == TARGET(kX86) ||
          x->target() == TARGET(kARM)) {
        TargetWrapperNPU::MemcpySync(
            data, x->raw_data(), mem_size, IoDirection::HtoD);
      } else if (x->target() == TARGET(kNPU)) {
        TargetWrapperNPU::MemcpySync(
            data, x->raw_data(), mem_size, IoDirection::DtoD);
      } else {
        LOG(FATAL) << "IoCopyHostToNPU can not handle input target: "
                   << lite_api::TargetToStr(x->target());
      }
    }
  }

  void Run() override {
    auto& param = Param<operators::IoCopyParam>();
    if (param.x != nullptr) {
      IoCopyHostToDevice(param.x, param.y);
    }
    if (param.x_array != nullptr) {
      for (size_t i = 0; i < param.x_array->size(); i++) {
        IoCopyHostToDevice(&(param.x_array->at(i)), &(param.y_array->at(i)));
      }
    }
  }

  std::unique_ptr<type_infer_handler_t> GetTypeInferHandler() override {
    std::unique_ptr<type_infer_handler_t> res(new type_infer_handler_t);
    *res = [](const std::map<std::string, const Type*>& inputs,
              const std::string& /*out*/) -> const Type* {
      CHECK(!inputs.empty());
      auto* type = inputs.at("Input");
      auto out_place = type->place();
      out_place.target = TARGET(kNPU);
      return Type::Get(type->id(),
                       out_place.target,
                       out_place.precision,
                       out_place.layout,
                       out_place.device);
    };
    return res;
  }

  std::string doc() const override { return "Copy IO from HOST to NPU"; }
};

class IoCopyNPUToHostCompute
    : public KernelLite<TARGET(kNPU), PRECISION(kAny), DATALAYOUT(kAny)> {
 public:
  void IoCopyDeviceToHost(const Tensor* x, Tensor* y) {
    if (x->target() == TARGET(kNPU)) {
      auto mem_size = x->memory_size();
      VLOG(4) << "npu to host, copy size " << mem_size;
      auto* data = y->mutable_data(TARGET(kHost), mem_size);
      if (mem_size > 0) {
        TargetWrapperNPU::MemcpySync(
            data, x->raw_data(), mem_size, IoDirection::DtoH);
      }
    } else if (x->target() == TARGET(kHost) || x->target() == TARGET(kX86) ||
               x->target() == TARGET(kARM)) {
      y->CopyDataFrom(*x);
    } else {
      LOG(FATAL) << "IoCopyNPUToHost can not handle input target: "
                 << lite_api::TargetToStr(x->target());
    }
  }

  void Run() override {
    auto& param = Param<operators::IoCopyParam>();
    if (param.x != nullptr) {
      IoCopyDeviceToHost(param.x, param.y);
    }
    if (param.x_array != nullptr) {
      for (size_t i = 0; i < param.x_array->size(); i++) {
        IoCopyDeviceToHost(&(param.x_array->at(i)), &(param.y_array->at(i)));
      }
    }
  }

  std::string doc() const override { return "Copy IO from NPU to HOST"; }
};

}  // namespace npu
}  // namespace kernels
}  // namespace lite
}  // namespace paddle

REGISTER_LITE_KERNEL(io_copy,
                     kNPU,
                     kAny,
                     kAny,
                     paddle::lite::kernels::npu::IoCopyHostToNPUCompute,
                     host_to_device)
    .BindInput("Input",
               {LiteType::GetTensorTy(TARGET(kHost),
                                      PRECISION(kAny),
                                      DATALAYOUT(kAny))})
    .BindInput("InputArray",
               {LiteType::GetTensorListTy(TARGET(kHost),
                                          PRECISION(kAny),
                                          DATALAYOUT(kAny))})
    .BindOutput("Out",
                {LiteType::GetTensorTy(TARGET(kNPU),
                                       PRECISION(kAny),
                                       DATALAYOUT(kAny))})
    .BindOutput("OutArray",
                {LiteType::GetTensorListTy(TARGET(kNPU),
                                           PRECISION(kAny),
                                           DATALAYOUT(kAny))})
    .Finalize();

REGISTER_LITE_KERNEL(io_copy,
                     kNPU,
                     kAny,
                     kAny,
                     paddle::lite::kernels::npu::IoCopyNPUToHostCompute,
                     device_to_host)
    .BindInput("Input",
               {LiteType::GetTensorTy(TARGET(kNPU),
                                      PRECISION(kAny),
                                      DATALAYOUT(kAny))})
    .BindInput("InputArray",
               {LiteType::GetTensorListTy(TARGET(kNPU),
                                          PRECISION(kAny),
                                          DATALAYOUT(kAny))})
    .BindOutput("Out",
                {LiteType::GetTensorTy(TARGET(kHost),
                                       PRECISION(kAny),
                                       DATALAYOUT(kAny))})
    .BindOutput("OutArray",
                {LiteType::GetTensorListTy(TARGET(kHost),
                                           PRECISION(kAny),
                                           DATALAYOUT(kAny))})
    .Finalize();

REGISTER_LITE_KERNEL(io_copy_once,
                     kNPU,
                     kAny,
                     kAny,
                     paddle::lite::kernels::npu::IoCopyHostToNPUCompute,
                     host_to_device)
    .BindInput("Input",
               {LiteType::GetTensorTy(TARGET(kHost),
                                      PRECISION(kAny),
                                      DATALAYOUT(kAny))})
    .BindInput("InputArray",
               {LiteType::GetTensorListTy(TARGET(kHost),
                                          PRECISION(kAny),
                                          DATALAYOUT(kAny))})
    .BindOutput("Out",
                {LiteType::GetTensorTy(TARGET(kNPU),
                                       PRECISION(kAny),
                                       DATALAYOUT(kAny))})
    .BindOutput("OutArray",
                {LiteType::GetTensorListTy(TARGET(kNPU),
                                           PRECISION(kAny),
                                           DATALAYOUT(kAny))})
    .Finalize();

REGISTER_LITE_KERNEL(io_copy_once,
                     kNPU,
                     kAny,
                     kAny,
                     paddle::lite::kernels::npu::IoCopyNPUToHostCompute,
                     device_to_host)
    .BindInput("Input",
               {LiteType::GetTensorTy(TARGET(kNPU),
                                      PRECISION(kAny),
                                      DATALAYOUT(kAny))})
    .BindInput("InputArray",
               {LiteType::GetTensorListTy(TARGET(kNPU),
                                          PRECISION(kAny),
                                          DATALAYOUT(kAny))})
    .BindOutput("Out",
                {LiteType::GetTensorTy(TARGET(kHost),
                                       PRECISION(kAny),
                                       DATALAYOUT(kAny))})
    .BindOutput("OutArray",
                {LiteType::GetTensorListTy(TARGET(kHost),
                                           PRECISION(kAny),
                                           DATALAYOUT(kAny))})
    .Finalize();
