# NPU HAL backend: TargetWrapper + holo_npu_runtime (qemu-riscv64 guest).
if(NOT LITE_WITH_NPU)
  return()
endif()

# Monorepo root: Paddle-Lite/ is one level below cursor-impl.
get_filename_component(_HOLO_NPU_ROOT "${PADDLE_SOURCE_DIR}/.." ABSOLUTE)
set(_HOLO_INC "${_HOLO_NPU_ROOT}/llvm-compiler-test/include")
set(_NPU_DEVICE_INC "${_HOLO_NPU_ROOT}/npu-device/include")
set(_HOLO_NPU_RT "${_HOLO_NPU_ROOT}/npu-device/host/holo_npu_runtime.cpp")

include_directories(${_HOLO_INC} ${_NPU_DEVICE_INC})

lite_cc_library(
  target_wrapper_npu
  SRCS
    target_wrapper.cc
    ${_HOLO_NPU_RT}
)

target_include_directories(target_wrapper_npu PUBLIC ${_HOLO_INC} ${_NPU_DEVICE_INC})
set_source_files_properties(${_HOLO_NPU_RT} PROPERTIES LANGUAGE CXX)
# Force header rebuild of host objs when ABI changes.
set_source_files_properties(
  target_wrapper.cc
  ${_HOLO_NPU_RT}
  PROPERTIES OBJECT_DEPENDS
    "${_HOLO_INC}/holo_runtime.h;${_HOLO_INC}/holo_crt.h"
)
