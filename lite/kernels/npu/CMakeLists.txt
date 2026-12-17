if(LITE_WITH_NPU)
  set(IS_FAKED_KERNEL false CACHE INTERNAL "")
  set(lite_kernel_deps ${lite_kernel_deps} target_wrapper_npu math_host CACHE INTERNAL "")
  get_filename_component(_HOLO_NPU_ROOT "${PADDLE_SOURCE_DIR}/.." ABSOLUTE)
  include_directories("${_HOLO_NPU_ROOT}/llvm-compiler-test/include")
elseif(LITE_ON_MODEL_OPTIMIZE_TOOL OR LITE_WITH_PYTHON)
  set(IS_FAKED_KERNEL true CACHE INTERNAL "")
else()
  return()
endif()

add_kernel(io_copy_compute_npu NPU basic SRCS io_copy_compute.cc)
add_kernel(elementwise_add_compute_npu NPU basic SRCS elementwise_add_compute.cc)

# In-tree bring-up demo: link kernels + core (no full API bundle required).
# paddle_place.cc supplies TargetToStr / Place::hash used by core.
if(LITE_WITH_NPU AND NOT IS_FAKED_KERNEL)
  cc_binary(
    npu_elementwise_add_demo
    SRCS
      ${PADDLE_SOURCE_DIR}/lite/demo/cxx/npu_elementwise_add/npu_elementwise_add.cc
      ${PADDLE_SOURCE_DIR}/lite/api/paddle_place.cc
    DEPS
      kernels
      target_wrapper_npu
      core
  )
endif()
