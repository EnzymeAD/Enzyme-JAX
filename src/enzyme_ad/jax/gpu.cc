#include <cstring>
#include <string>
#include <string_view>

#include "src/enzyme_ad/jax/NoCfiCall.h"
#include "xla/ffi/api/ffi.h"

#if defined(ENZYMEJAX_CUDA) || defined(REACTANT_CUDA)
#include "third_party/gpus/cuda/include/cuda_runtime_api.h"
#endif

#if defined(ENZYMEJAX_ROCM) || defined(REACTANT_ROCM)
#define __HIP_DISABLE_CPP_FUNCTIONS__
#include "rocm/include/hip/hip_runtime_api.h"
#endif

#if (defined(_WIN32) || defined(__CYGWIN__)) &&                                \
    !defined(MLIR_CAPI_ENABLE_WINDOWS_DLL_DECLSPEC)
// Visibility annotations disabled.
#define MLIR_CAPI_EXPORTED
#elif defined(_WIN32) || defined(__CYGWIN__)
// Windows visibility declarations.
#if MLIR_CAPI_BUILDING_LIBRARY
#define MLIR_CAPI_EXPORTED __declspec(dllexport)
#else
#define MLIR_CAPI_EXPORTED __declspec(dllimport)
#endif
#else
// Non-windows: use visibility attributes.
#define MLIR_CAPI_EXPORTED __attribute__((visibility("default")))
#endif

namespace ffi = xla::ffi;

template <bool withError> struct CallInfo;

template <> struct CallInfo<false> {
  void (*run)(const void **, void *);
};

template <> struct CallInfo<true> {
  char *(*run)(const void **, void *);
};

template <bool withError>
static ffi::Error executeCommon(void *stream, std::string_view attr,
                                ffi::RemainingArgs args,
                                ffi::RemainingRets rets) {
  // `attr` holds the raw bytes of the CallInfo built by lower-jit.
  if (attr.size() != sizeof(CallInfo<withError>))
    return ffi::Error::InvalidArgument(
        "enzymexla_compile_gpu: unexpected call info size");
  CallInfo<withError> cinfo;
  std::memcpy(&cinfo, attr.data(), sizeof(cinfo));

  // The jitted entry point picks the buffers it needs by index, so the results
  // aliasing an operand are passed as well.
  size_t numargs = args.size();
  size_t numrets = rets.size();
  const void *ptrs[numargs + numrets];
  for (size_t i = 0; i < numargs; i++) {
    auto buf = args.get<ffi::AnyBuffer>(i);
    if (!buf.has_value())
      return buf.error();
    ptrs[i] = buf->untyped_data();
  }
  for (size_t i = 0; i < numrets; i++) {
    auto buf = rets.get<ffi::AnyBuffer>(i);
    if (!buf.has_value())
      return buf.error();
    ptrs[numargs + i] = (*buf)->untyped_data();
  }

  if constexpr (withError) {
    if (char *err = enzymexla::noCfiCall(cinfo.run, ptrs, stream))
      return ffi::Error::Internal(err);
  } else {
    enzymexla::noCfiCall(cinfo.run, ptrs, stream);
  }

  return ffi::Error::Success();
}

template <bool withError>
static ffi::Error executeCuda(void *stream, std::string_view attr,
                              ffi::RemainingArgs args,
                              ffi::RemainingRets rets) {
  ffi::Error status = executeCommon<withError>(stream, attr, args, rets);
  if (status.failure())
    return status;
#if defined(ENZYMEJAX_CUDA) || defined(REACTANT_CUDA)
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    return ffi::Error::Internal(std::string("enzymexla_compile_gpu: ") +
                                cudaGetErrorString(err));
#endif
  return ffi::Error::Success();
}

template <bool withError>
static ffi::Error executeRocm(void *stream, std::string_view attr,
                              ffi::RemainingArgs args,
                              ffi::RemainingRets rets) {
  ffi::Error status = executeCommon<withError>(stream, attr, args, rets);
  if (status.failure())
    return status;
#if defined(ENZYMEJAX_ROCM) || defined(REACTANT_ROCM)
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    return ffi::Error::Internal(std::string("enzymexla_compile_gpu: ") +
                                hipGetErrorString(err));
#endif
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER(kExecuteCuda, executeCuda<false>,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<void *>>()
                           .Attr<std::string_view>("attr")
                           .RemainingArgs()
                           .RemainingRets());

XLA_FFI_DEFINE_HANDLER(kExecuteCudaCommandBuffer, executeCuda<false>,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<void *>>()
                           .Attr<std::string_view>("attr")
                           .RemainingArgs()
                           .RemainingRets(),
                       {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER(kExecuteCudaWithError, executeCuda<true>,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<void *>>()
                           .Attr<std::string_view>("attr")
                           .RemainingArgs()
                           .RemainingRets());

XLA_FFI_DEFINE_HANDLER(kExecuteRocm, executeRocm<false>,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<void *>>()
                           .Attr<std::string_view>("attr")
                           .RemainingArgs()
                           .RemainingRets());

XLA_FFI_DEFINE_HANDLER(kExecuteRocmWithError, executeRocm<true>,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<void *>>()
                           .Attr<std::string_view>("attr")
                           .RemainingArgs()
                           .RemainingRets());

extern "C" MLIR_CAPI_EXPORTED void RegisterEnzymeXLAGPUHandler() {
  XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "enzymexla_compile_gpu", "CUDA",
                           kExecuteCuda);
  XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                           "enzymexla_compile_gpu_with_error", "CUDA",
                           kExecuteCudaWithError);
  XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                           "enzymexla_compile_gpu_with_command_buffer", "CUDA",
                           kExecuteCudaCommandBuffer);
  XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "enzymexla_compile_gpu", "ROCM",
                           kExecuteRocm);
  XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                           "enzymexla_compile_gpu_with_error", "ROCM",
                           kExecuteRocmWithError);
}
