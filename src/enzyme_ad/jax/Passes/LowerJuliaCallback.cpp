#include "src/enzyme_ad/jax/Passes/Passes.h"

#include "src/enzyme_ad/jax/NoCfiCall.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <cstdint>

#define DEBUG_TYPE "lower-julia-callback"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_LOWERJULIACALLBACKPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;

// The function that the `compile_fn` option points to. Given the `callback_ptr`
// of a `reactant_julia_callback`, it returns the address of the callback
// compiled for `backend`, or 0 if it could not compile one.
using CompileCallbackFn = int64_t (*)(void * /*callback*/,
                                      const char * /*backend*/);

// The name that ReactantExtra/xla_ffi.cpp registers the julia callback of
// `backend` under, or an empty string if it registers none.
static StringRef callbackTarget(StringRef backend, bool hasData) {
  if (backend == "cpu")
    return hasData ? "reactant_julia_host_data_callback"
                   : "reactant_julia_host_callback";
  if (backend == "cuda")
    return hasData ? "reactant_julia_cuda_data_callback"
                   : "reactant_julia_cuda_callback";
  if (backend == "rocm")
    return hasData ? "reactant_julia_rocm_data_callback"
                   : "reactant_julia_rocm_callback";
  return "";
}

namespace {

struct LowerJuliaCallbackPass
    : public enzyme::impl::LowerJuliaCallbackPassBase<LowerJuliaCallbackPass> {
  using Base::Base;

  bool lowerCallback(stablehlo::CustomCallOp call) {
    auto config = dyn_cast_or_null<DictionaryAttr>(call.getBackendConfigAttr());
    Attribute rawData = config ? config.get("callback_data") : nullptr;
    IntegerAttr data;
    if (rawData) {
      data = dyn_cast<IntegerAttr>(rawData);
      if (!data) {
        call.emitError() << "expected an integer callback_data in the backend "
                            "config of a julia callback";
        return false;
      }
    }
    bool hasData = data != nullptr;

    StringRef target = callbackTarget(backend.getValue(), hasData);
    if (target.empty()) {
      call.emitError() << "julia callbacks are not supported on backend '"
                       << backend.getValue() << "'";
      return false;
    }

    if (compile_fn) {
      auto ptr = config ? config.getAs<IntegerAttr>("callback_ptr") : nullptr;
      if (!ptr) {
        call.emitError() << "expected an integer callback_ptr in the backend "
                            "config of a julia callback";
        return false;
      }

      int64_t compiled = enzymexla::noCfiCall(
          reinterpret_cast<CompileCallbackFn>(compile_fn.getValue()),
          reinterpret_cast<void *>(ptr.getInt()), backend.getValue().c_str());
      if (!compiled) {
        call.emitError() << "failed to compile the julia callback for backend '"
                         << backend.getValue() << "'";
        return false;
      }

      Builder builder(call.getContext());
      if (hasData) {
        call.setBackendConfigAttr(builder.getDictionaryAttr({
            builder.getNamedAttr("callback_data", data),
            builder.getNamedAttr("callback_ptr",
                                 builder.getI64IntegerAttr(compiled)),
        }));
      } else {
        call.setBackendConfigAttr(
            builder.getDictionaryAttr(builder.getNamedAttr(
                "callback_ptr", builder.getI64IntegerAttr(compiled))));
      }
    }

    call.setCallTargetName(target);
    return true;
  }

  // Lowers the julia callbacks nested in `op`. Returns false if one failed.
  bool lowerCallbacks(Operation *op) {
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        for (Operation &nested : block) {
          auto call = dyn_cast<stablehlo::CustomCallOp>(&nested);
          if (call && call.getCallTargetName() == "reactant_julia_callback" &&
              !lowerCallback(call))
            return false;
          if (!lowerCallbacks(&nested))
            return false;
        }
      }
    }
    return true;
  }

  void runOnOperation() override {
    if (!lowerCallbacks(getOperation()))
      signalPassFailure();
  }
};

} // namespace
