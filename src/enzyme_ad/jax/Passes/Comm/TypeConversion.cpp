#include "TypeConversion.h"
#include "src/enzyme_ad/jax/Dialect/Comm/Dialect.h"

namespace mlir::comm {

Type convertMpiComm(MpiCommType type) {
  return RankedTensorType::get({}, IntegerType::get(type.getContext(), 64));
}

Type convertNcclComm(NcclCommType type) {
  return RankedTensorType::get({}, IntegerType::get(type.getContext(), 64));
}

Type convertMpiOp(MpiOpType type) {
  return RankedTensorType::get({}, IntegerType::get(type.getContext(), 64));
}

Type convertMpiRequest(MpiRequestType type, unsigned requestWidth) {
  return RankedTensorType::get(
      {}, IntegerType::get(type.getContext(), requestWidth));
}

StablehloTypeConverter::StablehloTypeConverter(unsigned requestWidth) {
  addConversion([](Type type) { return type; });
  addConversion(convertMpiComm);
  addConversion(convertNcclComm);
  addConversion(convertMpiOp);
  addConversion([requestWidth](MpiRequestType type) {
    return convertMpiRequest(type, requestWidth);
  });

  // Bridge converted values with users that are not converted (e.g. the casts
  // that carry a request across a `stablehlo.while`), so that
  // `--reconcile-unrealized-casts` can fold them away afterwards.
  auto materializeCast = [](OpBuilder &builder, Type type, ValueRange inputs,
                            Location loc) -> Value {
    return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
        .getResult(0);
  };
  addSourceMaterialization(materializeCast);
  addTargetMaterialization(materializeCast);
}

Type convertCommMpiToNccl(MpiCommType type) {
  return NcclCommType::get(type.getContext());
}

MpiToNcclTypeConverter::MpiToNcclTypeConverter() {
  addConversion([](Type type) { return type; });
  addConversion(convertCommMpiToNccl);
}

} // namespace mlir::comm
