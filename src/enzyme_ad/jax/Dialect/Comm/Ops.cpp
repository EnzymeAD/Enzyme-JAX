#include "Ops.h"
#include "Dialect.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::comm;

#define GET_OP_CLASSES
#include "src/enzyme_ad/jax/Dialect/Comm/MPIOps.cpp.inc"

#define GET_OP_CLASSES
#include "src/enzyme_ad/jax/Dialect/Comm/NCCLOps.cpp.inc"

OpFoldResult MpiConstantOp::fold(FoldAdaptor adaptor) { return getValueAttr(); }

LogicalResult MpiWaitallOp::verify() {
  if (getRequesteds().empty())
    return emitOpError("expected at least one request");

  if (getRequesteds().size() != getBuffers().size())
    return emitOpError("expected one result per request, but got ")
           << getBuffers().size() << " results for " << getRequesteds().size()
           << " requests";

  for (auto [i, requested, buffer] :
       llvm::enumerate(getRequesteds(), getBuffers())) {
    auto bufferType =
        cast<MpiRequestedType>(requested.getType()).getBufferType();
    if (buffer.getType() != bufferType)
      return emitOpError("expected result #")
             << i << " to be " << bufferType << ", but got "
             << buffer.getType();
  }

  return success();
}

LogicalResult NcclGroupOp::verify() {
  // `getBody()` is provided by SingleBlockImplicitTerminator.
  auto yield = cast<NcclYieldOp>(getBody()->getTerminator());
  if (!llvm::equal(yield.getValues().getTypes(), getResultTypes()))
    return emitOpError("expected yielded types ")
           << TypeRange(yield.getValues().getTypes())
           << " to match result types " << TypeRange(getResultTypes());
  // Which ops may appear in the body is left to the lowerings: during
  // legalize-mpi-to-nccl the body transiently holds comm.mpi ops.
  return success();
}
