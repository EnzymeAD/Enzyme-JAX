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

LogicalResult MpiWaitOp::verify() {
  Value buffer = getBuffer();
  Value result = getAliasedBuffer();
  if (static_cast<bool>(buffer) != static_cast<bool>(result))
    return emitOpError(
        "expected buffer operand and aliased buffer result to be either both "
        "present or both absent");
  if (buffer && buffer.getType() != result.getType())
    return emitOpError("expected buffer type ")
           << buffer.getType() << " to match aliased buffer result type "
           << result.getType();
  return success();
}

ParseResult MpiWaitOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand request;
  if (parser.parseOperand(request))
    return failure();

  Type requestType = MpiRequestType::get(parser.getContext());
  if (succeeded(parser.parseOptionalComma())) {
    OpAsmParser::UnresolvedOperand buffer;
    Type bufferType;
    if (parser.parseOperand(buffer) ||
        parser.parseOptionalAttrDict(result.attributes) ||
        parser.parseColonType(bufferType) ||
        parser.resolveOperand(request, requestType, result.operands) ||
        parser.resolveOperand(buffer, bufferType, result.operands))
      return failure();
    result.addTypes(bufferType);
    return success();
  }

  Type parsedRequestType;
  if (parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColonType(parsedRequestType) ||
      parser.resolveOperand(request, parsedRequestType, result.operands))
    return failure();
  return success();
}

void MpiWaitOp::print(OpAsmPrinter &p) {
  p << ' ' << getRequest();
  if (Value buffer = getBuffer()) {
    p << ", " << buffer;
    p.printOptionalAttrDict((*this)->getAttrs());
    p << " : " << buffer.getType();
    return;
  }
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getRequest().getType();
}

LogicalResult MpiWaitallOp::verify() {
  if (getNumOperands() == 0)
    return emitOpError("expected at least one request");

  if (getNumResults() == 0) {
    for (Value operand : getOperands()) {
      if (!isa<MpiRequestType>(operand.getType()))
        return emitOpError("expected all operands to be MPI requests when no "
                           "aliased buffer results are present");
    }
    return success();
  }

  size_t numResults = getNumResults();
  if (getNumOperands() != 2 * numResults)
    return emitOpError("expected one buffer per request, but got ")
           << getNumOperands() << " operands";

  for (Value request : getRequests()) {
    if (!isa<MpiRequestType>(request.getType()))
      return emitOpError("expected request operand to have type ")
             << MpiRequestType::get(getContext()) << ", got "
             << request.getType();
  }
  for (auto [buffer, aliased] :
       llvm::zip_equal(getBuffers(), getResultTypes())) {
    if (buffer.getType() != aliased)
      return emitOpError("expected buffer type ")
             << buffer.getType() << " to match aliased buffer result type "
             << aliased;
  }
  return success();
}

ParseResult MpiWaitallOp::parse(OpAsmParser &parser, OperationState &result) {
  if (succeeded(parser.parseOptionalKeyword("requests"))) {
    SmallVector<OpAsmParser::UnresolvedOperand> requests;
    SmallVector<OpAsmParser::UnresolvedOperand> buffers;
    SmallVector<Type> bufferTypes;
    if (parser.parseEqual() || parser.parseLParen() ||
        parser.parseOperandList(requests) || parser.parseRParen() ||
        parser.parseComma() || parser.parseKeyword("buffers") ||
        parser.parseEqual() || parser.parseLParen() ||
        parser.parseOperandList(buffers) || parser.parseRParen() ||
        parser.parseOptionalAttrDict(result.attributes) ||
        parser.parseColonTypeList(bufferTypes))
      return failure();
    SmallVector<Type> requestTypes(requests.size(),
                                   MpiRequestType::get(parser.getContext()));
    if (parser.resolveOperands(requests, requestTypes, parser.getNameLoc(),
                               result.operands) ||
        parser.resolveOperands(buffers, bufferTypes, parser.getNameLoc(),
                               result.operands))
      return failure();
    result.addTypes(bufferTypes);
    return success();
  }

  SmallVector<OpAsmParser::UnresolvedOperand> requests;
  SmallVector<Type> requestTypes;
  if (parser.parseOperandList(requests) ||
      parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColonTypeList(requestTypes) ||
      parser.resolveOperands(requests, requestTypes, parser.getNameLoc(),
                             result.operands))
    return failure();
  return success();
}

void MpiWaitallOp::print(OpAsmPrinter &p) {
  if (getNumResults() > 0) {
    p << " requests = (" << getRequests() << "), buffers = (" << getBuffers()
      << ")";
    p.printOptionalAttrDict((*this)->getAttrs());
    p << " : " << getBuffers().getTypes();
    return;
  }
  p << ' ' << getRequests();
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getRequests().getTypes();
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
