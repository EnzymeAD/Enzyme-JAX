#pragma once

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace mlir {
namespace enzyme {

/// Layouts of a matrix, for the operands of a `JITCallOpBuilder`.
inline constexpr int64_t RowMajor[] = {1, 0};
inline constexpr int64_t ColMajor[] = {0, 1};

class JITCallOpBuilder;

/// Handle to an operand declared on a `JITCallOpBuilder`. It is only valid for
/// that builder and its `JITCallOpBodyBuilder`.
class JITOperand {
public:
  JITOperand() = default;

private:
  friend class JITCallOpBuilder;
  friend class JITCallOpBodyBuilder;

  explicit JITOperand(unsigned index) : index(index) {}

  std::optional<unsigned> index;
};

/// Argument of `JITCallOpBodyBuilder::call`.
using JITCallArg = std::variant<JITOperand, Value>;

/// Builder positioned in the wrapper called by a `jit_call`. Each wrapper
/// argument is a pointer to the buffer of one operand, holding a single batch
/// element if the call is batched.
///
/// The methods below are shorthands for regular MLIR calls, and only affect the
/// wrapper being built.
class JITCallOpBodyBuilder : public ImplicitLocOpBuilder {
public:
  /// Returns the wrapper argument for `operand`.
  Value arg(JITOperand operand);

  /// Create a load of the scalar `operand`. `type` is the LLVM type to load,
  /// such as a pointer that the operand holds as an integer. If null, it is the
  /// type of the operand.
  /// Host-only.
  Value load(JITOperand operand, Type type = {});

  /// Create an integer constant. If `name` is not empty, add `name=value` to
  /// the wrapper name. Wrappers are reused by name, so a `value` that differs
  /// between calls must have a `name`, which must be unique in the wrapper.
  Value imm(Type type, int64_t value, StringRef name = {});

  /// Return the values of the scalar `operands`, in order. Each one is given as
  /// a name, the operand and the LLVM type of the value, such as a pointer that
  /// the operand holds as an integer.
  ///
  /// An `in` operand defined by an integer constant op becomes a constant,
  /// added to the wrapper name as in `imm`. `fetch` returns the values of the
  /// other operands, in order. It is called at most once, and only if there are
  /// any.
  ///
  /// TODO: detect and specialize on non-integer types
  SmallVector<Value> specializeOrFetch(
      ArrayRef<std::tuple<std::string, JITOperand, Type>> operands,
      function_ref<SmallVector<Value>(ArrayRef<std::pair<JITOperand, Type>>)>
          fetch);

  /// Create a stack allocation holding the integer `value`, and return its
  /// address. Each execution allocates, so it should not be used in a loop.
  Value stackSlot(Type type, int64_t value);

  /// Create a call to the function `callee`. If the module does not have it,
  /// `JITCallOpBuilder::create` declares it. Return the result of the call, or
  /// null if `resultType` is null.
  Value call(StringRef callee, ArrayRef<JITCallArg> args, Type resultType = {});

  /// Set an attribute of the wrapper argument for `operand`, or remove it if
  /// `attr` is null.
  void setArgAttr(JITOperand operand, StringRef name, Attribute attr);

  /// Set a discardable attribute of the wrapper. If the call is batched, the
  /// function that loops over the batch does not get it.
  void setWrapperAttr(StringRef name, Attribute attr);

private:
  friend class JITCallOpBuilder;

  JITCallOpBodyBuilder(LLVM::LLVMFuncOp wrapper,
                       const JITCallOpBuilder &callBuilder);

  LLVM::LLVMFuncOp wrapper;
  /// Builder that declares the operands.
  const JITCallOpBuilder &callBuilder;
  /// Names and values to add to the wrapper name.
  SmallVector<std::pair<std::string, int64_t>> specializations;
};

/// Builder for an `enzymexla.jit_call` and the LLVM function that it calls (the
/// wrapper).
///
/// Usage: declare the operands, describe the wrapper with `body`, and then call
/// `create`. For example:
///
///   JITCallOpBuilder jit(rewriter, loc, "wrapper", /*sideEffectFree=*/true);
///   JITOperand n = jit.in(size);
///   JITOperand x = jit.inout(input);
///   jit.body([&](JITCallOpBodyBuilder &body) { body.call("fn", {n, x}); });
///   SmallVector<Value> results = jit.create();
///
/// If `batchShape` is not empty, the wrapper is called once per batch element.
/// Operand types then start with `batchShape`, unless the operand is shared by
/// all batch elements.
///
/// The `layout` of an operand lists its dimensions from fastest to slowest
/// varying, without the batch dimensions. If all layouts are empty, XLA chooses
/// them. Otherwise, the operands with an empty layout are row-major.
///
/// Only `create` modifies the module.
class JITCallOpBuilder {
public:
  /// `wrapperName` identifies the wrapper, together with the named constants of
  /// its body: an existing wrapper with the same name is reused, so the name
  /// must cover everything that changes the body. For example, the name of a
  /// wrapper with the constants `count` and `peer` is
  /// `wrapper[count=5,peer=1]`.
  JITCallOpBuilder(PatternRewriter &rewriter, Location loc,
                   StringRef wrapperName, bool sideEffectFree = false,
                   ArrayRef<int64_t> batchShape = {});

  /// Declare a tensor that the wrapper only reads. If `batch` is not set, it
  /// is shared by all batch elements and its type has no batch dimensions.
  JITOperand in(Value value, ArrayRef<int64_t> layout = {}, bool batch = true);
  // only accepts `bool`, as `{0}` would otherwise convert to `batch` instead of
  // to a layout
  template <typename T, std::enable_if_t<std::is_same_v<T, bool>, int> = 0>
  JITOperand in(Value value, T batch) {
    return in(value, /*layout=*/{}, batch);
  }

  /// Declare a tensor that the wrapper reads and overwrites.
  JITOperand inout(Value value, ArrayRef<int64_t> layout = {});

  /// Declare a tensor that the wrapper only writes. Its elements are
  /// initialized to `init`.
  JITOperand out(RankedTensorType type, int64_t init,
                 ArrayRef<int64_t> layout = {});

  /// Describe the wrapper. `build` runs immediately on a new wrapper, and must
  /// not add its terminator.
  ///
  /// `build` always runs, because the constants that it specializes the wrapper
  /// on are part of the wrapper name. If the module already has a function with
  /// the resulting name, the new wrapper is discarded and that function is
  /// reused, so calls with the same specializations share a wrapper that is
  /// compiled only once. For this reason, `build` must not modify anything
  /// outside of the wrapper.
  ///
  /// All arguments of a new wrapper get `llvm.nofree`. `in` also gets
  /// `llvm.readonly`, and `out` gets `llvm.writeonly`. If the callee breaks any
  /// of these, remove it with `JITCallOpBodyBuilder::setArgAttr`.
  ///
  /// Must be called exactly once, after declaring all operands.
  void body(function_ref<void(JITCallOpBodyBuilder &)> build);

  /// Set a discardable attribute of the `jit_call`.
  void setAttr(StringRef name, Attribute attr);

  /// Create the `jit_call`. If `body` built a new wrapper, first add to the
  /// module the wrapper and a declaration of each function that it calls,
  /// unless the module already has that function.
  ///
  /// Return the results of all `inout` and `out` operands, in declaration
  /// order. Must be called exactly once, after `body`.
  ///
  /// A non-empty batch shape is not supported during dialect conversion.
  SmallVector<Value> create();

  /// Same as above, but only return the results of `operands`, in that order.
  SmallVector<Value> create(ArrayRef<JITOperand> operands);

private:
  friend class JITCallOpBodyBuilder;

  enum class OperandKind { In, InOut, Out };

  struct Operand {
    OperandKind kind;
    /// Tensor passed to the call. Null for `Out`.
    Value value;
    /// Initial contents of an `Out`, for a single batch element.
    ElementsAttr contents;
    /// Empty if not set.
    SmallVector<int64_t> layout;
    /// Whether the type of `value` has the batch dimensions.
    bool hasBatchDims;

    /// Whether a result of the call aliases this operand.
    bool isWritten() const {
      return kind == OperandKind::InOut || kind == OperandKind::Out;
    }
  };

  JITOperand addOperand(Operand operand, RankedTensorType type);

  /// Returns `type` without its leading batch dimensions.
  RankedTensorType removeBatchDims(RankedTensorType type) const;

  /// Move the new wrapper into the module and declare the functions it calls.
  void insertWrapper();

  /// Create a `jit_call` on a single batch element.
  SmallVector<Value> createCall(ValueRange inputs);

  /// Create the `jit_call` for all batch elements.
  SmallVector<Value> createBatchedCall();

  PatternRewriter &rewriter;
  Location loc;
  ModuleOp moduleOp;
  FlatSymbolRefAttr wrapperName;
  bool sideEffectFree;
  SmallVector<int64_t> batchShape;

  SmallVector<Operand> operands;
  /// Type of each operand, for a single batch element.
  SmallVector<RankedTensorType> operandTypes;
  NamedAttrList attributes;

  /// Wrapper to insert into the module. Null if the module already has it.
  OwningOpRef<LLVM::LLVMFuncOp> newWrapper;
  bool hasBody = false;
  bool isCreated = false;
};

} // namespace enzyme
} // namespace mlir
