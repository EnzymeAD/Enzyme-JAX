#ifndef ENZYME_AD_JAX_DIALECT_TESSERA_OPS_TD
#define ENZYME_AD_JAX_DIALECT_TESSERA_OPS_TD

include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

include "Dialect.td"

//===----------------------------------------------------------------------===//
// DefineOp
//===----------------------------------------------------------------------===//

def DefineOp : TesseraOp<"define", [
  AffineScope, AutomaticAllocationScope,
  SymbolName, SymbolVisibility, FunctionOpInterface, IsolatedFromAbove,
  OpAsmOpInterface
]> {
  let summary = "define operation";
  let description = [{
    The 'tessera.define' operation represents a custom operation defined by the user, 
    defining its signature, attributes, and body, similar to the FuncOp in the Func Dialect.
  }];

  let arguments = (ins SymbolNameAttr:$sym_name,
                       TypeAttrOf<FunctionType>:$function_type,
                       ArrayAttr:$argModes,
                       BoolAttr:$pure,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs,
                       OptionalAttr<ArrayAttr>:$devModes
                  );
  let regions = (region AnyRegion:$body);

  let builders = [OpBuilder<(ins
    "StringRef":$name, "FunctionType":$type,
    "ArrayAttr":$argModes,
    "bool":$pure,
    CArg<"StringAttr", "{}">:$sym_visibility,
    CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs,
    CArg<"ArrayRef<DictionaryAttr>", "{}">:$argAttrs)
  >];
  let extraClassDeclaration = [{
    /// Create a deep copy of this function and all of its blocks, remapping any
    /// operands that use values outside of the function using the map that is
    /// provided (leaving them alone if no entry is present). If the mapper
    /// contains entries for function arguments, these arguments are not
    /// included in the new function. Replaces references to cloned sub-values
    /// with the corresponding value that is copied, and adds those mappings to
    /// the mapper.
    DefineOp clone(IRMapping &mapper);
    DefineOp clone();

    /// Clone the internal blocks and attributes from this function into dest.
    /// Any cloned blocks are appended to the back of dest. This function
    /// asserts that the attributes of the current function and dest are
    /// compatible.
    void cloneInto(DefineOp dest, IRMapping &mapper);

    ::mlir::Attribute getSretAttr();

    // A "lifted" argument is one the call site dereferences, so that
    // tessera.call carries the pointee as an SSA value instead of the pointer.
    // That is what makes an argument nameable in a PDL rewrite rule: PDL
    // matches SSA def-use edges and cannot see dependencies carried through
    // memory, so an argument only participates in rewriting once lifted.
    //
    // Each entry is either UnitAttr (not lifted -- a plain scalar, or a
    // pointer deliberately passed through opaquely) or a DictionaryAttr:
    //   type : TypeAttr -- the pointee type, stored exactly once
    //   dir  : ArgDirectionAttr -- enum representing "in", "out", or "inout"
    //
    // The direction records what the callee does to the pointee, which
    // determines the shape of the call:
    //   in    -- callee reads it. Takes an operand slot carrying the value
    //            loaded at the call site; contributes no result.
    //   out   -- callee only writes it. Takes no operand slot (supplying one
    //            would load uninitialized memory and pass undef); contributes
    //            a trailing result.
    //   inout -- callee reads and writes. Takes an operand slot carrying the
    //            incoming value AND contributes a trailing result (e.g. MPFR's
    //            rop).
    ::mlir::ArrayRef<Attribute> getArgModeEntries();

    // The pointee type of a lifted argument, or null if it is not lifted.
    ::mlir::Type getArgLiftedType(unsigned argIdx);

    // True if this argument is lifted into the value domain at all.
    bool isLiftedArg(unsigned argIdx);

    // True if the callee reads the pointee (dir is "in" or "inout"). Such an
    // argument consumes a tessera.call operand slot carrying the loaded value.
    bool argIsRead(unsigned argIdx);

    // True if the callee writes the pointee (dir is "out" or "inout"). Such an
    // argument contributes a trailing tessera.call result.
    bool argIsWritten(unsigned argIdx);

    // Number of arguments the callee writes, i.e. how many trailing results
    // tessera.call adds beyond the callee's natural (function_type) results.
    unsigned getNumWrittenArgs();

    // The pointee type the callee takes this operand through: an LLVM byVal
    // attribute if present, otherwise the arg's lifted type, or null if the
    // callee takes the operand directly. Indexed by tessera.call operand position.
    // Operands with a pointee type were loaded from memory when entering
    // tessera.call and must be reconstructed into memory when leaving it.
    ::mlir::Type getCallOperandPointeeType(unsigned callOperandIdx);

    // Number of operands tessera.call should have for this callee: every
    // sret-excluded argument, minus the pure-output ("out") ones.
    unsigned getNumCallOperands();

    // The raw argument index (sret included) that a tessera.call operand
    // position corresponds to, or none if the position is out of range. The
    // two diverge whenever the callee has an sret or a write-only argument.
    std::optional<unsigned> getArgIndexForCallOperand(unsigned callOperandIdx);

    // The result types a tessera.call to this callee has: the sret pointee
    // alone, or else one leading result per written argument (in argument
    // order) followed by the natural function_type results.
    ::llvm::SmallVector<::mlir::Type> getCallResultTypes();

    // Which argument a tessera.call result carries back: the argModes index
    // (sret-exclusive) of the written argument it holds, or none when it is the
    // callee's own return value (or its sret).
    std::optional<unsigned> getWrittenArgForCallResult(unsigned callResultIdx);

    // The tessera.call operand position an argument (argModes index,
    // sret-exclusive) is passed at, or none for a write-only argument, which
    // has no operand. The inverse of getArgIndexForCallOperand, less the sret.
    std::optional<unsigned> getCallOperandForArg(unsigned argIdx);

    // How the GPU version of a callee uses a pointer argument:
    // dev=in copies the memory to the device before the call,
    // dev=out copies it back to the host after, and dev=inout does
    // both. Like argModes, devModes has one entry per sret-excluded
    // argument: UnitAttr (stays on the host) or an ArgDirectionAttr.
    std::optional<ArgDirection> getDevMode(unsigned argIdx);

    // True if the callee needs this argument's memory on the device.
    bool isDevArg(unsigned argIdx);

    //===------------------------------------------------------------------===//
    // FunctionOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Returns the region on the current operation that is callable. This may
    /// return null in the case of an external callable object, e.g. an external
    /// function.
    ::mlir::Region *getCallableRegion() { return isExternal() ? nullptr : &getBody(); }

    /// Returns the argument types of this function.
    ArrayRef<Type> getArgumentTypes() { return getFunctionType().getInputs(); }

    /// Returns the result types of this function.
    ArrayRef<Type> getResultTypes() { return getFunctionType().getResults(); }

    /// Returns the argument attribute at the given index, accounting for the
    /// sret argument offset if present.
    ::mlir::Attribute getArgAttr(unsigned index, mlir::StringAttr name);
    ::mlir::Attribute getArgAttr(unsigned index, llvm::StringRef name);

    //===------------------------------------------------------------------===//
    // SymbolOpInterface Methods
    //===------------------------------------------------------------------===//

    bool isDeclaration() { return isExternal(); }

  }];
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// CallOp
//===----------------------------------------------------------------------===//

def CallOp : TesseraOp<"call",
    [CallOpInterface, MemRefsNormalizable,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "call operation";
  let description = [{
    The 'tessera.call' operation represents a call to the custom operation defined by the user.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<AnyType>:$operands,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );

  let results = (outs Variadic<AnyType>);

  let assemblyFormat = [{
    $callee `(` $operands `)` prop-dict attr-dict `:` functional-type($operands, results)
  }];
  
  let builders = [
    OpBuilder<(ins "DefineOp":$callee, CArg<"ValueRange", "{}">:$operands), [{
      $_state.addOperands(operands);
      $_state.addAttribute("callee", SymbolRefAttr::get(callee));
      $_state.addTypes(callee.getFunctionType().getResults());
    }]>,
    OpBuilder<(ins "SymbolRefAttr":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$operands), [{
      $_state.addOperands(operands);
      $_state.addAttribute("callee", callee);
      $_state.addTypes(results);
    }]>,
    OpBuilder<(ins "StringAttr":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$operands), [{
      build($_builder, $_state, SymbolRefAttr::get(callee), results, operands);
    }]>,
    OpBuilder<(ins "StringRef":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$operands), [{
      build($_builder, $_state, StringAttr::get($_builder.getContext(), callee),
            results, operands);
    }]>];

  let extraClassDeclaration = [{
    FunctionType getCalleeType();

    /// Get the argument operands to the called function.
    operand_range getArgOperands() {
      return {arg_operand_begin(), arg_operand_end()};
    }

    MutableOperandRange getArgOperandsMutable() {
      return getOperandsMutable();
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    /// Return the callee of this operation.
    CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<SymbolRefAttr>("callee");
    }

    /// Set the callee for this operation.
    void setCalleeFromCallable(CallInterfaceCallable callee) {
      (*this)->setAttr("callee", cast<SymbolRefAttr>(callee));
    }
  }];

}

//===----------------------------------------------------------------------===//
// ReturnOp
//===----------------------------------------------------------------------===//

def ReturnOp : TesseraOp<"return", [Pure, HasParent<"DefineOp">, ReturnLike, Terminator]> {
  let summary = "return operation";
  let description = [{
    The 'tessera.return' operation represents a custom return operation defined by the user.
  }];

  let arguments = (ins Variadic<AnyType>:$operands);

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// GuardOp
//===----------------------------------------------------------------------===//

def GuardOp : TesseraOp<"guard", [SingleBlock]> {
  let summary = "A rewrite predicated on a property that is not known statically";
  let description = [{
    The 'tessera.guard' operation holds the two outcomes of a conditional
    optimization rule whose condition could not be proven at compile time: the
    specialized rewrite in its first region, and the original computation in its
    second. It is produced by `tessera-apply-pdl` and consumed by
    `tessera-lower-guards`, which synthesizes code testing `cond` and replaces
    the whole operation with a branch between the two regions.

    `cond` is the condition text from the optimization rule. The variables it
    names are resolved positionally through `argNames`, which runs parallel to
    `args`: the value that `cond` calls `argNames[i]` is `args[i]`. Keeping the
    condition as text rather than as encoded operands is what lets a guard be
    read back at a glance in a test.

    The op deliberately declares no memory effects, so it is never speculated or
    eliminated on the assumption that its regions are pure -- they generally
    contain calls that are not.

    Example:
```mlir
    %r = tessera.guard "symmetric(x)" args(%m) {argNames = ["x"]} : (i512) -> f32 {
      %s = tessera.call @lib.symmetric_foo(%m) : (i512) -> f32
      tessera.yield %s : f32
    } else {
      %o = tessera.call @lib.foo(%m) : (i512) -> f32
      tessera.yield %o : f32
    }
```
  }];

  let arguments = (ins StrAttr:$cond,
                       ArrayAttr:$argNames,
                       Variadic<AnyType>:$args);
  let results = (outs Variadic<AnyType>);
  let regions = (region SizedRegion<1>:$thenRegion,
                        SizedRegion<1>:$elseRegion);

  let assemblyFormat = [{
    $cond `args` `(` $args `)` `{` `argNames` `=` $argNames `}` attr-dict `:` functional-type($args, results)
    $thenRegion `else` $elseRegion
  }];

  let extraClassDeclaration = [{
    /// Return the value that `cond` refers to by `name`, or a null Value when
    /// the condition names something this guard does not carry.
    ::mlir::Value getArgForName(::llvm::StringRef name);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// YieldOp
//===----------------------------------------------------------------------===//

def YieldOp : TesseraOp<"yield", [Pure, HasParent<"GuardOp">, ReturnLike,
                                  Terminator]> {
  let summary = "yield operation";
  let description = [{
    The 'tessera.yield' operation terminates a region of a 'tessera.guard' and
    supplies that branch's values as the results of the guard.
  }];

  let arguments = (ins Variadic<AnyType>:$operands);

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// OptimizationOp
//===----------------------------------------------------------------------===//

def OptimizationOp : TesseraOp<"optimization", []> {
  let summary = "A tessera optimization rule";
  let description = [{
    The 'tessera.optimization' operation represents a single optimization rule defined by the user in string form.

    Example: 
```mlir
    tessera.optimization "inv(inv(x)) -> x"
```
  }];

  let arguments = (ins StrAttr:$rule);
  let results = (outs);

  let assemblyFormat = "$rule attr-dict";
}

//===----------------------------------------------------------------------===//
// OptimizationsOp
//===----------------------------------------------------------------------===//

def OptimizationsOp : TesseraOp<"optimizations", [NoTerminator]> {
  let summary = "A set of tessera optimization rules";
  let description = [{
    The 'tessera.optimizations' operation groups multiple optimization rules into a single container.
    It is not Pure, so it isn't removed as dead before parse-optimization-rules, which consumes it.

    Example: 
```mlir
    tessera.optimizations {
      tessera.optimization "inv(inv(x)) -> x"
      tessera.optimization "mag(-x,y,z) -> mag(x,y,z)"
    }
```
  }];

  let arguments = (ins);
  let results = (outs);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = "$body attr-dict";
}

//===----------------------------------------------------------------------===//
// ToDeviceOp
//===----------------------------------------------------------------------===//

def ToDeviceOp : TesseraOp<"to_device", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "copy host memory to a new device buffer";
  let description = [{
    The 'tessera.to_device' operation allocates 'bytes' bytes of device memory, copies 'bytes'
    bytes from 'host' into it, and returns the device pointer. The result is null when 'bytes'
    is 0. The buffer is freed by 'tessera.free_device'.

    ```mlir
    %dev = tessera.to_device %host, %bytes : (!llvm.ptr, i64) -> !llvm.ptr
    ```
  }];

  let arguments = (ins LLVM_AnyPointer:$host, I64:$bytes);
  let results = (outs LLVM_AnyPointer:$dev);

  let assemblyFormat = "$host `,` $bytes attr-dict `:` functional-type(operands, results)";
}

//===----------------------------------------------------------------------===//
// FromDeviceOp
//===----------------------------------------------------------------------===//

def FromDeviceOp : TesseraOp<"from_device", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "copy device memory back to host";
  let description = [{
    The 'tessera.from_device' operation copies 'bytes' bytes from the device buffer 'dev', made by
    'tessera.to_device', to host. Does nothing when 'bytes' is 0.

    ```mlir
    tessera.from_device %host, %dev, %bytes : !llvm.ptr, !llvm.ptr, i64
    ```
  }];

  let arguments = (ins LLVM_AnyPointer:$host, LLVM_AnyPointer:$dev, I64:$bytes);
  let results = (outs);

  let assemblyFormat = "$host `,` $dev `,` $bytes attr-dict `:` type(operands)";
}

//===----------------------------------------------------------------------===//
// FreeDeviceOp
//===----------------------------------------------------------------------===//

def FreeDeviceOp : TesseraOp<"free_device", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "free device memory";
  let description = [{
    The 'tessera.free_device' operation frees a device buffer made by 'tessera.to_device'.
    Does nothing when 'dev' is null.

    ```mlir
    tessera.free_device %dev : !llvm.ptr
    ```
  }];

  let arguments = (ins LLVM_AnyPointer:$dev);
  let results = (outs);

  let assemblyFormat = "$dev attr-dict `:` type($dev)";
}

//===----------------------------------------------------------------------===//
// EquivalenceOp
//===----------------------------------------------------------------------===//

def EquivalenceOp : TesseraOp<"equivalent_to", [Pure, NoTerminator]> {
  let summary = "equivalence operation";
  let description = [{
    The 'tessera.equivalent_to' operation is region containing functions that
    are all equivalent to one another, matching CPU routines with GPU routines.
    It also contains variants, such as functions that perform the same operation
    but on different kinds of arguments, like symmetric vs non-symmetric matrices.
  }];

  let arguments = (ins);
  let results = (outs);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = "$body attr-dict";
}

def ShapeOp : TesseraOp<"shape", [Pure]> {
  let summary = "describe data shape";
  let arguments = (ins
    AnyMemRef:$data,
    TesseraDataLayoutAttr:$layout,
    I64ArrayAttr:$dimensions
  );
  let assemblyFormat = "$data $layout $dimensions attr-dict `:` type($data)";
  let hasVerifier = 1;
}

#endif // ENZYME_AD_JAX_DIALECT_TESSERA_OPS_TD
