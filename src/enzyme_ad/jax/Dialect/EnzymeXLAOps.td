//===- EnzymeXLAOps.td - EnzymeXLA dialect ops ------------------*- tablegen
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_OPS
#define ENZYMEXLA_OPS

include "Enzyme/MLIR/Dialect/Dialect.td"
include "Enzyme/MLIR/Interfaces/OffsetViewInterface.td"
include "Dialect.td"
include "EnzymeXLAAttrs.td"

include "mlir/IR/BuiltinAttributes.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/MemorySlotInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "stablehlo/dialect/Base.td"
include "mlir/Dialect/GPU/IR/GPUBase.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def TensorI64
    : Type<CPred<"::llvm::isa<::mlir::TensorType>($_self) && "
                 "::llvm::cast<::mlir::TensorType>($_self).getShape().size() "
                 "== 0 && "
                 "::llvm::cast<::mlir::TensorType>($_self).getElementType()."
                 "isSignlessInteger(64)">,
           "tensor<i64>", "::mlir::TensorType">,
      BuildableType<"RankedTensorType::get({}, $_builder.getIntegerType(64))">;

def TensorFloat
    : Type<CPred<"::llvm::isa<::mlir::TensorType>($_self) && "
                 "::llvm::cast<::mlir::TensorType>($_self).getShape().size() "
                 "== 0 && "
                 "(::llvm::isa<::mlir::FloatType>(::llvm::cast<::mlir::"
                 "TensorType>($_self).getElementType()) || "
                 " (::llvm::isa<::mlir::ComplexType>(::llvm::cast<::mlir::"
                 "TensorType>($_self).getElementType()) && "
                 "  "
                 "::llvm::isa<::mlir::FloatType>(::llvm::cast<::mlir::"
                 "ComplexType>(::llvm::cast<::mlir::TensorType>($_self)."
                 "getElementType()).getElementType())))">,
           "tensor<float or complex<float> scalar>", "::mlir::TensorType">;

def TensorFloatAnyRank
  : Type<CPred<"::llvm::isa<::mlir::TensorType>($_self) && "
               "::llvm::isa<::mlir::FloatType>(::llvm::cast<::mlir::"
               "TensorType>($_self).getElementType())">,
           "tensor with floating-point element type", "::mlir::TensorType">;

def KernelCallOp : EnzymeXLA_Op<"kernel_call", [
  AttrSizedOperandSegments, DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  DeclareOpInterfaceMethods<CallOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Kernel Call operation";

  let arguments = (ins
    SymbolRefAttr:$fn,
    TensorI64:$gridx,
    TensorI64:$gridy,
    TensorI64:$gridz,
    TensorI64:$blockx,
    TensorI64:$blocky,
    TensorI64:$blockz,
    TensorI64:$shmem,
    Optional<TensorI64>:$clusterx,
    Optional<TensorI64>:$clustery,
    Optional<TensorI64>:$clusterz,
    Variadic<AnyType>:$inputs,
    DefaultValuedStrAttr<StrAttr, "">:$backend_config,
    OptionalAttr<AnyAttr>:$operand_layouts,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs,
    DefaultValuedOptionalAttr<
        ArrayAttr, "{}">:$output_operand_aliases,
    OptionalAttr<UnitAttr>:$xla_side_effect_free
  );

  let results = (outs Variadic<AnyType>);

  let assemblyFormat = [{
    $fn
    ( `clusters` `in` `(` $clusterx^ `,` $clustery `,` $clusterz `)` )?
    `blocks` `in` `(` $gridx `,` $gridy `,` $gridz `)`
    `threads` `in` `(` $blockx `,` $blocky `,` $blockz `)`
    `shmem` `=` $shmem ` `
    `(` $inputs `)`
    prop-dict attr-dict `:` functional-type($inputs, results)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def MemcpyOp : EnzymeXLA_Op<"memcpy"> {

  let summary = "GPU memcpy operation";

  let description = [{
    The `gpu.memcpy` operation copies the content of one memref to another.

    The op does not execute before all async dependencies have finished
    executing.

    If the `async` keyword is present, the op is executed asynchronously (i.e.
    it does not block until the execution has finished on the device). In
    that case, it returns a !gpu.async.token.

    Example:

    ```mlir
    %token = gpu.memcpy async [%dep] %dst, %src : memref<?xf32, 1>, memref<?xf32>
    ```
  }];

  let arguments = (ins Variadic<GPU_AsyncToken>:$asyncDependencies,
                   Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$target,
                   Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$source,
		   Index:$size
		);
  let results = (outs Optional<GPU_AsyncToken>:$asyncToken);

  let assemblyFormat = [{
    custom<AsyncDependencies>(type($asyncToken), $asyncDependencies)
    $target`,` $source `,` $size `:` type($target)`,` type($source) attr-dict
  }];
  let hasFolder = 1;
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def MemsetOp : EnzymeXLA_Op<"memset"> {
  let summary = "GPU memset operation";

  let description = [{
    The `enzymexla.memset` operation fills the content of a memref with a value.
  }];

  let arguments = (ins Variadic<GPU_AsyncToken>:$asyncDependencies,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$target, AnyType:$value,
      Index:$count);
  let results = (outs Optional<GPU_AsyncToken>:$asyncToken);

  let assemblyFormat = [{
    custom<AsyncDependencies>(type($asyncToken), $asyncDependencies)
    $target`,` $value `,` $count `:` type($target)`,` type($value) attr-dict
  }];
}

def Memcpy2DOp : EnzymeXLA_Op<"memcpy2d"> {
  let summary = "GPU memcpy2D operation";

  let description = [{
    The `enzymexla.memcpy2d` operation copies a 2D region from one memref to another.
  }];

  let arguments = (ins Variadic<GPU_AsyncToken>:$asyncDependencies,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$target, Index:$dpitch,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$source, Index:$spitch,
      Index:$width, Index:$height);
  let results = (outs Optional<GPU_AsyncToken>:$asyncToken);

  let assemblyFormat = [{
    custom<AsyncDependencies>(type($asyncToken), $asyncDependencies)
    $target`,` $dpitch `,` $source `,` $spitch `,` $width `,` $height `:` type($target)`,` type($source) attr-dict
  }];
  let hasCanonicalizer = 1;
}

def JITCallOp: EnzymeXLA_Op<"jit_call", [DeclareOpInterfaceMethods<SymbolUserOpInterface>, DeclareOpInterfaceMethods<CallOpInterface>, DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "JIT Call operation";

  let arguments = (ins
    SymbolRefAttr:$fn,
    Variadic<AnyType>:$inputs,
    DefaultValuedStrAttr<StrAttr, "">:$backend_config,
    OptionalAttr<AnyAttr>:$operand_layouts,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs,
    DefaultValuedOptionalAttr<
        ArrayAttr, "{}">:$output_operand_aliases,
    OptionalAttr<UnitAttr>:$xla_side_effect_free
  );

  let results = (outs Variadic<AnyType>);

  let assemblyFormat = [{
    $fn ` ` `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, results)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def JITRegionOp : EnzymeXLA_Op<"jit_region", [
  AffineScope,
  AutomaticAllocationScope,
  RecursiveMemoryEffects,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  SingleBlockImplicitTerminator<"enzymexla::JITRegionYieldOp">
]> {
  let summary = "Region bridging immutable tensors to mutable memrefs";
  let description = [{
    Runs its single block on mutable buffers holding the values of its tensor
    inputs. The block has one memref argument per input, with the input's
    shape and element type; on entry it holds the input's contents. The block
    may read and write these buffers freely: the input tensors are values and
    are never modified.

    Each result holds the contents of one of the buffers when the block exits,
    and has the type of the corresponding input. As for `jit_call`, every
    result maps to an input through an entry of `output_operand_aliases`: the
    result `output_tuple_indices[0]` (or the only result, with empty
    `output_tuple_indices`) is read from the buffer of the input
    `operand_index`. The buffer of an input is read by at most one result.

    `operand_attrs` and `result_attrs`, if present, hold one dictionary of
    attributes per input and per result respectively. `arg_attrs`, if present,
    holds one dictionary of attributes per block argument, like the argument
    attributes of a function: e.g. `llvm.readonly` states that the block never
    writes the buffer.

    The body is an affine scope and an automatic allocation scope, as the body
    of a function is: its arguments are valid affine symbols, and its allocas
    are freed when it exits.

    Example:

    ```mlir
    %r:2 = "enzymexla.jit_region"(%a, %b) <{
      output_operand_aliases = [
        #stablehlo.output_operand_alias<output_tuple_indices = [0],
                                        operand_index = 0,
                                        operand_tuple_indices = []>,
        #stablehlo.output_operand_alias<output_tuple_indices = [1],
                                        operand_index = 1,
                                        operand_tuple_indices = []>
      ]
    }> ({
    ^bb0(%ma: memref<4xf32, 1>, %mb: memref<4xf32, 1>):
      ...
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    ```
  }];

  let arguments = (ins
    Variadic<HLO_Tensor>:$inputs,
    OptionalAttr<AnyAttr>:$operand_layouts,
    OptionalAttr<DictArrayAttr>:$operand_attrs,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$result_attrs,
    DefaultValuedOptionalAttr<
        ArrayAttr, "{}">:$output_operand_aliases,
    OptionalAttr<UnitAttr>:$xla_side_effect_free
  );
  let results = (outs Variadic<HLO_Tensor>);
  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    Block *getBodyBlock() { return &getBody().front(); }

    // The index of the input whose buffer the result `resultIndex` is read
    // from.
    unsigned getAliasedInputIndex(unsigned resultIndex);

    // The result read from the buffer of the input `inputIndex`, if any.
    OpResult getAliasingResult(unsigned inputIndex);

    // The output_operand_aliases of a jit_region whose result `i` is read
    // from the buffer of the input `inputIndices[i]`.
    static ArrayAttr buildOutputOperandAliases(MLIRContext *context,
                                               ArrayRef<int64_t> inputIndices);
  }];

  let hasVerifier = 1;
  let hasRegionVerifier = 1;
  let hasCanonicalizer = 1;
}

def JITRegionYieldOp : EnzymeXLA_Op<"jit_region_yield", [
  Pure, ReturnLike, Terminator, HasParent<"JITRegionOp">
]> {
  let summary = "Terminator of a jit_region";
  let assemblyFormat = "attr-dict";
}

def GetStreamOp : EnzymeXLA_Op<"get_stream", [Pure]> {
  let summary = "Get current execution stream within a jit_call operation";
  let description = [{
  }];
  let results = (outs AnyType:$result);
}


def GPUOccupancyOp : EnzymeXLA_Op<"gpu_occupancy", [Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let arguments = (ins
	SymbolRefAttr:$fn,
	AnyType:$blockSize,
	AnyType:$dynamicSMemSize,
	AnyType:$flags
);
  let results = (outs AnyType : $result);
}

def GPUKernelAddressOp : EnzymeXLA_Op<"gpu_kernel_address", [Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let arguments = (ins
	SymbolRefAttr:$fn
  );
  let results = (outs AnyType : $result);
}

def GPUWrapperOp : EnzymeXLA_Op<"gpu_wrapper", [
  DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getSuccessorInputs"]>,
  RecursiveMemoryEffects,
  AffineScope,
  AutomaticAllocationScope,
  SingleBlockImplicitTerminator<"enzymexla::PolygeistYieldOp">]> {
  let arguments = (ins Variadic<Index>:$blockDims);
  let summary = "Indicates the region contained must be executed on the GPU";
  let description = [{
    The optional arguments to this operation are suggestions about what block
    dimensions this gpu kernel should have - usually taken f rom kernel
      launch params
}];
let results = (outs Index : $result);
let regions = (region SizedRegion<1> : $region);
let skipDefaultBuilders = 1;
let builders = [OpBuilder<(ins "ValueRange" : $blockSizes)>, OpBuilder<(ins)>];
}

def TempAllocOp : EnzymeXLA_Op<"temp_alloc", [Symbol, SymbolName, SymbolVisibility, HasParent<"ModuleOp">]> {
  let summary = "declare a module-owned persistent XLA allocation";
  let description = [{
    Declares uninitialized, statically shaped device storage allocated when
    the module is initialized and freed when it is finalized. The declaration
    must be private. Uses retrieve the allocation with `get_global_temp`;
    accessing it does not allocate new storage.

    The allocation belongs to the module's XLA runtime. Its contents are
    mutable and shared by all uses, so callers must synchronize overlapping
    accesses. The first write and subsequent updates remain explicit copies.
    This operation does not move copies or computations across calls or loops.
    Lowering currently requires an XLA backend and C-style memrefs.

    Example:
    ```mlir
    enzymexla.temp_alloc "private" @bound : memref<i32, 1>
    ```
  }];
  let arguments = (ins SymbolNameAttr:$sym_name,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       TypeAttrOf<AnyMemRef>:$type);
  let assemblyFormat = "($sym_visibility^)? $sym_name `:` $type attr-dict";
  let hasVerifier = 1;
}

def GetGlobalTempOp : EnzymeXLA_Op<"get_global_temp", [
    Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "retrieve a persistent XLA allocation";
  let description = [{
    Returns the storage owned by a `temp_alloc` declaration. Repeated accesses
    to the same symbol alias the same allocation; this operation is not an
    allocation. The returned reference is borrowed and must not be freed or
    used beyond the lifetime of the owning module's XLA runtime.

    The allocation handle is stable even when the XLA runtime replaces the
    underlying PJRT buffer after execution. Its contents are not constant.
  }];
  let arguments = (ins FlatSymbolRefAttr:$name);
  let results = (outs AnyStaticShapeMemRef:$result);
  let assemblyFormat = "$name `:` type($result) attr-dict";
}

def XLAWrapperOp : EnzymeXLA_Op<"xla_wrapper", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  DeclareOpInterfaceMethods<CallOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "XLA Call operation";
  let description = [{
    Calls a raised function whose input/output pairs represent device buffers.
    The corresponding function result replaces each buffer's contents. Trailing
    specialized scalar inputs are compile-time values rather than device buffers.
  }];

  let arguments = (ins SymbolRefAttr:$fn, Variadic<AnyType>:$inputs,
      OptionalAttr<DictArrayAttr>:$arg_attrs,
      OptionalAttr<DictArrayAttr>:$res_attrs,
      // How many trailing inputs are scalars the runtime specializes the
      // executable over, injected as compile-time constants per distinct value.
      DefaultValuedAttr<I64Attr, "0">:$num_specialized);

  let assemblyFormat = [{
    $fn ` ` `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, results)
  }];

  let hasCanonicalizer = 1;
}

def GPUErrorOp : EnzymeXLA_Op<"gpu_error", [
  RecursiveMemoryEffects,
  SingleBlockImplicitTerminator<"enzymexla::PolygeistYieldOp">]>,
  Arguments<(ins)> {
  let summary = "Gets the error returned by the gpu operation inside";
  // TODO should be i32, not index
  let results = (outs Index : $result);
  let regions = (region SizedRegion<1>:$region);
  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins)>];

}

def NoopOp
    : EnzymeXLA_Op<"noop",
                   [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Noop for preventing folding or transformations";
  let arguments = (ins Variadic<Index>:$blockDims);
  let skipDefaultBuilders = 1;
  let builders = [
      OpBuilder<(ins "ValueRange":$indices)>];
  let description = [{}];
}


def GPUBlockOp : EnzymeXLA_Op<"gpu_block", [
  RecursiveMemoryEffects,
  SingleBlockImplicitTerminator<"enzymexla::PolygeistYieldOp">]> {
  let arguments = (ins Index:$blockIndexX, Index:$blockIndexY, Index:$blockIndexZ);
  let summary = "Wraps a GPU kernel block to prevent restructuring";
  let regions = (region SizedRegion<1>:$region);
}

def GPUThreadOp : EnzymeXLA_Op<"gpu_thread", [
  RecursiveMemoryEffects,
  SingleBlockImplicitTerminator<"enzymexla::PolygeistYieldOp">]> {
  let arguments = (ins Index:$threadIndexX, Index:$threadIndexY, Index:$threadIndexZ);
  let summary = "Wraps a GPU kernel thread to prevent restructuring";
  let regions = (region SizedRegion<1>:$region);
}

def BarrierOp
    : EnzymeXLA_Op<"barrier",
                   [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {

  let arguments = (ins Variadic<Index>:$indices);
  let summary = "barrier for parallel loops";
  let description = [{}];
  let hasCanonicalizer = true;
}

def PolygeistYieldOp : EnzymeXLA_Op<"polygeist_yield", [Pure, ReturnLike, Terminator]> {
    //ParentOneOf<["AlternativesOp", "GPUWrapperOp", "GPUErrorOp", "GPUBlockOp", "GPUThreadOp"]>]> {
  let summary = "Polygeist ops terminator";
}

def StreamToTokenOp : EnzymeXLA_Op<"stream2token", [
  Pure
]> {
  let summary = "Extract an async stream from a cuda stream";

  let arguments = (ins AnyType : $source);
  let results = (outs AnyType : $result);
}

def GPUStreamCreateOp : EnzymeXLA_Op<"gpu_stream_create"> {
  let summary = "Create a non-blocking GPU stream";
  let description = [{
    Returns the stream, or null if a runtime error is pending or creation
    fails.
  }];
  let results = (outs LLVM_AnyPointer:$stream);
  let assemblyFormat = "attr-dict `:` type($stream)";
}

def GPUStreamSynchronizeOp : EnzymeXLA_Op<"gpu_stream_synchronize"> {
  let summary = "Wait until all work on a stream has finished";
  let description = [{
    Ignores the runtime status. An error stays pending for the program.
  }];
  let arguments = (ins LLVM_AnyPointer:$stream);
  let assemblyFormat = "$stream attr-dict `:` type($stream)";
}

def GPUStreamDestroyOp : EnzymeXLA_Op<"gpu_stream_destroy"> {
  let summary = "Destroy a stream made by gpu_stream_create";
  let arguments = (ins LLVM_AnyPointer:$stream);
  let assemblyFormat = "$stream attr-dict `:` type($stream)";
}

def GPUDeviceSynchronizeOp : EnzymeXLA_Op<"gpu_device_synchronize"> {
  let summary = "Wait until all work on the device has finished";
  let description = [{
    Returns whether the wait succeeded. An error stays pending.
  }];
  let results = (outs I1:$ok);
  let assemblyFormat = "attr-dict";
}

def GPUGraphCaptureOp : EnzymeXLA_Op<"gpu_graph_capture", [
  SingleBlockImplicitTerminator<"enzymexla::PolygeistYieldOp">]> {
  let summary = "Capture the GPU work a region issues to a stream as a graph";
  let description = [{
    Runs the region under relaxed capture of `stream` and returns the
    instantiated graph. `gpu_capture_dependencies` and `gpu_capture_record` in
    the region set the edges between captured launches. Returns null if ending
    the capture or instantiation fails, and without running the region if a
    runtime error is pending or capture cannot begin.
  }];
  let arguments = (ins LLVM_AnyPointer:$stream);
  let results = (outs LLVM_AnyPointer:$graph);
  let regions = (region SizedRegion<1>:$region);
  let assemblyFormat = "$stream `:` type($stream) `->` type($graph) $region attr-dict";
  let hasVerifier = 1;
  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins "Value":$stream)>];
}

def GPUGraphLaunchOp : EnzymeXLA_Op<"gpu_graph_launch"> {
  let summary = "Run a graph made by gpu_graph_capture on a stream";
  let description = [{
    Returns whether the graph was submitted. A pending runtime error skips
    submission and stays pending. A failed submission clears its own error.
  }];
  let arguments = (ins LLVM_AnyPointer:$graph, LLVM_AnyPointer:$stream);
  let results = (outs I1:$launched);
  let assemblyFormat = "$graph `,` $stream attr-dict `:` type($graph) `,` type($stream)";
}

def GPUGraphDestroyOp : EnzymeXLA_Op<"gpu_graph_destroy"> {
  let summary = "Free a graph made by gpu_graph_capture";
  let arguments = (ins LLVM_AnyPointer:$graph);
  let assemblyFormat = "$graph attr-dict `:` type($graph)";
}

def GPUCaptureDependenciesOp : EnzymeXLA_Op<"gpu_capture_dependencies"> {
  let summary = "Make the next captured launch depend on recorded nodes only";
  let description = [{
    The next launch captured on `stream` depends exactly on `nodes[id]` for the
    non-negative IDs. `nodes` is a nonempty host array, null where no node is
    recorded, with an entry for every non-negative ID. A null entry or a failed
    update makes the enclosing capture return null.
  }];
  let arguments = (ins LLVM_AnyPointer:$stream, LLVM_AnyPointer:$nodes,
                       Variadic<Index>:$ids);
  let assemblyFormat = [{
    $stream `,` $nodes `[` $ids `]` attr-dict `:` type($stream) `,` type($nodes)
  }];
  let hasVerifier = 1;
}

def GPUCaptureRecordOp : EnzymeXLA_Op<"gpu_capture_record"> {
  let summary = "Remember the node of the launch just captured";
  let description = [{
    Stores the node of the last launch captured on `stream` in `nodes[id]`. If
    the capture is not active or does not report exactly one dependency, stores
    null and makes the enclosing capture return null.
  }];
  let arguments = (ins LLVM_AnyPointer:$stream, LLVM_AnyPointer:$nodes,
                       Index:$id);
  let assemblyFormat = [{
    $stream `,` $nodes `[` $id `]` attr-dict `:` type($stream) `,` type($nodes)
  }];
  let hasVerifier = 1;
}

def GPUTryAllocOp : EnzymeXLA_Op<"gpu_try_alloc"> {
  let summary = "Allocate device memory, or return null";
  let description = [{
    Returns `bytes` bytes of device memory, or null if a runtime error is
    pending or allocation fails. Free it with `gpu.dealloc` on a memref view
    of the pointer.
  }];
  let arguments = (ins Index:$bytes);
  let results = (outs LLVM_AnyPointer:$ptr);
  let assemblyFormat = "$bytes attr-dict `:` type($ptr)";
}

def Memref2PointerOp : EnzymeXLA_Op<"memref2pointer", [
  OffsetViewInterface, Pure
]> {
  let summary = "Extract and LLVM pointer from a MemRef";

  let arguments = (ins AnyMemRef : $source);
  let results = (outs LLVM_AnyPointer:$result);

  let hasFolder = 1;
  let hasCanonicalizer = 1;

  let extraClassDeclaration = [{
    ::mlir::Value getViewSource() { return getSource(); }
  }];
}

def Pointer2MemrefOp : EnzymeXLA_Op<"pointer2memref", [
  OffsetViewInterface, Pure
]> {
  let summary = "Upgrade a pointer to a memref";

  let arguments = (ins LLVM_AnyPointer:$source);
  let results = (outs AnyMemRef : $result);

  let hasFolder = 1;
  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::Value getViewSource() { return getSource(); }
  }];
}

def AlternativesOp : EnzymeXLA_Op<"alternatives", [
  RecursiveMemoryEffects]> {
  let summary = "Provides several alternatives kernels for gpu code";
  let regions = (region VariadicRegion<SizedRegion<1>>:$regions);
  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins "int":$regionNum)>];
  let hasCanonicalizer = 1;
}

def AffineScopeOp : EnzymeXLA_Op<"scope", [
      AffineScope,
      AutomaticAllocationScope,
      RecursiveMemoryEffects,
    ]>,
    Arguments<(ins Variadic<AnyType>:$operands)>,
    Results<(outs Variadic<AnyType>:$results)> {
  let summary = "Inline affine scope";
  let regions = (region SizedRegion<1>:$region);
}

def RotateOp : EnzymeXLA_Op<"rotate", [Pure, SameOperandsAndResultType]> {
  let summary = "Takes `amount` from the start of the tensor in `dimension` and appends it to the end";
  let description = [{
    Performs a left rotation (circular shift) along `dimension` by `amount` elements.
    Elements are shifted left, with the first `amount` elements wrapping around to the end.

    i.e.:
    ```
    rotate([a, b, c, d, e], amount=2, dimension=0) → [c, d, e, a, b]
    ```
  }];
  let arguments = (ins
    HLO_Tensor:$operand,
    I32Attr:$amount,
    I32Attr:$dimension
  );
  let hasFolder = 1;
  let results = (outs HLO_Tensor:$result);
}

def MultiRotateOp : EnzymeXLA_Op<"multi_rotate", [Pure]> {
  let summary = "Produces multiple rotated versions of the input tensor";
  let description = [{
    MultiRotate operation produces multiple rotated versions of the input tensor.
    Given left_amount=L and right_amount=R, it produces L+R+1 results:
    - L results for left rotations (from L to 1)
    - 1 result for no rotation (amount=0)
    - R results for right rotations (from 1 to R)

    For example, with left_amount=2 and right_amount=2:
    results[0] = rotate left by 2
    results[1] = rotate left by 1
    results[2] = no rotation (amount=0)
    results[3] = rotate right by 1
    results[4] = rotate right by 2
  }];
  let arguments = (ins
    HLO_Tensor:$operand,
    I32Attr:$dimension,
    I32Attr:$left_amount,
    I32Attr:$right_amount
  );
  let results = (outs Variadic<HLO_Tensor>:$results);
  let hasVerifier = 1;
}


def MultiSliceOp : EnzymeXLA_Op<"multi_slice", [Pure]> {
  let summary = "Produces multiple slice versions of the input tensor";
  let description = [{
    MultiSlice operation produces multiple slice versions of the input tensor.
    Given amount=N, it produces N+1 results:
    - Result 0 is the slice at the base start/limit indices
    - Result i is the slice shifted by i along the specified dimension

    The slice parameters (start_indices, limit_indices, strides) define the first slice.
    Each subsequent result is offset by +1 along the specified dimension.

    To achieve the old left/right semantics: if you previously had left_amount=L and
    right_amount=R, set amount=L+R and shift start_indices[dim] left by L.
  }];
  let arguments = (ins
    HLO_Tensor:$operand,
    DenseI64ArrayAttr:$start_indices,
    DenseI64ArrayAttr:$limit_indices,
    DenseI64ArrayAttr:$strides,
    I32Attr:$dimension,
    I32Attr:$amount
  );
  let results = (outs Variadic<HLO_Tensor>:$results);
  let hasVerifier = 1;
}

def MultiPadOp : EnzymeXLA_Op<"multi_pad", [Pure]> {
  let summary = "Produces multiple padded versions of the input tensor with constant total padding";
  let description = [{
    MultiPad operation produces multiple padded versions of the input tensor.
    Given dimension=D and amount=A, it produces A + 1 results.
    The i-th result corresponds to padding along dimension D by:
    - Low side: i
    - High side: A - i
    Other dimensions are not padded.
  }];
  let arguments = (ins
    HLO_Tensor:$operand,
    HLO_Tensor:$padding_value,
    I32Attr:$dimension,
    I64Attr:$amount
  );
  let results = (outs Variadic<HLO_Tensor>:$results);
  let hasVerifier = 1;
}

def WrapOp: EnzymeXLA_Op<
      "wrap",
      [Pure, SameOperandsAndResultElementType,
       DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Wrap operation";

  let arguments = (ins
    HLO_Tensor:$operand,
    I64Attr:$lhs,
    I64Attr:$rhs,
    I64Attr:$dimension
  );

  let hasFolder = 1;
  let hasVerifier = 1;
  let results = (outs HLO_Tensor:$result);
}

def ExtendOp: EnzymeXLA_Op<
      "extend",
      [Pure, SameOperandsAndResultElementType,
       DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Extend operation";

  let arguments = (ins
    HLO_Tensor:$operand,
    I64Attr:$lhs,
    I64Attr:$rhs,
    I64Attr:$dimension
  );

  let hasFolder = 1;
  let results = (outs HLO_Tensor:$result);
}

def UpdateWithoutCornersOp: EnzymeXLA_Op<
      "update_without_corners",
      [Pure, AllTypesMatch<["operand", "update", "result"]>]> {
  let summary = "Update without corners operation";

  let arguments = (ins
    HLO_Tensor:$operand,
    HLO_Tensor:$update,
    I64Attr:$dimensionX,
    I64Attr:$x1,
    I64Attr:$x2,
    I64Attr:$dimensionY,
    I64Attr:$y1,
    I64Attr:$y2
  );

  let hasFolder = 1;
  let hasVerifier = 1;
  let results = (outs HLO_Tensor:$result);
}

def PiecewiseSelectOp : EnzymeXLA_Op<"piecewise_select", [Pure, SameOperandsAndResultType]> {
  let summary = "Piecewise selection operation";
  let description = [{
    For coordinates that fit inside any of the boxes defined by the attribute,
    the result contains the element from the first operand, for other coordinates,
    it contains the element from the second operand.
  }];

  let arguments = (ins
    HLO_Tensor:$whenInBox,
    HLO_Tensor:$whenOutOfBox,
    // Boxes is an array where each element is itself an array of integers defining one box.
    // Each box is defined by 2 * rank values: min (inclusive) and max (non-inclusive) for each dimension, e.g,
    // [2, 8, 4, 12] defines a box in 2D space with min corner at (2, 4) and max corner at (8, 12).
    // Alternatively, the box spans [2, 8) along x and [4, 12) along y.
    ArrayAttr:$boxes
  );

  let results = (outs HLO_Tensor:$result);
}

def CommRegionOp : EnzymeXLA_Op<"comm_region", [
    DeclareOpInterfaceMethods<RegionBranchOpInterface>,
    RecursiveMemoryEffects, RecursivelySpeculatable]> {
  let summary = "container op for grouping communication";

  let results = (outs Variadic<AnyType>);

  let regions = (region
    SizedRegion<1>:$body /*while_i3*/
  );
}

// Linear Algebra Ops

def EnzymeXLA_FpOrComplexMatrix
    : RankedTensorOf<[HLO_Float, HLO_Complex], [HasRankGreaterOrEqualPred<2>],
                     "(batched) matrix">;

def GemmOp : EnzymeXLA_Op<"blas.gemm", [Pure, SameOperandsAndResultElementType]> {
  let summary = "(Batch) Matrix multiplication with optional transposition of the inputs";

  let description = [{
    C := alpha*op(A)*op(B) + beta*C"
  }];

  let arguments = (ins
    TensorFloat:$alpha,
    HLO_Tensor:$A,
    HLO_Tensor:$B,
    TensorFloat:$beta,
    HLO_Tensor:$C,
    DefaultValuedAttr<EnzymeXLA_LapackTransposeAttr, "::mlir::enzymexla::LapackTranspose::none">:$transa,
    DefaultValuedAttr<EnzymeXLA_LapackTransposeAttr, "::mlir::enzymexla::LapackTranspose::none">:$transb,
    OptionalAttr<ArrayAttr>:$precision_config
  );

  let results = (outs
    HLO_Tensor: $output
  );

  let assemblyFormat = [{
    $alpha `,` $A `,` $B `,` $beta `,` $C prop-dict attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;

  let builders = [
    OpBuilder<(ins "Value":$A, "Value":$B,
      CArg<"enzymexla::LapackTranspose", "enzymexla::LapackTranspose::none">:$transa,
      CArg<"enzymexla::LapackTranspose", "enzymexla::LapackTranspose::none">:$transb)>
  ];
}

def SymmOp : EnzymeXLA_Op<"blas.symm", [Pure, SameOperandsAndResultElementType]> {
  let summary = "Multiplication involving a symmetric matrix";

  let description = [{
    C := alpha*A*B + beta*C, or C := alpha*B*A + beta*C, where alpha and beta are scalars,  A is a symmetric matrix"
  }];

  let arguments = (ins
    HLO_Tensor:$A,
    HLO_Tensor:$B,
    HLO_Tensor:$C,
    TensorFloat:$alpha,
    TensorFloat:$beta,
    EnzymeXLA_LapackSideAttr:$side,
    EnzymeXLA_LapackUploAttr:$uplo,
    OptionalAttr<ArrayAttr>:$precision_config
  );

  let results = (outs
    HLO_Tensor: $output
  );

  let assemblyFormat = [{
    $A `,` $B `,` $C `,` $alpha `,` $beta prop-dict attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

def SyrkOp: EnzymeXLA_Op<"blas.syrk", [Pure, SameOperandsAndResultElementType]> {
  let summary = "Multiplication involving a symmetric matrix";

  let description = [{
    C_out := alpha*A*A^T + beta*C, or C_out := alpha*A^T*A + beta*C, where alpha and beta
    are scalars. C must be a n x n symmetric matrix.

    `output_uplo` determines which part of `C_out` is populated. Accessing the values in
    the non-`output_uplo` part of the matrix is undefined behavior.

    LAPACK/BLAS routines typically require a single `uplo` attribute and it is implicitly
    assumed that the output `uplo` corresponds to the input `uplo`. This means the burden
    lies on the user to manually copy data if they need to access the other half of the
    matrix. By specifying the `output_uplo` we can perform transformations that analyze the
    entire dataflow, and avoid computing/copying half of the tensor all together. Generally,
    it is recommended to set this attribute to `enzymexla::LapackUplo::F`, and our passes
    will automatically refine this to minimize data copies.
  }];

  let arguments = (ins
    HLO_Tensor:$A,
    HLO_Tensor:$C,
    TensorFloat:$alpha,
    TensorFloat:$beta,
    EnzymeXLA_LapackUploAttr:$uplo,
    EnzymeXLA_LapackUploAttr:$output_uplo,
    DefaultValuedAttr<EnzymeXLA_LapackTransposeAttr, "::mlir::enzymexla::LapackTranspose::none">:$transpose,
    OptionalAttr<ArrayAttr>:$precision_config
  );

  let results = (outs
    HLO_Tensor: $output
  );

  let assemblyFormat = [{
    $A `,` $C `,` $alpha `,` $beta prop-dict attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

def TrmmOp: EnzymeXLA_Op<"blas.trmm", [Pure, SameOperandsAndResultElementType]> {
  let summary = "Multiplication involving a triangular matrix";

  let description = [{
    B := alpha * op(A) x B, or B := alpha * B x op(A), where alpha is a scalar,
    B is a m x n matrix, A is a unit, or non-unit, upper or lower triangular
    matrix, and op(A) is one of op(A) = A, or op(A) = A^T or A^H.
  }];

  let arguments = (ins
    HLO_Tensor:$A,
    HLO_Tensor:$B,
    TensorFloat:$alpha,
    EnzymeXLA_LapackSideAttr:$side,
    EnzymeXLA_LapackUploAttr:$uplo,
    EnzymeXLA_LapackTransposeAttr:$transpose,
    UnitAttr:$unit_diagonal
  );

  let results = (outs
    HLO_Tensor: $output
  );

  let assemblyFormat = [{
    $A `,` $B `,` $alpha prop-dict attr-dict `:` functional-type(operands, results)
  }];
}

def TrsmOp : EnzymeXLA_Op<"blas.trsm", [Pure]> {
  let summary = "Triangular matrix-matrix solve operation";
  let description = [{
    Solves op(A) * X = alpha * B, or X * op(A) = alpha * B, where alpha is a scalar,
    X and B are m x n matrices, A is a unit, or non-unit, upper or lower triangular
    matrix, and op(A) is one of op(A) = A, or op(A) = A^T or A^H.
  }];

  let arguments = (ins
    TensorFloat:$alpha,
    HLO_Tensor:$A,
    HLO_Tensor:$B,
    EnzymeXLA_LapackSideAttr:$side,
    EnzymeXLA_LapackUploAttr:$uplo,
    EnzymeXLA_LapackTransposeAttr:$transa,
    UnitAttr:$unit_diagonal
  );

  let results = (outs
    HLO_Tensor:$output
  );

  let assemblyFormat = [{
    $alpha `,` $A `,` $B prop-dict attr-dict `:` functional-type(operands, results)
  }];
}

def TridiagonalSolveOp: EnzymeXLA_Op<"linalg.tridiagonal_solve", [Pure]> {
  let summary = "Computes the solution of a tridiagonal linear system.";
  let description = [{Computes the solution of a tridiagonal linear system.
  Parameters:
  dl: A batch of vectors with shape [..., m]. The lower diagonal of A:
    dl[i] := A[i, i-1] for i in [0,m). Note that dl[0] = 0.
  d: A batch of vectors with shape [..., m]. The middle diagonal of A:
    d[i]  := A[i, i] for i in [0,m).
  du: A batch of vectors with shape [..., m]. The upper diagonal of A:
    du[i] := A[i, i+1] for i in [0,m). Note that du[m-1] = 0.
  b: Right hand side matrix with shape [..., m, nrhs].

  Returns the solution X with the same shape as b, and info with shape [...],
  which is non-zero for the systems that could not be solved.
  }];

  let arguments = (ins
    HLO_FpOrComplexTensor:$dl,
    HLO_FpOrComplexTensor:$d,
    HLO_FpOrComplexTensor:$du,
    EnzymeXLA_FpOrComplexMatrix:$B
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$X,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $dl `,` $d `,` $du `,` $B attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

def LUFactorizationOp: EnzymeXLA_Op<"linalg.lu", [Pure]> {
  let summary = "LU factorization operation with RowMaximum pivoting.";

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output,
    HLO_IntTensor:$pivots,
    HLO_IntTensor:$permutation,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
}

def QRFactorizationOp: EnzymeXLA_Op<"linalg.qr", [Pure]> {
  let summary = "QR factorization operation (high-level op)";

  let description = [{
    This operation computes the QR factorization of a matrix using Householder
    reflections. Mathematically, it decomposes A into the product of an
    orthogonal (unitary if complex) matrix Q and an upper triangular matrix R,
    such that A = QR.

    If A has shape [..., m, n] and k = min(m, n):
    - When `full = false` (default, thin/reduced QR), Q has shape [..., m, k]
      and R has shape [..., k, n].
    - When `full = true` (full/complete QR), Q has shape [..., m, m] and R has
      shape [..., m, n].

    This operation is modeled after the mathematical formulation of the QR
    factorization, and not after LAPACK's compact formats.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    DefaultValuedAttr<BoolAttr, "false">:$full
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$Q,
    EnzymeXLA_FpOrComplexMatrix:$R,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def SVDFactorizationOp : EnzymeXLA_Op<"linalg.svd", [Pure]> {
  let summary = "Singular Value Decomposition (SVD) factorization operation.";

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    DefaultValuedAttr<BoolAttr, "false">:$full,
    DefaultValuedAttr<EnzymeXLA_SVDAlgorithmAttr, "::mlir::enzymexla::SVDAlgorithm::DEFAULT">:$algorithm
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$U,
    HLO_FpTensor:$S,
    EnzymeXLA_FpOrComplexMatrix:$Vt,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def EighOp : EnzymeXLA_Op<"linalg.eigh", [Pure, AllTypesMatch<["input", "eigenvectors"]>]> {
  let summary = "Eigendecomposition of a symmetric (Hermitian if complex) matrix.";

  let description = [{
    This operation decomposes a symmetric (Hermitian if complex) matrix A of
    shape [..., n, n] as A = V * diag(W) * V^H, where the eigenvalues W are
    real.

    `eigenvalues` has shape [..., n], in ascending order. The columns of
    `eigenvectors` are the orthonormal eigenvectors; its contents are
    unspecified if `compute_eigenvectors` is false. `info` has shape [...] and
    is non-zero for the matrices whose decomposition failed.

    Only the triangle of `input` selected by `uplo` is read.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    EnzymeXLA_LapackUploAttr:$uplo,
    DefaultValuedAttr<BoolAttr, "true">:$compute_eigenvectors
  );

  let results = (outs
    HLO_FpTensor:$eigenvalues,
    EnzymeXLA_FpOrComplexMatrix:$eigenvectors,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
}

def GeqrfOp : EnzymeXLA_Op<"lapack.geqrf", [Pure]> {
  let summary = "QR factorization operation (low-level op)";

  let description = [{
    This operation computes the QR factorization of a matrix using Householder
    reflections. Mathematically, it decomposes A into the product of an
    orthogonal matri x Q and an upper triangular matrix R,
    such that A = QR.

    This operation is modeled after LAPACK's *GEQRF routines, which returns the
    result in the QR packed format.

    `input` has shape [..., m, n] and `info` has shape [...], with the status of
    each matrix. It is zero on backends that do not report it.
  }];

  let arguments = (ins EnzymeXLA_FpOrComplexMatrix:$input);

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output,
    HLO_FpOrComplexTensor:$tau,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
}

def GeqrtOp : EnzymeXLA_Op<"lapack.geqrt", [Pure]> {
  let summary = "QR factorization operation (low-level op)";

  let description = [{
    This operation computes the QR factorization of a matrix using Householder
    reflections. Mathematically, it decomposes A into the product of an
    orthogonal matrix Q and an upper triangular matrix R, such that A = QR.

    This operation is modeled after LAPACK's *GEQRT routines, which returns the
    result in the QR CompactWY format.

    `input` has shape [..., m, n] and `info` has shape [...], with the status of
    each matrix.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    OptionalAttr<I64Attr>:$blocksize // nb argument, min(m,n) >= nb >= 1
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output,
    EnzymeXLA_FpOrComplexMatrix:$T,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
}

def OrgqrOp : EnzymeXLA_Op<"lapack.orgqr", [Pure]> {
  let summary = [{
    Generate orthonormal/unitary matrix from a product of
    elementary Householder reflectors
  }];

  let description = [{
    This operation is modeled after LAPACK's *ORGQR/*UNGQR routines.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    HLO_FpOrComplexTensor:$tau
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output
  );

  let assemblyFormat = [{
    $input `,` $tau attr-dict `:` functional-type(operands, results)
  }];

  let hasFolder = 1;
  let hasVerifier = 1;
}

def OrmqrOp : EnzymeXLA_Op<"lapack.ormqr", [Pure]> {
  let summary = [{
    Perform a matrix multiplication with the Q matrix from a QR
    decomposition, given only the householder reflections.
  }];

  let description = [{
    This operation is modeled after LAPACK's *ORMQR routines.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$A,
    HLO_FpOrComplexTensor:$tau,
    EnzymeXLA_FpOrComplexMatrix:$C,
    EnzymeXLA_LapackSideAttr:$side,
    DefaultValuedAttr<EnzymeXLA_LapackTransposeAttr, "::mlir::enzymexla::LapackTranspose::none">:$transpose // true if apply Q^T
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output
  );

  let assemblyFormat = [{
    $A `,` $tau `,` $C prop-dict attr-dict `:` functional-type(operands, results)
  }];

  let hasFolder = 1;
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def GemqrtOp : EnzymeXLA_Op<"lapack.gemqrt", [Pure]> {
  let summary = [{
    Perform a matrix multiplication with the Q matrix from a QR
    decomposition, given the WY decomposition (i.e. geqrt).
  }];

  let description = [{
    This operation is modeled after LAPACK's *GEMQR routines.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$V,
    EnzymeXLA_FpOrComplexMatrix:$T,
    EnzymeXLA_FpOrComplexMatrix:$C,
    EnzymeXLA_LapackSideAttr:$side,
    DefaultValuedAttr<EnzymeXLA_LapackTransposeAttr, "::mlir::enzymexla::LapackTranspose::none">:$transpose // true if apply Q^T
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output
  );

  let assemblyFormat = [{
    $V `,` $T `,` $C prop-dict attr-dict `:` functional-type(operands, results)
  }];

  let hasFolder = 1;
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

// TODO compute the permutation from the pivots outside of this op, so that the
// results are the ones of LAPACK's ?getrf
def GetrfOp : EnzymeXLA_Op<"lapack.getrf", [Pure]> {
  let summary = "LU factorization operation with row-major pivoting.";

  let description = [{
    `input` has shape [..., m, n] and `info` has shape [...], with the status of
    each matrix.
  }];

  let arguments = (ins EnzymeXLA_FpOrComplexMatrix:$input);

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output,
    HLO_IntTensor:$pivots,
    HLO_IntTensor:$permutation,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
}

def GetriOp : EnzymeXLA_Op<"lapack.getri", [Pure]> {
  let summary = "Computes the inverse of a matrix using the LU factorization.";

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    HLO_IntTensor:$ipiv
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output
  );

  let assemblyFormat = [{
    $input `,` $ipiv attr-dict `:` functional-type(operands, results)
  }];

  let hasFolder = 1;
  let hasVerifier = 1;
}

def GesddOp : EnzymeXLA_Op<"lapack.gesdd", [Pure]> {
  let summary = "Singular Value Decomposition (SVD) factorization operation.";

  let description = [{
    `input` has shape [..., m, n] and `info` has shape [...], with the status of
    each matrix.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    DefaultValuedAttr<BoolAttr, "false">:$full,
    DefaultValuedAttr<BoolAttr, "true">:$compute_uv
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$U,
    HLO_FpTensor:$S,
    EnzymeXLA_FpOrComplexMatrix:$Vt,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def GesvdOp : EnzymeXLA_Op<"lapack.gesvd", [Pure]> {
  let summary = "Singular Value Decomposition (SVD) factorization operation.";

  let description = [{
    `input` has shape [..., m, n] and `info` has shape [...], with the status of
    each matrix.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    DefaultValuedAttr<BoolAttr, "false">:$full,
    DefaultValuedAttr<BoolAttr, "true">:$compute_uv
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$U,
    HLO_FpTensor:$S,
    EnzymeXLA_FpOrComplexMatrix:$Vt,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def GesvjOp : EnzymeXLA_Op<"lapack.gesvj", [Pure]> {
  let summary = "Singular Value Decomposition (SVD) factorization operation.";

  let description = [{
    `input` has shape [..., m, n] and `info` has shape [...], with the status of
    each matrix.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    DefaultValuedAttr<BoolAttr, "false">:$full,
    DefaultValuedAttr<BoolAttr, "true">:$compute_uv
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$U,
    HLO_FpTensor:$S,
    EnzymeXLA_FpOrComplexMatrix:$Vt,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def GtsvOp : EnzymeXLA_Op<"lapack.gtsv", [Pure]> {
  let summary = "Solves a general tridiagonal linear system.";

  let description = [{
    This operation is modeled after LAPACK's *GTSV routines. Unlike LAPACK,
    where the off-diagonals have length m-1, all three diagonals have the same
    length m as the system: dl[0] and du[m-1] are ignored.

    This is the layout of `linalg.tridiagonal_solve` and of the GPU solvers
    (gtsv2), where dl[i], d[i] and du[i] are the coefficients of equation i. In
    LAPACK, dl[i] belongs to equation i+1 instead, so the CPU lowering passes a
    pointer to dl[1].

    `dl`, `d` and `du` have shape [..., m] and `B` has shape [..., m, nrhs].
    `info` has shape [...] and is non-zero for the systems that could not be
    solved.
  }];

  let arguments = (ins
    HLO_FpOrComplexTensor:$dl,
    HLO_FpOrComplexTensor:$d,
    HLO_FpOrComplexTensor:$du,
    EnzymeXLA_FpOrComplexMatrix:$B
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$X,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $dl `,` $d `,` $du `,` $B attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

def PotrfOp : EnzymeXLA_Op<"lapack.potrf", [Pure]> {
  let summary = "Cholesky factorization of symmetric/Hermitian positive-definite matrix";

  let description = [{
    `input` has shape [..., n, n] and `info` has shape [...], with the status of
    each matrix.
  }];

  let arguments = (ins
    EnzymeXLA_FpOrComplexMatrix:$input,
    EnzymeXLA_LapackUploAttr:$uplo
  );

  let results = (outs
    EnzymeXLA_FpOrComplexMatrix:$output,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

def SyevdOp : EnzymeXLA_Op<"lapack.syevd", [Pure, AllTypesMatch<["input", "eigenvectors"]>,
                                            AllElementTypesMatch<["input", "eigenvalues"]>]> {
  let summary = "Eigendecomposition of a real symmetric matrix using divide and conquer.";

  let description = [{
    This operation is modeled after LAPACK's *SYEVD routines. It decomposes a
    symmetric matrix A of shape [..., n, n] as A = V * diag(W) * V^T.

    `eigenvalues` has shape [..., n], in ascending order. The columns of
    `eigenvectors` are the orthonormal eigenvectors; its contents are
    unspecified if `compute_eigenvectors` is false. `info` has shape [...] and
    is non-zero for the matrices whose decomposition failed.

    Only the triangle of `input` selected by `uplo` is read.
  }];

  let arguments = (ins
    HLO_FpTensor:$input,
    EnzymeXLA_LapackUploAttr:$uplo,
    DefaultValuedAttr<BoolAttr, "true">:$compute_eigenvectors
  );

  let results = (outs
    HLO_FpTensor:$eigenvalues,
    HLO_FpTensor:$eigenvectors,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
}

def HeevdOp : EnzymeXLA_Op<"lapack.heevd", [Pure, AllTypesMatch<["input", "eigenvectors"]>]> {
  let summary = "Eigendecomposition of a complex Hermitian matrix using divide and conquer.";

  let description = [{
    This operation is modeled after LAPACK's *HEEVD routines. It is the complex
    counterpart of `enzymexla.lapack.syevd`: it decomposes a Hermitian matrix A
    as A = V * diag(W) * V^H, where the eigenvalues W are real.
  }];

  let arguments = (ins
    HLO_ComplexTensor:$input,
    EnzymeXLA_LapackUploAttr:$uplo,
    DefaultValuedAttr<BoolAttr, "true">:$compute_eigenvectors
  );

  let results = (outs
    HLO_FpTensor:$eigenvalues,
    HLO_ComplexTensor:$eigenvectors,
    HLO_IntTensor:$info
  );

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` functional-type($input, results)
  }];

  let hasVerifier = 1;
}

// Special Functions - Bessel Functions

def BesselJ : EnzymeXLA_Op<"special.besselj", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Bessel function of the first kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def BesselJX : EnzymeXLA_Op<"special.besseljx", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Scaled Bessel function of the first kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def SphericalBesselJ : EnzymeXLA_Op<"special.sphericalbesselj", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Spherical Bessel function of the first kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def BesselY : EnzymeXLA_Op<"special.bessely", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Bessel function of the second kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def BesselYX : EnzymeXLA_Op<"special.besselyx", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Scaled Bessel function of the second kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def SphericalBesselY : EnzymeXLA_Op<"special.sphericalbessely", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Spherical Bessel function of the second kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def BesselH : EnzymeXLA_Op<"special.besselh", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Bessel function of the third kind (Hankel function) of order nu at z";

  let description = [{
    Computes the Bessel function of the third kind, also known as the Hankel
    function. The parameter k must be either 1 or 2, selecting between Hankel
    functions of the first kind (H1) and second kind (H2).
  }];

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$k,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def HankelH1X : EnzymeXLA_Op<"special.hankelh1x", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Scaled Hankel function of the first kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def HankelH2X : EnzymeXLA_Op<"special.hankelh2x", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Scaled Hankel function of the second kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def BesselI : EnzymeXLA_Op<"special.besseli", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Modified Bessel function of the first kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def BesselIX : EnzymeXLA_Op<"special.besselix", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Scaled modified Bessel function of the first kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def BesselK : EnzymeXLA_Op<"special.besselk", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Modified Bessel function of the second kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def BesselKX : EnzymeXLA_Op<"special.besselkx", [Pure, AllTypesMatch<["z", "res"]>, Elementwise]> {
  let summary = "Scaled modified Bessel function of the second kind of order nu at z";

  let arguments = (ins
    HLO_Tensor:$nu,
    HLO_Tensor:$z
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

def Jinc : EnzymeXLA_Op<"special.jinc", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Jinc function (sombrero/besinc): scaled Bessel function of the first kind divided by x";

  let description = [{
    Computes the jinc function, also known as the sombrero or besinc function.
    It is defined as J1(pi*x) / (2*x) where J1 is the Bessel function of the
    first kind of order 1. At x=0, the function evaluates to pi/4.
  }];

  let arguments = (ins
    HLO_Tensor:$x
  );

  let results = (outs
    HLO_Tensor:$res
  );
}

// Math Primitive Ops

def GeluOp: EnzymeXLA_Op<"math.gelu", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the GELU activation function";

  let arguments = (ins
    HLO_Tensor:$input,
    EnzymeXLA_GeluApproximationAttr:$gelu_approximation
  );

  let results = (outs HLO_Tensor:$result);

  let assemblyFormat = [{
    $input `,` `approximation``=`$gelu_approximation attr-dict `:` functional-type($input, results)
  }];
}

def ReluOp: EnzymeXLA_Op<"math.relu", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the RELU activation function";

  let arguments = (ins
    HLO_Tensor:$input
  );

  let results = (outs HLO_Tensor:$result);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];
}

def FMulAddOp: EnzymeXLA_Op<"math.fmuladd", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Multiply-add that may, but need not, be fused";

  let description = [{
    Carries the semantics of the `llvm.fmuladd` intrinsic through the round
    trip: compute `a * b + c`, fused into a single rounding only when the
    target can do so profitably, otherwise as an ordinary multiply and add.
    This is a *permission* to fuse, unlike `math.fma`, whose single rounding
    is required and whose honest lowering on a target without FMA units is a
    libm call. Raised from `llvm.intr.fmuladd`; lowered back to the same.
  }];

  let arguments = (ins
    FloatLike:$a,
    FloatLike:$b,
    FloatLike:$c
  );

  let results = (outs FloatLike:$result);

  let assemblyFormat = [{
    $a `,` $b `,` $c attr-dict `:` type($result)
  }];
}

def RcpApproxFtzOp: EnzymeXLA_Op<"math.rcp_approx_ftz", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Approximate reciprocal that flushes subnormals to zero";

  let description = [{
    Carries the semantics of `llvm.nvvm.rcp.approx.ftz.f` and
    `llvm.nvvm.rcp.approx.ftz.d`.
  }];

  let arguments = (ins
    FloatLike:$input
  );

  let results = (outs FloatLike:$result);

  let assemblyFormat = [{
    $input attr-dict `:` type($result)
  }];
}

def TGammaOp: EnzymeXLA_Op<"math.tgamma", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the true gamma function";

  let arguments = (ins
    FloatLike:$input
  );

  let results = (outs FloatLike:$result);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];
}

def LGammaOp: EnzymeXLA_Op<"math.lgamma", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the log-gamma function";

  let arguments = (ins
    FloatLike:$input
  );

  let results = (outs FloatLike:$result);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];
}

def SoftplusOp: EnzymeXLA_Op<"math.softplus", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the Softplus activation function";

  let arguments = (ins
    TensorFloatAnyRank:$input
  );

  let results = (outs TensorFloatAnyRank:$result);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];
}

def EluOp: EnzymeXLA_Op<"math.elu", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the ELU activation function";

  let description = [{
    Exponential linear unit:

      elu(x) = x                    if x > 0
             = alpha * (exp(x) - 1) otherwise

    Keeping this as a single op (rather than a select over an exponential)
    lets the derivative avoid evaluating exp on the positive branch, where it
    would overflow and poison the gradient with 0 * inf = NaN.
  }];

  let arguments = (ins
    TensorFloatAnyRank:$input,
    F64Attr:$alpha
  );

  let results = (outs TensorFloatAnyRank:$result);

  let assemblyFormat = [{
    $input `,` `alpha` `=` $alpha attr-dict `:` functional-type($input, results)
  }];
}

def SeluOp: EnzymeXLA_Op<"math.selu", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the SELU activation function";

  let description = [{
    Scaled exponential linear unit, with the self-normalizing constants of
    Klambauer et al. (2017):

      selu(x) = lambda * x                    if x > 0
              = lambda * alpha * (exp(x) - 1) otherwise

    where lambda = 1.0507009873554805 and alpha = 1.6732632423543772.
  }];

  let arguments = (ins
    TensorFloatAnyRank:$input
  );

  let results = (outs TensorFloatAnyRank:$result);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];
}

def CeluOp: EnzymeXLA_Op<"math.celu", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the CELU activation function";

  let description = [{
    Continuously differentiable exponential linear unit (Barron, 2017):

      celu(x) = x                            if x > 0
              = alpha * (exp(x / alpha) - 1) otherwise
  }];

  let arguments = (ins
    TensorFloatAnyRank:$input,
    F64Attr:$alpha
  );

  let results = (outs TensorFloatAnyRank:$result);

  let assemblyFormat = [{
    $input `,` `alpha` `=` $alpha attr-dict `:` functional-type($input, results)
  }];
}

def HypotOp: EnzymeXLA_Op<"math.hypot", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the hypot function (sqrt(x^2 + y^2))";

  let arguments = (ins
    FloatLike:$lhs,
    FloatLike:$rhs
  );

  let results = (outs FloatLike:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` functional-type(operands, results)
  }];
}

def SincOp: EnzymeXLA_Op<"math.sinc", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the normalized sinc function (sin(pi * x) / (pi * x))";

  let arguments = (ins
    TensorFloatAnyRank:$input
  );

  let results = (outs TensorFloatAnyRank:$result);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];
}

def CoscOp: EnzymeXLA_Op<"math.cosc", [Pure, SameOperandsAndResultType, Elementwise]> {
  let summary = "Computes the normalized cosc function (cos(pi * x) / x - sin(pi * x) / (pi * x^2))";

  let arguments = (ins
    TensorFloatAnyRank:$input
  );

  let results = (outs TensorFloatAnyRank:$result);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, results)
  }];
}

// Machine Learning Ops

def AttentionOp : EnzymeXLA_Op<"ml.attention", [Pure, AttrSizedOperandSegments]> {
  let summary = "Scaled dot-product attention operation";
  let description = [{
    Computes scaled dot-product attention in BTNH layout:
    - query: (B, T, N_q, D_qk)
    - key: (B, S, N_kv, D_qk)
    - value: (B, S, N_kv, D_v)
    - bias (optional): broadcastable to (B, N_q, T, S)
    - mask (optional): boolean tensor (i1) broadcastable to (B, N_q, T, S), where true means attend and false means mask out (-inf)
    - q_lengths (optional): (B,) integer tensor of valid query sequence lengths
    - kv_lengths (optional): (B,) integer tensor of valid key/value sequence lengths

    Returns:
    - output: (B, T, N_q, D_v)
    - lse: (B, N_q, T) log-sum-exp of attention scores per query
  }];

  let arguments = (ins
    HLO_Tensor:$query,
    HLO_Tensor:$key,
    HLO_Tensor:$value,
    Optional<HLO_Tensor>:$bias,
    Optional<HLO_Tensor>:$mask,
    Optional<HLO_Tensor>:$q_lengths,
    Optional<HLO_Tensor>:$kv_lengths,
    F64Attr:$scale,
    DefaultValuedAttr<BoolAttr, "false">:$is_causal
  );

  let results = (outs
    HLO_Tensor:$output,
    HLO_Tensor:$lse
  );

  let hasVerifier = 1;
}

def AttentionGradOp : EnzymeXLA_Op<"ml.attention_grad", [Pure, AttrSizedOperandSegments]> {
  let summary = "Backward pass for scaled dot-product attention";
  let description = [{
    Computes gradients of scaled dot-product attention in BTNH layout given the
    forward inputs, forward output, log-sum-exp (lse), and output cotangent (d_output).
  }];

  let arguments = (ins
    HLO_Tensor:$query,
    HLO_Tensor:$key,
    HLO_Tensor:$value,
    HLO_Tensor:$output,
    HLO_Tensor:$lse,
    HLO_Tensor:$d_output,
    Optional<HLO_Tensor>:$bias,
    Optional<HLO_Tensor>:$mask,
    Optional<HLO_Tensor>:$q_lengths,
    Optional<HLO_Tensor>:$kv_lengths,
    F64Attr:$scale,
    DefaultValuedAttr<BoolAttr, "false">:$is_causal
  );

  let results = (outs
    HLO_Tensor:$d_query,
    HLO_Tensor:$d_key,
    HLO_Tensor:$d_value,
    Optional<HLO_Tensor>:$d_bias
  );

  let hasVerifier = 1;
}

def CacheLoadOp : EnzymeXLA_Op<"cacheload"> {
  let arguments = (ins Arg<AnyMemRef, "the reference to load from",
                           [MemRead]>:$memref,
                       Variadic<Index>:$indices);
  let results = (outs AnyType:$result);
  let builders = [
    OpBuilder<(ins "Value":$memref, CArg<"ValueRange", "{}">:$indices), [{
      auto memrefType = llvm::cast<MemRefType>(memref.getType());
      $_state.addOperands(memref);
      $_state.addOperands(indices);
      $_state.types.push_back(memrefType.getElementType());
    }]>];
  let summary = "load from cross barier cache";
  let description = [{}];
}


def SubIndexOp : EnzymeXLA_Op<"subindex", [
  ViewLikeOpInterface, Pure
]> {
  let summary = "memref subview operation";

  let arguments = (ins AnyMemRef : $source, Index : $index);
  let results = (outs AnyMemRef : $result);

  let hasFolder = 1;
  let hasCanonicalizer = 1;

  let extraClassDeclaration = [{
    ::mlir::Value getViewSource() { return getSource(); }
  }];
}

def TypeAlignOp : EnzymeXLA_Op<"typeAlign", [Pure]> {
  let summary = "Get alignment of type";
  let arguments = (ins TypeAttr : $source);
  let results = (outs AnyType : $result);
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def AffineStoreVar : EnzymeXLA_Op<"store_var", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$variables,
                       Builtin_StringAttr:$type);
  let summary = "Fake store an SSA value for conversion to ISL";
}

// MPI Ops

def MPICommRankOp : EnzymeXLA_Op<"mpi.comm_rank", [Pure]> {
  let summary = "Equivalent to " "`MPI_Comm_rank(MPI_COMM_WORLD, &rank)`";

  let results = (
    outs TensorOf<[I32]> : $rank
  );

  let assemblyFormat = "attr-dict `:` type(results)";
}

def MPICommSizeOp : EnzymeXLA_Op<"mpi.comm_size", [Pure]> {
  let summary = "Equivalent to MPI_Comm_size(MPI_COMM_WORLD, &size)";

  let results = (
    outs TensorOf<[I32]> : $size
  );

  let assemblyFormat = "attr-dict `:` type(results)";
}

def MPIBarrierOp : EnzymeXLA_Op<"mpi.barrier", []> {
  let summary = "Equivalent to MPI_Barrier(MPI_COMM_WORLD)";
  let assemblyFormat = "attr-dict";
}

def MPISendOp : EnzymeXLA_Op<"mpi.send", []> {
  let summary = "Equivalent to "
                "`MPI_Send(&buf, count, datatype, dest, tag, comm)`";

  let arguments = (
    ins AnyTensor : $buf,
    TensorOf<[I32]> : $count,
    TensorOf<[I32]> : $dest,
    TensorOf<[I32]> : $tag,
    EnzymeXLA_MPIDatatypeAttr:$datatype
  );

  let assemblyFormat = "`(` operands `)` prop-dict attr-dict `:` type(operands)";
}

def MPIRecvOp : EnzymeXLA_Op<"mpi.recv", []> {
  let summary = "Equivalent to "
                "`MPI_Recv(&buf, count, datatype, source, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE)`";

  let arguments = (
    ins AnyTensor : $inbuf,
    TensorOf<[I32]> : $count,
    TensorOf<[I32]> : $source,
    TensorOf<[I32]> : $tag,
    EnzymeXLA_MPIDatatypeAttr:$datatype
  );

  let results = (
    outs AnyTensor : $outbuf
  );

  let assemblyFormat = "`(` operands `)` prop-dict attr-dict `:` functional-type(operands, results)";
}

def MPIIsendOp : EnzymeXLA_Op<"mpi.isend", []> {
  let summary = "Equivalent to "
                "`MPI_Isend(&buf, count, datatype, dest, tag, MPI_COMM_WORLD, &request)`";

  let arguments = (
    ins AnyTensor : $buf,
    TensorOf<[I32]> : $count,
    TensorOf<[I32]> : $dest,
    TensorOf<[I32]> : $tag,
    EnzymeXLA_MPIDatatypeAttr:$datatype
  );

  let results = (
    outs TensorOf<[I32]> : $request
  );

  let assemblyFormat = "`(` operands `)` prop-dict attr-dict `:` functional-type(operands, results)";
}

def MPIIrecvOp : EnzymeXLA_Op<"mpi.irecv", []> {
  let summary = "Equivalent to "
                "`MPI_Irecv(&buf, count, datatype, source, tag, MPI_COMM_WORLD, &request)`";

  let arguments = (
    ins AnyTensor : $inbuf,
    TensorOf<[I32]> : $count,
    TensorOf<[I32]> : $source,
    TensorOf<[I32]> : $tag,
    EnzymeXLA_MPIDatatypeAttr:$datatype
  );

  let results = (
    outs AnyTensor : $outbuf,
    TensorOf<[I32]> : $request
  );

  let assemblyFormat = "`(` operands `)` prop-dict attr-dict `:` functional-type(operands, results)";
}

def MPIWaitOp : EnzymeXLA_Op<"mpi.wait", []> {
  let summary = "Equivalent to "
                "`MPI_Wait(&request, &status)`";
  let arguments = (ins TensorOf<[I32]> : $request);
  let assemblyFormat = "`(` operands `)` attr-dict `:` type(operands)";
}

def MPIWaitallOp : EnzymeXLA_Op<"mpi.waitall", []> {
  let summary = "Equivalent to "
                "`MPI_Waitall(&request, &status)`";

  let arguments = (
    ins TensorOf<[I32]> : $count,
    TensorOf<[I32]> : $request
  );

  let assemblyFormat = "`(` operands `)` attr-dict `:` type(operands)";
}

def MPIAllreduceOp : EnzymeXLA_Op<"mpi.allreduce", []> {
  let summary = "Equivalent to "
                "`MPI_Allreduce(&sendbuf, &recvbuf, count, datatype, op, MPI_COMM_WORLD)`";

  let arguments = (
    ins AnyTensor : $sendbuf,
    AnyTensor : $inbuf,
    TensorOf<[I32]> : $count,
    EnzymeXLA_MPIDatatypeAttr:$datatype,
    EnzymeXLA_MPIOpAttr:$op
  );

  let results = (
    outs AnyTensor : $outbuf
  );

  let assemblyFormat = "`(` operands `)` prop-dict attr-dict `:` functional-type(operands, results)";
}

def MPIBcastOp : EnzymeXLA_Op<"mpi.bcast", []> {
  let summary = "Equivalent to "
                "`MPI_Bcast(&buf, count, datatype, root, MPI_COMM_WORLD)`";

  let arguments = (
    ins AnyTensor : $inbuf,
    TensorOf<[I32]> : $count,
    TensorOf<[I32]> : $root,
    EnzymeXLA_MPIDatatypeAttr:$datatype
  );

  let results = (
    outs AnyTensor : $outbuf
  );

  let assemblyFormat = "`(` operands `)` prop-dict attr-dict `:` functional-type(operands, results)";
}

#endif // ENZYMEXLA_OPS
