//===- Passes.td - EnzymeXLA pass tablegen macros  ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_PASSES
#define ENZYMEXLA_PASSES

include "mlir/Pass/PassBase.td"

def TestPolymerPass : Pass<"test-polymer"> {
  let dependentDialects = [
    "enzymexla::EnzymeXLADialect",
  ];
}

def CanonicalizeLoopsPass : InterfacePass<"canonicalize-loops", 
                                          "mlir::FunctionOpInterface"> {
  let summary = "Canonicalize loops";
  let dependentDialects = ["affine::AffineDialect"];
  let options = [
    Option<"speculate_if", "speculate_if", "bool",
           /*default=*/"false",
	   "Whether to speculate if statement bodies">,
    Option<"speculate_partial_if", "speculate_partial_if", "bool",
           /*default=*/"false",
	   "Whether to partially speculate if statement bodies">
  ];
}

def DialectCanonicalize : Pass<"dialect-canonicalize"> {
  let summary = "Canonicalize specific dialects listed in options";
  let options = [
    ListOption<"dialects", "dialects", "std::string",
               "List of dialects to fetch canonicalization patterns from">,
    Option<"maxNumRewrites", "max-num-rewrites", "uint64_t",
           /*default=*/"static_cast<uint64_t>(-1)",
           "Maximum number of rewrites to apply (default -1: unlimited)">,
    Option<"maxIterations", "max-iterations", "uint64_t",
           /*default=*/"static_cast<uint64_t>(-1)",
           "Maximum number of times a pattern can be applied (default -1: "
           "inherit from the driver)">,
    Option<"enableFolding", "enable-folding", "bool", "true",
           "Perform folding">,
    Option<"enableConstantCSE", "enable-constant-cse", "bool", "true",
           "Deduplicate constants">,
  ];
}

def RemoveDuplicateFuncDefPass
    : Pass<"remove-duplicate-func-def", "mlir::ModuleOp"> {
  let summary = "Remove duplicate function definitions";
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def PropagateConstantBoundsPass
    : Pass<"propagate-constant-bounds", "ModuleOp"> {
  let summary = "Propagate constant bounds";
  let description = [{
    Propagate constant bounds information:
    1. thread index 
    2. Block dimension 
    3. Block index.
    Additionally, set all the following attributes for all kernel pointers:
    1. align 128
    2. no alias 
    3. dereferenceable = tensor.size() * sizeof(element_type)
  }];
  let dependentDialects = [
    "mlir::LLVM::LLVMDialect",
    "mlir::NVVM::NVVMDialect"
  ];
}

def MarkFunctionMemoryEffectsPass : Pass<"mark-func-memory-effects", "ModuleOp"> {
  let summary = "Attach enzymexla.memory_effects attribute summarizing memory access";
  let dependentDialects = [
    "mlir::LLVM::LLVMDialect",
    "memref::MemRefDialect",
  ];
  let options = [
    Option<
      /*C++ variable name=*/"max_iterations",
      /*CLI argument=*/"max_iterations",
      /*type=*/"int32_t",
      /*default=*/"8",
      /*description=*/"propgate memory effects up to this many iterations (only for call graphs with cycles)">,
    Option<
      /*C++ variable name=*/"assume_no_memory_effects",
      /*CLI argument=*/"assume_no_memory_effects",
      /*type=*/"bool",
      /*default=*/"false",
      /*description=*/"assume no memory effects for ops not implementing MemoryEffectOpInterface">];
}

def ArithRaisingPass : Pass<"arith-raise"> {
  let summary = "Raise Arith to mhlo";
  let dependentDialects = [
    "arith::ArithDialect",
    "mhlo::MhloDialect",
    "stablehlo::StablehloDialect",
    "chlo::ChloDialect",
    "enzyme::EnzymeDialect"
  ];
  let options = [Option<
      /*C++ variable name=*/"use_stablehlo",
      /*CLI argument=*/"stablehlo",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Whether to raise to stablehlo vs mhlo">];
}

def MultiFloatConversionPass : Pass<"multi-float-conversion"> {
  let summary = "Rewrite floating-point computations to use multi-float representation (tensor of 2xY).";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "tensor::TensorDialect",
    "arith::ArithDialect",
  ];
  let options = [
    Option<"sourceType", "source-type", "std::string", "\"f64\"", "Source floating-point type (e.g., f64, f32)">,
    Option<"targetType", "target-type", "std::string", "\"f32\"", "Target floating-point type (e.g., f32, f16, bf16)">,
    Option<"concatDimension", "concat-dimension", "std::string", "\"first\"", "Dimension to concatenate ('first' or 'last')">,
    Option<"expansionSize", "expansion-size", "int32_t", "2", "Number of limbs for expansion (1 or 2)">,
    Option<"convertSignatures", "convert-signatures", "bool", "false", "Whether to convert function signatures">,
    Option<"divSubsteps", "div-substeps", "int32_t", "0", "Number of Newton-Raphson iterations for division (0 for Dekker's algorithm)">,
    Option<"dotGeneralToReduce", "dot-general-to-reduce", "bool", "true", "Whether to rewrite dot_general to mul + reduce as preprocessing">,
    Option<"preciseReduce", "precise-reduce", "bool", "false", "Whether to use precise MultiFloat reduction with custom addition in block">,
  ];
}

def LowerComplexOperationsPass : Pass<"lower-complex-operations"> {
  let summary = "Lower operations on complex-element tensor types to use real elements with an extra dimension.";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "tensor::TensorDialect",
    "arith::ArithDialect",
  ];
  let options = [
    Option<"concatDimension", "concat-dimension", "std::string", "\"first\"", "Dimension to concatenate ('first' or 'last')">,
  ];
}

def TensorEmptyOpRaisingPass : Pass<"tensor-empty-raise"> {
  let summary = "Raise tensor.empty ops";
  let dependentDialects = [
    "tensor::TensorDialect",
    "stablehlo::StablehloDialect"
  ];
}

def KernelCastPass : Pass<"kernelcast", "func::FuncOp"> {
  let summary = "Cast GPU kernel floating point type based on enzymexla.float_type attribute";
  let dependentDialects = [
    "arith::ArithDialect",
    "func::FuncDialect",
  ];
}

def ConsumingInterpreterPass : Pass<"enzyme-consuming-transform-interpreter"> {
  let summary = "Run the transform interpreter and remove the script";
  let description =
      [{This pass isolates the transform script in a separate module,
        making it possible to apply the script to the anchor operation of the
            pass.}];
}

def EnzymeHLOOptPass : Pass<"enzyme-hlo-opt"> {
  let summary = "Optimize stablehlo";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "tensor::TensorDialect",
    "enzyme::EnzymeDialect",
    "enzymexla::EnzymeXLADialect",
    "chlo::ChloDialect"
  ];
  let options = [
    Option<
        /*C++ variable name=*/"all_finite",
        /*CLI argument=*/"all_finite",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Whether to raise to assume all variables are finite">,
    Option<
        /*C++ variable name=*/"licm_passes",
        /*CLI argument=*/"licm_passes",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Whether to run LICM passes">,
    Option<
        /*C++ variable name=*/"no_nan",
        /*CLI argument=*/"no_nan",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Whether to raise to assume no variables are nan">,
    Option<
        /*C++ variable name=*/"max_constant_expansion",
        /*CLI argument=*/"max_constant_expansion",
        /*type=*/"size_t",
        /*default=*/"1024",
        /*description=*/"Maximum size to expand constants into">,
    Option<
        /*C++ variable name=*/"max_iterations",
        /*CLI argument=*/"max_iterations",
        /*type=*/"int64_t",
        /*default=*/"100",
        /*description=*/"Maximum number of pattern iterations">,
    Option<
        /*C++ variable name=*/"top_down",
        /*CLI argument=*/"top_down",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Use top down traversal">,
    Option<
        /*C++ variable name=*/"cse",
        /*CLI argument=*/"cse",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Run CSE alongside">,
    Option<
        /*C++ variable name=*/"passses",
        /*CLI argument=*/"passses",
        /*type=*/"uint64_t",
        /*default=*/"24575",
        /*description=*/"Additional optimization passes">,
    Option<
        /*C++ variable name=*/"enable_convert_to_convolution",
        /*CLI argument=*/"enable_convert_to_convolution",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Enable convert to convolution">,
    Option<
        /*C++ variable name=*/"enable_auto_batching_passes",
        /*CLI argument=*/"enable_auto_batching_passes",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Enable auto batching passes">,
    Option<
        /*C++ variable name=*/"structured_tensors_detection",
        /*CLI argument=*/"structured_tensors_detection",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Enable detection of structured tensor operations (syrk, symm, etc.)">,
    Option<
        /*C++ variable name=*/"dot_general_precision",
        /*CLI argument=*/"dot_general_precision",
        /*type=*/"int64_t",
        /*default=*/"0",
        /*description=*/"Precision config for formed dot_general ops (0=default/omitted, 1=HIGH, 2=HIGHEST)">,
    Option<
        /*C++ variable name=*/"convolution_precision",
        /*CLI argument=*/"convolution_precision",
        /*type=*/"int64_t",
        /*default=*/"0",
        /*description=*/"Precision config for formed convolution ops (0=default/omitted, 1=HIGH, 2=HIGHEST)">
  ];
}

def EnzymeHLOUnrollPass : Pass<"enzyme-hlo-unroll"> {
  let summary = "Unroll stablehlo";
  let dependentDialects =
      ["stablehlo::StablehloDialect", "tensor::TensorDialect"];
  let options = [
    Option<
        /*C++ variable name=*/"maxNumIterations",
        /*CLI argument=*/"max-num-iterations",
        /*type=*/"int",
        /*default=*/"-1",
        /*description=*/"Only unroll if total iterations is less than this value. If -1, no limit.">,
    Option<
        /*C++ variable name=*/"maxOperationThreshold",
        /*CLI argument=*/"max-operation-threshold",
        /*type=*/"int",
        /*default=*/"-1",
        /*description=*/"Only unroll if total operations is less than this value. If -1, no limit.">,
    Option<
        /*C++ variable name=*/"maxBoundedIterations",
        /*CLI argument=*/"max-bounded-iterations",
        /*type=*/"int",
        /*default=*/"-1",
        /*description=*/"A loop whose limit is only bounded unrolls to at most this many trips. If -1, as max-num-iterations.">,
    Option<
        /*C++ variable name=*/"boundedGuardIf",
        /*CLI argument=*/"bounded-guard-if",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Put the copies past a bounded loop's certain trips under a stablehlo.if rather than run them and select their results.">
  ];
}

def CanonicalizeElementwiseShapesPass
    : Pass<"canonicalize-elementwise-shapes"> {
  let summary = "Give each maximal elementwise chain a single tensor shape";
  let description = [{
    `stablehlo.reshape` preserves the linearized element order, so two shapes
    with the same number of elements denote the same buffer and a reshape
    between them is a bitcast. Reshape propagation is free to move such a
    reshape across an elementwise op, and doing so is neutral in isolation.

    It stops being neutral once a value in the chain is consumed at more than
    one of those shapes, which is common after differentiation: the primal
    reads an intermediate at the propagated shape while the reverse pass reads
    it at the pre-propagation shape. The chain then straddles two
    bitcast-equivalent shapes. XLA groups elementwise producers into a fusion
    by shape, so a chain whose shape changes part way through can no longer be
    fused into the op consuming it, and that consumer -- typically a transpose
    -- is emitted as a standalone kernel instead of absorbing the chain.

    This pass repairs that. For each maximal chain of elementwise ops connected
    through bitcast reshapes, it picks the shape minimizing the number of
    reshapes materialized at the chain boundary and rewrites the whole chain
    into it, leaving reshapes only where a value genuinely escapes to a
    consumer wanting a different shape. It never increases the boundary reshape
    count, and does not duplicate arithmetic.
  }];
  let dependentDialects = ["stablehlo::StablehloDialect"];
}

def EnzymeRefineArgumentsPass : Pass<"enzyme-refine-arguments", "ModuleOp"> {
  let summary = "Refine function arguments with potential type conversion.";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "tensor::TensorDialect",
  ];
  let options = [
    ListOption<"refinedTypesOption", "refined-types", "std::string",
               "List of refined types for function arguments">
  ];
}

def PrintPass : Pass<"print"> {
  let summary = "Print the module";
  let options = [Option<
      /*C++ variable name=*/"use_stdout",
      /*CLI argument=*/"stdout",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Whether to print to stdout (vs stderr)">,
      Option</*C++ variable name=*/"debug",
      /*CLI argument=*/"debug",
      /*type=*/"bool",
      /*default=*/"false",
      /*description=*/"Whether to print to stdout (vs stderr)">,
      Option</*C++ variable name=*/"generic",
      /*CLI argument=*/"generic",
      /*type=*/"bool",
      /*default=*/"false",
      /*description=*/"Whether to print to generic mlir form">,
      Option</*C++ variable name=*/"filename",
      /*CLI argument=*/"filename",
      /*type=*/"std::string",
      /*default=*/"",
      /*description=*/"If not-empty, will print the module to a file">,
      ];
}

def SortMemory : Pass<"sort-memory"> {
  let summary = "Sort memory accesses";
}

def LowerAlignedAffineAccessesPass
    : Pass<"lower-aligned-affine-accesses"> {
  let summary = "Lower affine accesses that carry an alignment attribute to "
                "memref accesses that keep it";
  let description = [{
    llvm-to-affine-access records the alignment of the access it raised as an
    attribute on the affine.load/affine.store it made. Upstream lower-affine
    rebuilds those as memref accesses without carrying attributes over, so the
    recorded alignment is lost and the final llvm access is emitted at the
    element type's ABI alignment -- which may promise more than the pointer
    holds (a 16-byte member swap clang emits as `load i128, align 8`).

    Run before lower-affine, this lowers exactly the accesses that carry an
    alignment attribute, keeping their attributes; lower-affine handles the
    affine.apply this leaves behind, and everything else, as before.
  }];
  let dependentDialects = [
    "affine::AffineDialect",
    "memref::MemRefDialect",
  ];
}

def HoistAllocasPass : Pass<"hoist-allocas"> {
  let summary = "Move stack allocations to the start of the region that frees "
                "them";
  let dependentDialects = [
    "LLVM::LLVMDialect",
    "memref::MemRefDialect",
  ];
}

def InvokeToCallPass : Pass<"invoke-to-call"> {
  let summary = "Call, rather than invoke, the callees that cannot unwind";
  let dependentDialects = [
    "LLVM::LLVMDialect",
  ];
}

def StripDeadPersonalityPass : Pass<"strip-dead-personality"> {
  let summary = "Drop the personality of functions that have no landing pad, "
                "so the inliner accepts them";
  let dependentDialects = [
    "LLVM::LLVMDialect",
  ];
}

def DiscardUnreferencedLinkoncePass
    : Pass<"discard-unreferenced-linkonce"> {
  let summary = "Erase linkonce function definitions nothing references";
  let dependentDialects = [
    "LLVM::LLVMDialect",
  ];
}

def RestorePreserveNVVMPass : Pass<"restore-preserve-nvvm"> {
  let summary = "Undo PreserveNVVM(Begin)'s linkage and inlining fixups once "
                "the raising has consumed the calls they protected";
  let dependentDialects = [
    "LLVM::LLVMDialect",
  ];
}

def SortBlockMemoryPass : Pass<"sort-block-memory"> {
  let summary = "Hoist non-overlapping loads to the start of their block and "
                "sink stores to the end";
  let dependentDialects = [
    "affine::AffineDialect",
  ];
}

def PrintLocationPass : Pass<"print-location"> {
  let summary = "Print locations of attributed operations";
  let options = [Option<
      /*C++ variable name=*/"shouldPrint",
      /*CLI argument=*/"print",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Whether to print the location">,
    Option<
      /*C++ variable name=*/"shouldAttach",
      /*CLI argument=*/"attach",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Whether to attach the location as attribute">,
    ];
}

def SROAWrappersPass : Pass<"sroa-wrappers", "mlir::ModuleOp"> {
  let summary = "Run LLVM SROA (Scalar Replacement of Aggregates)";
  let dependentDialects = [
    "mlir::LLVM::LLVMDialect", "mlir::DLTIDialect", "mlir::NVVM::NVVMDialect",
    "mlir::arith::ArithDialect", "mlir::math::MathDialect"
  ];
  let options = [
    Option<
        /*C++ variable name=*/"dump_prellvm",
        /*CLI argument=*/"dump_prellvm",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Whether to dump LLVM before optimizations">,
    Option<
        /*C++ variable name=*/"dump_postllvm",
        /*CLI argument=*/"dump_postllvm",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Whether to dump LLVM after optimizations">,
    Option<
        /*C++ variable name=*/"instcombine",
        /*CLI argument=*/"instcombine",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Whether to run instcombine">,
    Option<
        /*C++ variable name=*/"instsimplify",
        /*CLI argument=*/"instsimplify",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Whether to run instsimplify">,
    Option<
        /*C++ variable name=*/"sroa",
        /*CLI argument=*/"sroa",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Whether to run instsimplify">,
    Option<
        /*C++ variable name=*/"set_private",
        /*CLI argument=*/"set_private",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Whether to run instsimplify">,
    Option<
        /*C++ variable name=*/"attributor",
        /*CLI argument=*/"attributor",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Whether to run instsimplify">,
  ];
}

def SplitBranchedAccessesPass : Pass<"split-branched-accesses"> {
  let summary = "Do an access whose index a branch chose in each arm instead";
  let description = [{
    An access at an index chosen between constants by a branch names no slot
    the store forwarding can see. Doing it in each arm, at the constant that
    arm chose, gives a constant index there, and the arithmetic in between
    rides along and folds.
  }];
  let dependentDialects = ["affine::AffineDialect", "arith::ArithDialect",
                           "memref::MemRefDialect", "scf::SCFDialect",
  ];
}

def CanonicalizeParallelPass : Pass<"canonicalize-parallel"> {
  let summary = "Canonicalize top-level ops in parallel, confining region simplification to each";
  let options = [Option<
      "parallel", "parallel", "bool", "false",
      "Rewrite top-level ops on the context's thread pool; without it "
      "they are processed serially, still confining region "
      "simplification to each op">];
}

def LibDeviceFuncsRaisingPass : Pass<"libdevice-funcs-raise"> {
  let summary = "Raise libdevice function calls to arith/math operations";
  let dependentDialects = [
    "arith::ArithDialect",
    "enzyme::EnzymeDialect",
    "enzymexla::EnzymeXLADialect",
    "math::MathDialect",
    "gpu::GPUDialect",
  ];
  let options = [
    Option<
        /*C++ variable name=*/"remove_freeze",
        /*CLI argument=*/"remove_freeze",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Whether to remove llvm freeze operations">,
  ];
}

def ConvertPolygeistToLLVM
    : Pass<"convert-polygeist-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert scalar and vector operations from the Standard to the "
                "LLVM dialect";
  let description = [{
    Convert standard operations into the LLVM IR dialect operations.

        ####Input invariant

        - operations including : arithmetic on integers and floats,
        constants, direct calls, returns and branches;
    -no `tensor` types;
    -all `vector` are one - dimensional;
    -all blocks are reachable by following the successors of the first basic
        block;

    If other operations are present and their results are required by the LLVM
        IR dialect operations,
        the pass will
                fail.Any LLVM IR operations or types already present in the IR
                    will be kept as is
                        .

            ####Output IR

                Functions converted to LLVM IR.Function arguments types are
                    converted one -
            to - one.Function results are converted one - to - one and,
        in case more than 1 value is returned,
        packed into an LLVM
            IR struct type.Function calls and returns are updated accordingly
                .Block argument types are updated to use LLVM IR types.
  }];
  let dependentDialects = [
    "enzymexla::EnzymeXLADialect",
    "func::FuncDialect",
    "LLVM::LLVMDialect",
    "memref::MemRefDialect",
    "gpu::GPUDialect",
    "arith::ArithDialect",
    "cf::ControlFlowDialect",
    "scf::SCFDialect",
    "NVVM::NVVMDialect",
    "ROCDL::ROCDLDialect"
  ];
  let options =
      [Option<
           "useBarePtrCallConv", "use-bare-ptr-memref-call-conv", "bool",
           /*default=*/"false",
           "Replace FuncOp's MemRef arguments with bare pointers to the MemRef "
           "element types">,
       Option<"indexBitwidth", "index-bitwidth", "unsigned",
              /*default=kDeriveIndexBitwidthFromDataLayout*/ "0",
              "Bitwidth of the index type, 0 to use size of machine word">,
       Option<"dataLayout", "data-layout", "std::string",
              /*default=*/"\"\"",
              "String description (LLVM format) of the data layout that is "
              "expected on the produced module">,
       Option<"useCStyleMemRef", "use-c-style-memref", "bool",
              /*default=*/"true",
              "Use C-style nested-array lowering of memref instead of "
              "the default MLIR descriptor structure">,
       Option<"use_async", "use_async", "bool",
              /*default=*/"false",
              "Use C-style nested-array lowering of memref instead of "
              "the default MLIR descriptor structure">,
       Option<
           "preserveXLAFuncs", "preserve-xla-funcs", "bool",
           /*default=*/"false",
           "Leave functions holding StableHLO or tensor-typed signatures "
           "(and their bodies) untouched instead of erasing them, so the pass "
           "can run on a module that still contains the XLA host program">,
       Option<
           "cudaGetKernel", "cuda-get-kernel", "bool",
           /*default=*/"false",
           "Resolve CUDA kernels with cudaGetKernel in the module constructor "
           "and pass the resulting cudaKernel_t handle to runtime calls">,
       Option<
           /*C++ variable name=*/"backend",
           /*CLI argument=*/"backend",
           /*type=*/"std::string",
           /*default=*/"\"cpu\"",
           /*description=*/"HW backend">];
}

def DelinearizeIndexingPass : Pass<"delinearize-indexing"> {
  let summary = "Delinearize indexing";
  let dependentDialects = [
    "affine::AffineDialect",
    "enzymexla::EnzymeXLADialect",
  ];
}


def LowerKernelPass : Pass<"lower-kernel"> {
  let summary = "Lower kernel calls to backend-specific JIT wrappers";
  let description = [{
    Lowers `enzymexla.kernel_call` operations to `enzymexla.jit_call` wrappers
    for the selected `backend` (`cuda` or `cpu`), deduplicating emitted wrappers
    within each pass invocation. On the `cuda` backend, deduplicates launch
    wrappers keyed on `(callee, launch dims, shmem, cluster dims)`. On the `cpu`
    backend, lowers each kernel body into an `affine.parallel` loop over its 6-D
    grid and block dimensions and deduplicates wrappers keyed on `(callee,
    launch dims, call-site input types)`.
  }];
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "gpu::GPUDialect", 
    "func::FuncDialect",
    "affine::AffineDialect",
    "scf::SCFDialect",
    "arith::ArithDialect",
    "tensor::TensorDialect",
    "enzymexla::EnzymeXLADialect",
    "LLVM::LLVMDialect"
  ];

  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cuda\"",
        /*description=*/"HW backend">,
  ];
}

def LowerKernelToPolygeistPass
    : Pass<"lower-kernel-to-polygeist", "mlir::ModuleOp"> {
  let summary = "Expose kernel calls as differentiable parallel loops";
  let description = [{
    Replaces each kernel_call by a jit_call of a new function taking the
    kernel's pointer arguments, which runs the kernel body over an
    affine.parallel of its grid and blocks. With `gpu-wrapper`, the loop is
    in a gpu_wrapper so that it runs on the device; without, it runs on the
    host.
  }];
  let options = [
    Option<
      /*C++ variable name=*/"gpuWrapper",
      /*CLI argument=*/"gpu-wrapper",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Run the kernel body in a gpu_wrapper, on the device, rather than on the host">
  ];
  let dependentDialects = [
    "affine::AffineDialect",
    "arith::ArithDialect",
    "enzymexla::EnzymeXLADialect",
    "func::FuncDialect",
    "LLVM::LLVMDialect",
    "memref::MemRefDialect",
    "scf::SCFDialect",
  ];
}

def JITCallToJITRegionPass : Pass<"jit-call-to-jit-region", "mlir::ModuleOp"> {
  let summary = "Inline jit_calls into jit_regions";
  let description = [{
    Replaces each jit_call of a single-block function returning nothing, whose
    arguments are pointers or memrefs holding its tensor operands, by a
    jit_region running a copy of the function's body on the buffers of the
    operands. Pointer arguments are pointers to the buffers. Calls of other
    functions are left alone, and private functions left without uses are
    erased.
  }];
  let dependentDialects = [
    "enzymexla::EnzymeXLADialect",
    "memref::MemRefDialect",
  ];
}

def JITRegionToJITCallPass : Pass<"jit-region-to-jit-call", "mlir::ModuleOp"> {
  let summary = "Outline jit_regions into functions called by jit_calls";
  let description = [{
    Moves the body of each jit_region into a new private function taking the
    region's buffers as memref arguments, and replaces the region by a
    jit_call of that function with the same operands, aliases and attributes.
    Constants defined above the region and used in it are cloned into the
    function. Its gpu_wrappers are placed in async.executes waiting on the
    stream XLA runs the jit_call on, which convert-parallel-to-gpu1 gives to
    the kernels it launches.
  }];
  let dependentDialects = [
    "async::AsyncDialect",
    "enzymexla::EnzymeXLADialect",
    "func::FuncDialect",
    "gpu::GPUDialect",
  ];
}

def LowerEnzymeXLALinalgPass : Pass<"lower-enzymexla-linalg"> {
  let summary = "Lower enzymexla linalg ops";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzymexla::EnzymeXLADialect",
    "LLVM::LLVMDialect",
    "enzyme::EnzymeDialect",
  ];

  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
    Option<
        /*C++ variable name=*/"blasIntWidth",
        /*CLI argument=*/"blas_int_width",
        /*type=*/"int",
        /*default=*/"64",
        /*description=*/"Blas int width (32 or 64). Only used for CPU backend.">,
  ];
}

def LowerEnzymeXLAMPIPass : Pass<"lower-enzymexla-mpi"> {
  let summary = "Lower MPI Ops to LLVM";
  let dependentDialects = [
    "enzymexla::EnzymeXLADialect",
    "gpu::GPUDialect", 
    "LLVM::LLVMDialect",
  ];
  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
    Option<
        /*C++ variable name=*/"ncclCommPtr",
        /*CLI argument=*/"ncclCommPtr",
        /*type=*/"size_t",
        /*default=*/"0",
        /*description=*/"Pointer to nccl communicator instance">,
  ];
}

def FuseJITPass : Pass<"fuse-jit", "mlir::ModuleOp"> {
  let summary = "Fuse JIT calls";
  let dependentDialects = [
    "enzymexla::EnzymeXLADialect",
    "LLVM::LLVMDialect",
    "stablehlo::StablehloDialect",
  ];
  let options = [
    Option<
        /*C++ variable name=*/"top_down",
        /*CLI argument=*/"top_down",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Use top down traversal">,
    Option<
        /*C++ variable name=*/"dag",
        /*CLI argument=*/"dag",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Fuse JIT calls connected by data dependency">,
    Option<
        /*C++ variable name=*/"adjacent",
        /*CLI argument=*/"adjacent",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Fuse communication JIT calls separated only by ops "
                        "without memory effects">,
    ];
}

def LowerEnzymeXLALapackPass : Pass<"lower-enzymexla-lapack"> {
  let summary = "Lower enzymexla.lapack ops to stablehlo";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "chlo::ChloDialect",
    "enzymexla::EnzymeXLADialect",
    "LLVM::LLVMDialect",
    "enzyme::EnzymeDialect",
  ];

  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
    Option<
        /*C++ variable name=*/"blasIntWidth",
        /*CLI argument=*/"blas_int_width",
        /*type=*/"int",
        /*default=*/"64",
        /*description=*/"Blas int width (32 or 64). Only used for CPU backend.">,
  ];
}

def LowerEnzymeXLABLASPass : Pass<"lower-enzymexla-blas"> {
  let summary = "Lower enzymexla.blas ops to stablehlo";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzymexla::EnzymeXLADialect",
    "LLVM::LLVMDialect",
  ];

  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
    Option<
        /*C++ variable name=*/"blasIntWidth",
        /*CLI argument=*/"blas_int_width",
        /*type=*/"int",
        /*default=*/"64",
        /*description=*/"Blas int width (32 or 64). Only used for CPU backend.">,
    Option<
        /*C++ variable name=*/"dot_general_precision",
        /*CLI argument=*/"dot_general_precision",
        /*type=*/"int64_t",
        /*default=*/"0",
        /*description=*/"Fallback precision config for dot_general ops emitted during BLAS lowering (0=default/omitted, 1=HIGH, 2=HIGHEST)">,
  ];
}

def LowerImpulseToStableHLOPass : Pass<"lower-impulse-to-stablehlo"> {
  let summary = "Lower Impulse dialect ops to StableHLO";
  let description = [{
    Lower Impulse dialect ops (loop, dot, cholesky, triangular_solve, random, etc.)
    to StableHLO dialect operations.
  }];
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "chlo::ChloDialect",
    "arith::ArithDialect",
    "func::FuncDialect",
    "enzyme::EnzymeDialect",
    "impulse::ImpulseDialect",
  ];

  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
    Option<
        /*C++ variable name=*/"debugDump",
        /*CLI argument=*/"debug-dump",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Enable debug dump">,
  ];
}

def LowerImpulseTraceOpsPass : Pass<"lower-impulse-trace-ops"> {
  let summary = "Lower Impulse trace manipulation ops to JIT calls";
  let description = [{
    Lower Impulse ops that requires JIT calls
  }];
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzymexla::EnzymeXLADialect",
    "LLVM::LLVMDialect",
    "func::FuncDialect",
    "impulse::ImpulseDialect",
  ];

  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
  ];
}

def LowerEnzymeXLAMathPass : Pass<"lower-enzymexla-math"> {
  let summary = "Lower enzymexla math ops to stablehlo";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "chlo::ChloDialect",
    "enzymexla::EnzymeXLADialect",
    "enzyme::EnzymeDialect",
  ];
  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
    Option<
        /*C++ variable name=*/"decomposeTpuFma",
        /*CLI argument=*/"decompose-tpu-fma",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Always decompose stablehlo.fma to multiply and add on TPU">,
  ];
}

def LowerEnzymeXLAMLPass : Pass<"lower-enzymexla-ml"> {
  let summary = "Lower enzymexla math ops to stablehlo (deprecated alias for lower-enzymexla-math)";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "chlo::ChloDialect",
    "enzymexla::EnzymeXLADialect",
    "enzyme::EnzymeDialect",
  ];
  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
    Option<
        /*C++ variable name=*/"decomposeTpuFma",
        /*CLI argument=*/"decompose-tpu-fma",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Always decompose stablehlo.fma to multiply and add on TPU">,
  ];
}

def RaiseTritonCustomCallPass : Pass<"raise-triton-custom-call"> {
  let summary = "Raise triton custom kernel call";
  let dependentDialects = [
    "triton::TritonDialect",
    "mlir::enzymexla::triton_ext::TritonExtDialect",
    "stablehlo::StablehloDialect"
  ];
}

def MarkJITCallCommandBufferCompatible
    : Pass<"mark-jit-call-command-buffer-compatible", "mlir::ModuleOp"> {
  let summary = "Mark jit_calls that can be recorded into a CUDA graph";
  let description = [{
    Attaches `enzymexla.command_buffer_compatible` to each jit_call whose
    kernel launches can be captured once into a command buffer and
    replayed for the same arguments.
  }];
}

def LowerJITPass : Pass<"lower-jit"> {
  let summary = "Lower jit call to custom call";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzyme::EnzymeDialect",
    "LLVM::LLVMDialect"
  ];

  let options = [
    Option<
        /*C++ variable name=*/"jit",
        /*CLI argument=*/"jit",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Whether to jit the kernel">,
    Option<
        /*C++ variable name=*/"dump_final_module",
        /*CLI argument=*/"dump_final_module",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"whether to dump the final module before jit">,
  ];
}

def MapSymbolPass : Pass<"map-symbol"> {
  let summary = "Register a symbol to address mapping";
  let description = [{
    Register a symbol to address mapping, mainly used for JIT.

    This pass is not thought to be used on a regular pipeline. It exists because
    some transformation passes fail to run when run through `enzymexlamlir-opt`. 
    As they rely on taking symbols from the symbol table, it fails because such
    symbols are registered on runtime initialization by a frontend (e.g.
    Reactant).

    This pass is a workaround to register the symbols with mock values as if you
    were calling `EnzymeJaxMapSymbol`. This pass should only be used for
    testing.
  }];
  let dependentDialects = [];
  let options = [
    ListOption<
      /*C++ variable name=*/"symbols",
      /*CLI argument=*/"symbols",
      /*type=*/"std::string",
      /*description=*/"List of symbols to register with mock values">
  ];
}

//===----------------------------------------------------------------------===//
// LLVMToControlFlow
//===----------------------------------------------------------------------===//

def ConvertLLVMToControlFlowPass : Pass<"convert-llvm-to-cf"> {
  let summary = "Convert LLVM cf operations to the ControlFlow dialect";
  let dependentDialects = ["cf::ControlFlowDialect"];
}

//===----------------------------------------------------------------------===//
// ControlFlowToSCF
//===----------------------------------------------------------------------===//

def EnzymeLiftControlFlowToSCFPass : Pass<"enzyme-lift-cf-to-scf"> {
  let summary = "Lift ControlFlow dialect to SCF dialect";
  let description = [{
    Lifts ControlFlow operations to SCF dialect operations.

    This pass is prefixed with "lift" instead of "convert" as it is not always
    guaranteed to replace all ControlFlow ops.
    If a region contains only a single kind of return-like operation, all
    ControlFlow operations will be replaced successfully.
    Otherwise a single ControlFlow switch branching to one block per return-like
    operation kind remains.

    This pass may need to create unreachable terminators in case of infinite
    loops, which is only supported for 'func.func' for now. If you potentially
    have infinite loops inside CFG regions not belonging to 'func.func',
    consider using `transformCFGToSCF` function directly with corresponding
    `CFGToSCFInterface::createUnreachableTerminator` implementation.
  }];

  let dependentDialects = [
    "scf::SCFDialect", "arith::ArithDialect", "ub::UBDialect",
    // TODO: This is only necessary until we have a
    //       ub.unreachable op.
    "func::FuncDialect"
  ];

  let options = [
    Option</*C++ variable name=*/"rewrite_index_switch",
           /*CLI argument=*/"rewrite_index_switch",
           /*type=*/"bool",
           /*default=*/"true",
           /*description=*/"Rewrite scf.index_switch to a chain of scf.if ops">
  ];
}

def LLVMToAffineAccessPass : Pass<"llvm-to-affine-access"> {
  let summary = "";
  let dependentDialects = ["LLVM::LLVMDialect", "enzyme::EnzymeDialect",
                           "memref::MemRefDialect", "affine::AffineDialect",
                           "vector::VectorDialect",
                           "enzymexla::EnzymeXLADialect",
                           "vector::VectorDialect",
  ];
}

def SimplifyAffineExprsPass : Pass<"simplify-affine-exprs"> {
  let summary = "";
  let dependentDialects = [
  ];
}

def LLVMToMemrefAccessPass : Pass<"llvm-to-memref-access"> {
  let summary = "";
  let dependentDialects = [
    "memref::MemRefDialect",
    "vector::VectorDialect",
  ];
}

def SCFCanonicalizeFor : Pass<"canonicalize-scf-for"> {
  let summary = "Run some additional canonicalization for scf::for";
  let dependentDialects = [
    "scf::SCFDialect",
    "math::MathDialect",
    "ub::UBDialect",
  ];
}

def AffineCFG : Pass<"affine-cfg"> {
  let summary = "Replace scf.if and similar with affine.if";
  let dependentDialects = [
    "scf::SCFDialect",
    "affine::AffineDialect",
    "enzyme::EnzymeDialect",
  ];
  let options = [
    Option<
      /*C++ variable name=*/"enable_split_on_affine_if_constants",
      /*CLI argument=*/"enable_split_on_affine_if_constants",
      /*type=*/"bool",
      /*default=*/"false",
      /*description=*/"Enable the SplitOnAffineIfConstants pattern">,
    ];
}

def CuDNNHLOOpt : Pass<"enzymexla-cudnn-hlo-opt"> {
  let summary = "Optimize stablehlo to emit cuDNN specific optimizations";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzymexla::EnzymeXLADialect",
  ];
}

def GPULaunchRecognition : Pass<"gpu-launch-recognition"> {
  let summary = "Recognize and convert GPU kernel launches to GPU dialect operations";
  let dependentDialects = [
    "enzymexla::EnzymeXLADialect",
    "arith::ArithDialect", 
    "gpu::GPUDialect",
    "mlir::NVVM::NVVMDialect",
    "mlir::ROCDL::ROCDLDialect",
    "mlir::DLTIDialect"
  ];
  let options = [
    Option<
       /*C++ variable name=*/"use_launch_func",
       /*CLI argument=*/"use_launch_func",
       /*type=*/"bool",
       /*default=*/"false",
       /*description=*/"Convert Periodic Concat to Manual Computation with CollectivePermute">,
    Option<
      /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cuda\"",
        /*description=*/"HW backend">,
    Option<"indexBitwidth", "index-bitwidth", "unsigned", /*default=*/"64",
           "Bitwidth of the index type in the data layout of created GPU modules">
    ];
}

def MergeGPUModulesPass : Pass<"merge-gpu-modules", "mlir::ModuleOp"> {
  let summary = "Merge all gpu modules into one";
  let dependentDialects = ["func::FuncDialect", "LLVM::LLVMDialect", "gpu::GPUDialect"];
}

def DeduplicateGPUModulesPass
    : Pass<"deduplicate-gpu-modules", "mlir::ModuleOp"> {
  let summary = "Deduplicate structurally equivalent gpu.module operations";
  let dependentDialects = ["gpu::GPUDialect"];
}

def DemoteGPUIndexBitwidthPass
    : Pass<"demote-gpu-index-bitwidth", "mlir::gpu::GPUModuleOp"> {
  let summary = "Use a 32-bit index in GPU modules where it provably cannot "
                "overflow";
  let description = [{
    Sets `index = 32` in the data layout of a `gpu.module` whose `index`
    values provably fit in a signed 32-bit integer, so that
    `convert-polygeist-to-llvm` lowers the module's `index` to `i32`.

    The proof runs an integer range analysis over the module. The launch
    sizes of a kernel are bounded by its `known_block_size` and
    `known_grid_size` attributes, which `gpu-kernel-outlining` sets from
    constant launch sizes, or else by the hardware limits; its integer
    arguments are unbounded. A module keeps its index bitwidth if any of its
    live `index` values may not fit, if an operation lowers to arithmetic on
    `index` the analysis does not see (a loop increment, a linearized memory
    address or an allocation size) that may not fit, or if it contains an
    operation the pass does not know how a narrower `index` affects.
  }];
  let dependentDialects = ["mlir::DLTIDialect"];
  let options = [
    Option<"emitRemarks", "emit-remarks", "bool", /*default=*/"false",
           "Emit a remark on the operation that keeps a GPU module from "
           "being demoted">
  ];
}

def ConvertParallelToGPU1 : Pass<"convert-parallel-to-gpu1"> {
  let summary = "Convert parallel loops to gpu";
  let dependentDialects = ["func::FuncDialect", "LLVM::LLVMDialect", "memref::MemRefDialect", "gpu::GPUDialect", "scf::SCFDialect"];
  let options = [
    Option<"arch", "arch", "std::string", /*default=*/"\"sm_60\"", "Target GPU architecture">,
    Option<"emitAlternatives", "emit-alternatives", "bool", /*default=*/"false",
           "Emit multiple block-size alternatives for autotuning">,
    Option<"blockSize", "block-size", "unsigned", /*default=*/"0",
           "Block size to split kernels with; 0 picks one automatically">
  ];
}

def ConvertParallelToGPU2 : Pass<"convert-parallel-to-gpu2"> {
  let summary = "Convert parallel loops to gpu";
  let dependentDialects = ["func::FuncDialect", "LLVM::LLVMDialect", "memref::MemRefDialect", "gpu::GPUDialect", "mlir::NVVM::NVVMDialect", "mlir::ROCDL::ROCDLDialect"];
  let options = [
    Option<
       /*C++ variable name=*/"emitGPUKernelLaunchBounds",
       /*CLI argument=*/"emitGPUKernelLaunchBounds",
       /*type=*/"bool",
       /*default=*/"false",
       /*description=*/"Convert Periodic Concat to Manual Computation with CollectivePermute">,
    Option<
       /*C++ variable name=*/"backend",
       /*CLI argument=*/"backend",
       /*type=*/"std::string",
       /*default=*/"\"cuda\"",
       /*description=*/"Target backend (cuda or rocm)">,
    Option<"indexBitwidth", "index-bitwidth", "unsigned", /*default=*/"64",
           "Bitwidth of the index type in the data layout of created GPU modules">
  ];
}

def PolygeistMem2Reg : Pass<"polygeist-mem2reg"> {
  let summary = "Replace scf.if and similar with affine.if";
  let dependentDialects = [
    "arith::ArithDialect"
  ];
}

def OptimizeCommunication : Pass<"optimize-communication"> {
  let summary = "Optimize communication";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzymexla::EnzymeXLADialect",
    "sdy::SdyDialect",
  ];
  let options =
  [Option<
       /*C++ variable name=*/"periodic_concat",
       /*CLI argument=*/"periodic_concat",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert Periodic Concat to Manual Computation with CollectivePermute">,
       Option<
       /*C++ variable name=*/"rotate_comm",
       /*CLI argument=*/"rotate_comm",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert Rotate to Manual Computation with CollectivePermute">,
       Option<
       /*C++ variable name=*/"rotate_spmd",
       /*CLI argument=*/"rotate_spmd",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert Rotate to Spmd custom call">,
       Option<
       /*C++ variable name=*/"multi_buffer",
       /*CLI argument=*/"multi_buffer",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Force multi-X to buffer">,
       Option<
       /*C++ variable name=*/"multirotate_spmd",
       /*CLI argument=*/"multirotate_spmd",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert MultiRotate to Manual Computation with CollectivePermute">,
       Option<

       /*C++ variable name=*/"wrap_custom_call",

       /*CLI argument=*/"wrap_custom_call",

       /*type=*/"int",

       /*default=*/"0",

       /*description=*/"Convert Wrap to Spmd custom call">,
       Option<
       /*C++ variable name=*/"multirotate_custom_call",
       /*CLI argument=*/"multirotate_custom_call",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert MultiRotate to Spmd custom call">,
       Option<
       /*C++ variable name=*/"multislice_custom_call",
       /*CLI argument=*/"multislice_custom_call",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert MultiSlice to Spmd custom call">,
       Option<
       /*C++ variable name=*/"multipad_custom_call",
       /*CLI argument=*/"multipad_custom_call",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert MultiPad to Spmd custom call">,
       Option<
       /*C++ variable name=*/"rotate_to_pad_comm",
       /*CLI argument=*/"rotate_to_pad_comm",
       /*type=*/"int",
       /*default=*/"1",
       /*description=*/"Perform a rotate with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"wrap_comm",
       /*CLI argument=*/"wrap_comm",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert Wrap to Manual Computation with CollectivePermute">,
       Option<
       /*C++ variable name=*/"extend_comm",
       /*CLI argument=*/"extend_comm",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert Extend to Manual Computation with CollectivePermute">,
       Option<
       /*C++ variable name=*/"dus_to_pad_manual_comp_comm",
       /*CLI argument=*/"dus_to_pad_manual_comp_comm",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Perform a DUS with Padding with Manual Computation to optimize the communication">,
       Option</*C++ variable name=*/"dus_to_pad_comm",
       /*CLI argument=*/"dus_to_pad_comm",
       /*type=*/"int",
       /*default=*/"1",
       /*description=*/"Perform a DUS with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"dus_sink_slices_comm",
       /*CLI argument=*/"dus_sink_slices_comm",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Move the slices feeding the update of a DUS on a sharded dimension down to the DUS, recomputing the update at the full extent">,
       Option<
       /*C++ variable name=*/"dus_sink_slices_max_extra_percent",
       /*CLI argument=*/"dus_sink_slices_max_extra_percent",
       /*type=*/"int",
       /*default=*/"100",
       /*description=*/"Largest amount of discarded work dus_sink_slices_comm may add, as a percentage of the update's size along the dimension">,
       Option<
       /*C++ variable name=*/"concat_two_operands_comm",
       /*CLI argument=*/"concat_two_operands_comm",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Convert Concatenate two operands to Manual Computation with CollectivePermute">,
       Option<
       /*C++ variable name=*/"concat_to_dus",
       /*CLI argument=*/"concat_to_dus",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Perform a Concatenate with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"concat_to_dus_any",
       /*CLI argument=*/"concat_to_dus_any",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Perform a Concatenate with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"concat_to_rotatepad",
       /*CLI argument=*/"concat_to_rotatepad",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Perform a Concatenate with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"concat_to_pad_comm",
       /*CLI argument=*/"concat_to_pad_comm",
       /*type=*/"int",
       /*default=*/"1",
       /*description=*/"Perform a Concatenate with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"extend_to_pad_comm",
       /*CLI argument=*/"extend_to_pad_comm",
       /*type=*/"int",
       /*default=*/"1",
       /*description=*/"Perform an Extend with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"extend_to_pad_comm2",
       /*CLI argument=*/"extend_to_pad_comm2",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Perform an Extend with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"concat_two_dus_like",
       /*CLI argument=*/"concat_two_dus_like",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Perform a two-concat with pads and a manual select">,
       Option<
       /*C++ variable name=*/"extend_dus_like",
       /*CLI argument=*/"extend_dus_like",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Perform a two-concat with pads and a manual select">,
       Option<
       /*C++ variable name=*/"dus_of_concat_slices",
       /*CLI argument=*/"dus_of_concat_slices",
       /*type=*/"int",
       /*default=*/"2",
       /*description=*/"Optimize DUS of concat of slices">,
       Option<
       /*C++ variable name=*/"dus_of_pad_comm",
       /*CLI argument=*/"dus_of_pad_comm",
       /*type=*/"int",
       /*default=*/"1",
       /*description=*/"Decompose narrow sharded DUS of a single-use pad into a fill DUS and an unpadded DUS">,
       Option<
       /*C++ variable name=*/"wrap_to_pad_comm",
       /*CLI argument=*/"wrap_to_pad_comm",
       /*type=*/"int",
       /*default=*/"1",
       /*description=*/"Perform a Wrap with Padding to optimize the communication">,
       Option<
       /*C++ variable name=*/"wrap_to_rotate",
       /*CLI argument=*/"wrap_to_rotate",
       /*type=*/"int",
       /*default=*/"0",
       /*description=*/"Rewrite Wrap operations in terms of Extend and Rotate">,
       Option<
       /*C++ variable name=*/"updatewithoutcorners_to_select",
       /*CLI argument=*/"updatewithoutcorners_to_select",
       /*type=*/"int",
       /*default=*/"1",
       /*description=*/"Rewrite updatewithoutcorners_to_select to a select">,
       Option<
       /*C++ variable name=*/"reorder_associative",
       /*CLI argument=*/"reorder_associative",
       /*type=*/"int",
       /*default=*/"1",
       /*description=*/"Reorder associative operations to minimize communication">];
}

def AffineToStableHLORaising : Pass<"raise-affine-to-stablehlo"> {
  let summary = "Raise affine parallel loops to stablehlo ops if possible";
  let dependentDialects = [
    "affine::AffineDialect",
    "memref::MemRefDialect",
    "scf::SCFDialect",
    "stablehlo::StablehloDialect",
    "func::FuncDialect",
    "gpu::GPUDialect",
  ];
  let options =
      [Option<
           /*C++ variable name=*/"err_if_not_fully_raised",
           /*CLI argument=*/"err_if_not_fully_raised",
           /*type=*/"bool",
           /*default=*/"true",
           /*description=*/"Whether to throw a pass error if not fully raised">,
       Option<
           /*C++ variable name=*/"enable_lockstep_for",
           /*CLI argument=*/"enable_lockstep_for",
           /*type=*/"bool",
           /*default=*/"true",
           /*description=*/"Whether to enable the lockstep for raising">,
       Option<
           /*C++ variable name=*/"dump_failed_lockstep",
           /*CLI argument=*/"dump_failed_lockstep",
           /*type=*/"bool",
           /*default=*/"false",
           /*description=*/"Whether to enable the lockstep for raising">,
       Option<
           /*C++ variable name=*/"strip_llvm_debuginfo",
           /*CLI argument=*/"strip_llvm_debuginfo",
           /*type=*/"bool",
           /*default=*/"false",
           /*description=*/"Whether to strip llvm debug info">,
       Option<
           /*C++ variable name=*/"prefer_while_raising",
           /*CLI argument=*/"prefer_while_raising",
           /*type=*/"bool",
           /*default=*/"true",
           /*description=*/
           "Whether to prefer raising to while instead of unrolling">,
       Option<
           /*C++ variable name=*/"unroll_budget",
           /*CLI argument=*/"unroll_budget",
           /*type=*/"int64_t",
           /*default=*/"65536",
           /*description=*/
           "Raise a constant-bound loop as a while instead of unrolling when "
           "its nested unrolled op count exceeds this. -1 for no budget">,
       Option<
           /*C++ variable name=*/"specialize_loop_bounds",
           /*CLI argument=*/"specialize_loop_bounds",
           /*type=*/"bool",
           /*default=*/"true",
           /*description=*/
           "Mark the scalar arguments a raised while loop's exit test reads "
           "as scalars the runtime specializes the executable over (trailing "
           "xla_wrapper inputs, num_specialized)">,
       Option<
           /*C++ variable name=*/"specialize_index_strides",
           /*CLI argument=*/"specialize_index_strides",
           /*type=*/"bool",
           /*default=*/"false",
           /*description=*/
           "Specialize the kernel over a scalar argument an access index reads, "
           "such as a stride, so the index folds to a constant">,
       Option<
           /*C++ variable name=*/"specialize_int_scalars",
           /*CLI argument=*/"specialize_int_scalars",
           /*type=*/"bool",
           /*default=*/"false",
           /*description=*/
           "Specialize the kernel over every scalar integer argument it only "
           "reads (lengths, flags), so none reaches the device as a buffer">,
  ];
}

def XLAMegakernelizePass : Pass<"xla-megakernelize", "ModuleOp"> {
  let summary = "Fuse XLA wrappers and move host loops into XLA";
  let description = [{
    Combine compatible sequential enzymexla.xla_wrapper calls into one call.
    Operations between the calls must have no memory effects. Use one tensor
    state for each shared buffer. Pass the updated state from the first
    computation to the second computation. Keep separate state for other
    buffers. Allow duplicate buffer inputs when each view returns its input
    unchanged. For contiguous views of equal total size, use bitcasts and
    reshapes to read the shared state with a different shape or element type.
    Get dynamic buffer sizes from the runtime. Do not combine writes through
    duplicate inputs or views with different total sizes.
    Also apply the registered XLA wrapper canonicalization patterns.

    All inputs to the combined call must be available before the first call.
    Put specialized scalar inputs after the buffer inputs, in call order.
    Add the specialized input counts. Do not return results for these scalars.
    Do not combine calls with argument or result metadata.

    Replace an scf.for or affine.for with one XLA wrapper call. Put a
    stablehlo.while in the new function to execute the loop. The host loop
    must have one body block, no results, and an unused induction variable.
    Its body must contain exactly one wrapper call. Other body operations
    must have no regions and must be pure. These operations must be safe to
    execute even when the loop has zero iterations. Move them before the
    new wrapper call. The called StableHLO function must have one body block.

    Pass the induction variable and updated tensors to the next iteration.
    Read the upper bound, step, and specialized scalars from the new function's
    entry block. Do not pass them as loop state. Put constant bounds and steps
    directly in the new function.

    Use module-owned device storage for each dynamic bound or step. Later
    lowering passes allocate this storage at module initialization and free
    it at module finalization. Copy the current value to this storage before
    each call. Calls to the same loop must not overlap because they share
    this storage.

    Keep function references in the same symbol scope. Preserve the wrapper
    and function attributes. Add empty argument and result attributes for
    new bound buffers. Keep specialized inputs and their attributes at the end
    of the input list. Do not add results for specialized inputs.

    Compile the new function as one XLA program. The XLA backend determines
    the number of GPU kernels.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "enzymexla::EnzymeXLADialect",
    "func::FuncDialect",
    "memref::MemRefDialect",
    "scf::SCFDialect",
    "stablehlo::StablehloDialect",
  ];
}

def ParallelLower : Pass<"parallel-lower"> {
  let summary = "Lower gpu launch op to parallel ops";
  let dependentDialects = [
    "scf::SCFDialect",
    "async::AsyncDialect",
    "enzymexla::EnzymeXLADialect",
    "cf::ControlFlowDialect",
    "memref::MemRefDialect",
    "func::FuncDialect",
    "LLVM::LLVMDialect",
  ];
  let options =
      [Option<
           /*C++ variable name=*/"wrapParallelOps",
           /*CLI argument=*/"wrapParallelOps",
           /*type=*/"bool",
           /*default=*/"false",
           /*description=*/"Whether to throw a pass error if not fully raised">,
  ];
}

def ConvertCudaRTtoHipRT : Pass<"convert-cudart-to-hiprt", "mlir::ModuleOp"> {
  let summary = "Convert CUDA runtime calls to HIP runtime calls";
  let dependentDialects = [
    "mlir::ROCDL::ROCDLDialect",
  ];
}

def UnrollSmallLoops : Pass<"unroll-small-loops"> {
  let summary = "Fully unroll scf.for and affine.for loops of few iterations";
  let description = [{
    Fully unrolls every scf.for and affine.for whose trip count is a compile
    time constant of at most max_trip_count, while the operations it leaves
    (its trip count times the operations nested in its body, inner loops
    already unrolled) number at most max_nested_ops. A loop of no iteration
    (replaced by its initial values) or of a single one (by its body) is
    always removed, whatever the limits. No loop is partially unrolled.
  }];
  let dependentDialects = [
    "scf::SCFDialect",
    "affine::AffineDialect",
    "arith::ArithDialect",
  ];
  let options = [
    Option<
      /*C++ variable name=*/"max_trip_count",
      /*CLI argument=*/"max_trip_count",
      /*type=*/"int64_t",
      /*default=*/"0",
      /*description=*/"Unroll a loop of at most this many iterations; loops "
                      "of zero or one iteration are always removed">,
    Option<
      /*C++ variable name=*/"max_nested_ops",
      /*CLI argument=*/"max_nested_ops",
      /*type=*/"int64_t",
      /*default=*/"-1",
      /*description=*/"Unroll a loop of two or more iterations only while its "
                      "iterations times the operations nested in its body, "
                      "inner loops already unrolled, is at most this "
                      "(negative: no limit)">,
  ];
}

def SCFParallelLoopUnroll : Pass<"scf-parallel-loop-unroll"> {
  let summary = "Unroll and interleave scf parallel loops";
  let dependentDialects = [
    "scf::SCFDialect",
    "arith::ArithDialect",
  ];
  let options = [
  Option<"unrollFactor", "unrollFactor", "int", /*default=*/"2", "Unroll factor">
  ];
}

def ParallelLICM : Pass<"parallel-licm"> {
  let summary = "Perform LICM on known parallel (and serial) loops";
}

def SCFParallelSerialization : Pass<"parallel-serialization"> {
  let summary = "Serialize SCF parallel loops";
}

def FixGPUFunc : Pass<"fix-gpu-func", "mlir::gpu::GPUModuleOp"> {
  let summary = "Fix nested calls to gpu functions we generate in the frontend";
  let dependentDialects = ["func::FuncDialect", "LLVM::LLVMDialect", "gpu::GPUDialect"];
}

def StripGPUInfo : Pass<"strip-gpu-info"> {
  let summary = "Stirng GPU Debug info";
  let dependentDialects = ["gpu::GPUDialect"];
}

def AutoBatchingPass : Pass<"auto-batching"> {
  let summary = "Check if a sequence of ops can be fused into a single batch op";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "func::FuncDialect",
    "enzyme::EnzymeDialect",
  ];
  let options = [
    Option<
      /*C++ variable name=*/"concat_insert_dim_passes",
      /*CLI argument=*/"concat_insert_dim_passes",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Whether to run concat insert dim passes">,
    Option<
      /*C++ variable name=*/"slice_to_batch_passes",
      /*CLI argument=*/"slice_to_batch_passes",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Whether to run slice to batch passes">,
    Option<
      /*C++ variable name=*/"while_loop_batching_mode",
      /*CLI argument=*/"while_loop_batching_mode",
      /*type=*/"std::string",
      /*default=*/"\"greedy\"",
      /*description=*/"Whether to run while loop batching passes (greedy, none)">,
    Option<
      /*C++ variable name=*/"while_elementwise_reduction_to_reduce_passes",
      /*CLI argument=*/"while_elementwise_reduction_to_reduce_passes",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Whether to run while elementwise reduction to reduce passes">,
    Option<
      /*C++ variable name=*/"while_is_copy_simplify_passes",
      /*CLI argument=*/"while_is_copy_simplify_passes",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"Whether to run while is copy simplify passes">,
    Option<
      /*C++ variable name=*/"while_remove_loop_carried_dependencies_from_load_operations",
      /*CLI argument=*/"while_remove_loop_carried_dependencies_from_load_operations",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"remove loop carried deps from load operations">,
    Option<
      /*C++ variable name=*/"parallel_while_to_batched_scatter_passes",
      /*CLI argument=*/"parallel_while_to_batched_scatter_passes",
      /*type=*/"bool",
      /*default=*/"true",
      /*description=*/"A parallel while of a raised kernel with a constant trip count becomes a batched scatter">,
    Option<
      /*C++ variable name=*/"parallel_while_max_nested_batch_size",
      /*CLI argument=*/"parallel_while_max_nested_batch_size",
      /*type=*/"int64_t",
      /*default=*/"100000",
      /*description=*/"Maximum batch chunk size when strip-mining parallel while loops with nested while loops">,
    Option<
      /*C++ variable name=*/"parallel_while_min_chunk_size",
      /*CLI argument=*/"parallel_while_min_chunk_size",
      /*type=*/"int64_t",
      /*default=*/"1024",
      /*description=*/"Minimum chunk size when strip-mining parallel while loops with nested while loops">,
    Option<
        /*C++ variable name=*/"max_iterations",
        /*CLI argument=*/"max_iterations",
        /*type=*/"int64_t",
        /*default=*/"4",
        /*description=*/"Maximum number of pattern iterations">,
    Option<
        /*C++ variable name=*/"top_down",
        /*CLI argument=*/"top_down",
        /*type=*/"bool",
        /*default=*/"false",
        /*description=*/"Use top down traversal">,
  ];
}

def DropUnsupportedAttributesPass : Pass<"drop-unsupported-attributes", "ModuleOp"> {
  let summary = "Drop unsupported attributes for XLA";
  let dependentDialects = [];
  let options = [
    Option<
        /*C++ variable name=*/"enzymexla_memory_effects",
        /*CLI argument=*/"enzymexla-memory-effects",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Drop enzymexla.memory_effects attribute">,
    Option<
        /*C++ variable name=*/"enzymexla_analysis_result",
        /*CLI argument=*/"enzymexla-analysis-result",
        /*type=*/"bool",
        /*default=*/"true",
        /*description=*/"Drop attribute from various analysis results">,
  ];
}

def LowerJuliaCallbackPass : Pass<"lower-julia-callback", "ModuleOp"> {
  let summary = "Lower reactant_julia_callback to the callback of a backend";
  let description = [{
    Rewrites each `stablehlo.custom_call @reactant_julia_callback` into the
    custom call that XLA dispatches for `backend`:
    `@reactant_julia_host_callback` on cpu, `@reactant_julia_cuda_callback` on
    cuda and `@reactant_julia_rocm_callback` on rocm (or the corresponding
    `*_data_callback` target when `backend_config` carries `callback_data`).

    If `compile_fn` is set, it is the address of a function
    `int64_t compile_fn(void *callback, const char *backend)`. It is called
    with the `callback_ptr` of the backend config, and its result, the address
    of the callback compiled for that backend, replaces the `callback_ptr`
    (preserving `callback_data` when present). The pass fails if it returns 0.
  }];
  let dependentDialects = [];
  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cpu\"",
        /*description=*/"HW backend">,
    Option<
        /*C++ variable name=*/"compile_fn",
        /*CLI argument=*/"compile_fn",
        /*type=*/"size_t",
        /*default=*/"0",
        /*description=*/"Address of the function that compiles a callback for the backend">,
  ];
}

def TrimCallsites : Pass<"trim-callsites"> {
  let summary = "Trim callsite debug info";
  let dependentDialects = [];
  let options = [
    Option<
        /*C++ variable name=*/"to_trim",
        /*CLI argument=*/"to_trim",
        /*type=*/"std::string",
        /*default=*/"\"\"",
        /*description=*/";-separated list of prefixes to trim">,
  ];
}

def EnzymeTritonOptPass : Pass<"enzyme-triton-opt", "mlir::ModuleOp"> {
  let summary = "Simplify Triton IR before or after automatic differentiation";
  let description = [{
    Apply patterns greedily within defined tt.func bodies.
    In zero-based unit-step loops, express pointer increments by a uniform
    invariant i32 stride using the induction variable. The stride can be a
    runtime scalar or its splat. Widen it before multiplying by the iteration
    number so reverse mode can reconstruct the address without a pointer tape.
    Run on TTIR before enzyme-wrap or after derivative cleanup, while
    reductions and tapes are still explicit. Fold a reduction along a
    dimension just introduced by tt.expand_dims. This also removes the
    redundant second reduction in the pullback of a row broadcast.
    Carry FP32 row sums through short loops when only the final row sum
    is used. This requires a zero initial tile and reassociable additions.
    Limit the whole chain to 16 iterations to bound the extra reductions.

    After AD and before lowering tapes, optionally replay loads from
    caller-designated immutable inputs instead of saving their tiles.
    The caller guarantees that the memory read via each listed argument
    remains unchanged for the whole launch, including via other arguments
    and other programs. Indices refer to the selected TTIR function's ABI.
    Only direct read-only pointer uses and matching forward and reverse
    zero-based loops with equal positive constant steps are supported.
    Replay can include dimension expansion and multiplication by a
    loop-invariant scale. Replay a shifted tile when the scalar shift
    can be reconstructed from invariants and existing scalar tape loads
    for the same reverse iteration. Unmatched tapes are left intact.
    With cuda-atomic-add, if two private tapes record both sides of one
    FP32 recurrence for up to 32 iterations, carry the most recent scalar
    backwards from the final result. Save the incoming values in a small
    tensor and gather each original value in reverse order.

    A launcher can instead supply noalias-args. Each such argument must
    designate storage disjoint from every other pointer argument across the
    launch. All accesses must stay within the allocation of their base
    argument. Infer immutability only for non-escaping load-only arguments
    when all writes are accounted for. Other candidates retain their tapes.

    saved-output-args identifies disjoint write-only primal outputs that
    the caller has already computed with the same inputs and launch. Use
    it on the named reverse function, after differentiation. Do not write
    these buffers. An exact unmasked writer can supply a primal value
    to the adjoint when all store sites are disjoint across the launch.
    The normal derivative ABI is unchanged.

    lower-saved-values is a post-AD operation. A frontend can mark
    an available value with a pure __enzyme_triton_saved_value call.
    Differentiate the first operand and use the equivalent second
    operand for the primal result after differentiation.

    With reuse-saved-rsqrt, use a saved FP32 reciprocal square root
    in a fast-math pullback of rsqrt or the guarded derivative of
    1 / sqrt. This assumes finite positive variances and permits
    different rounding. Preserve the explicit zero guard if present.

    fp32-gradient-args changes the ABI of the selected reverse function.
    Use FP32 storage for these disjoint FP16 or BF16 gradient pointers.
    Only additive writes through pointers or device descriptors are
    supported. Preserve FP32 contributions up to the accumulation.

    With widen-gradient-sums, accumulate narrow lane contributions in
    FP32 before adding them to a shared FP32 gradient. Also defer
    rounding multiple FP32 contributions through an isolated fast-math
    sum of products until the FP16 or BF16 gradient update. This permits
    different rounding of the derivative.

    With reuse-saved-lse, use an available FP32 log-sum-exp as the
    normalization shift in a matched softmax gradient. Keep the sum to
    compensate for rounding in the saved output. Like detach-softmax-shift,
    this assumes finite logits except for masked negative infinities and
    permits different rounding of the derivative.

    For tiled gradients, gradient-grid gives three positive signed i32
    upper bounds on the number of programs along x, y and z. Each pointer
    in gradient-args denotes a disjoint allocation. All accesses through
    kernel arguments must stay within their respective storage. Only
    entries in zeroed-args are known to start at positive zero. Optional
    gradient-constants are pairs of ABI indices and exact i32 launch values.
    Use these facts to specialize positive i64 divisors in tensor division
    and remainder, and in straight-line scalar indexing. Each intermediate
    must fit in its original integer type.
    Prove exclusive access across programs, loop iterations, update sites
    and active tile elements before using a masked store. With cuda-atomic-add,
    successive top-level loops may revisit a tile owned by the same program.
    Synchronize before the later loop and use a masked load, non-contracting
    add and store for revisited elements and prefilled gradients. For
    rank-one tiles in a loop, issue the old value load as soon as its
    iteration-local pointer and mask are available. BF16 requires SM80
    or later. For FP64, replace only a unique update of a zeroed
    destination under cuda-atomic-add. Preserve subnormal contributions
    and map negative zero to positive zero.

    With cuda-atomic-add, lower FP32 sums of unsigned i1 flags to integer
    counts when all partial sums are exactly representable. This also
    applies to the tie counts in maximum derivatives.

    For a write-only output whose outgoing shadow is explicitly dead, omit
    seed clears when the seed is disjoint (gradient-args or noalias-args)
    and each matching load is disjoint across sites, lanes and programs.
    Match a clear following the load or covering the same addresses
    in the opposite arm of an if or a direct branch from the entry block.
    Unpaired clears, including constant output columns, must be disjoint
    from every live read across the launch. Keep the incoming seed values.
    In a straight-line kernel, also remove a barrier inserted by reverse
    AD for a deleted clear if all writes are isolated from reads and other
    write sites. Preserve user synchronization and all barriers that can
    order unrelated memory accesses.

    Gather a shifted read-only gradient at the local writer of a zeroed
    gradient. For example, dx[t-k] += dy[t] * w[k] becomes a contribution
    dy[t+k] * w[k] to dx[t]. Prove each displacement, the exact active lanes
    and the same or next program along one axis. Mask the final tile using
    the actual grid size. A seed clear or an unproved mask keeps the atomics.

    For a single FP16 or BF16 shift in a flattened segmented tensor, prove
    a dense prefix of owners, the exact shifted domain and equal coefficient
    addresses at both ends. Gather only within the same segment and active
    prefix. Preserve the rounding of the shifted product before addition.
    This case also supports accumulating into an existing CUDA gradient.
    Load the previous value at its owner and round each active addition
    in source order, skipping the shifted addition at a segment boundary.

    Multiple shifted FP32 products require reassociation and a coefficient
    that is broadcast along the shift and invariant across those programs.
    Grouping the terms can change rounding. If an unknown batch stride
    prevents proving exclusive ownership across batches, retain one atomic
    addition per element after combining contributions within each batch.

    For tiled FP32 gradients, combine relaxed GPU atomic additions along
    a broadcast pointer axis when the mask is uniform along that axis.
    Each program sums its contributions in FP32 before updating shared
    storage. This changes rounding and can change subnormal handling
    relative to a sequence of global atomic additions. The final update
    stays atomic unless the writer proof establishes exclusive access.

    With reduce-uniform-atomics and cuda-atomic-add, a rank-one tile
    updating one gradient address can reassociate FP32 or fresh FP64
    contributions. The proof includes masked lanes. An all-false mask
    suppresses the scalar update. This option permits changes in rounding.

    For a write-only zeroed gradient, enzyme.written_elements = N certifies
    that the final stores cover exactly [0, N) when the launch grid equals
    gradient-grid. The caller can skip initialization only if the actual
    grid and the allocation size in elements both match this proof.

    With schedule-loop-loads set to the launch's num_stages, schedule loads
    after gradient motion. A loop's tt.num_stages overrides the launch depth.
    Zero disables scheduling. For statically unrolled CUDA row sums,
    schedule immutable primal loads and their arithmetic just before first
    use. This avoids keeping all rows live across the first reduction.
    Retain the reverse order, store order and shared inputs. Skip volatile
    loads, indirect effects, barriers and ordered atomics.

    With one stage, leave the loop rolled and delay
    a seed load, barrier, zeroing store and optional widening cast across
    independent pure computation containing a dot. This shortens the seed's
    lifetime while preserving the order of all memory effects and barriers.
    In a rolled CUDA loop, a disjoint, disposable matrix seed can also
    be borrowed. For a pipelined loop with rounded products, schedule
    seed-only products and the recurrence before output-only products,
    narrowing each product at its definition. Preserve the order of the
    stores and all barriers.

    With multiple stages, group independent loads from consecutive iterations
    of a recurrent loop. Require disjoint arguments, state-independent
    addresses and masks, and a single writer for each stored element.
    A recurrent step may also read or write several private tape allocations,
    once each. Saving multiple states suffices even if the primal output
    is discarded and the forward sweep writes no global output.
    Keep the recurrence, seed clears and barriers in order. The larger loop
    body can increase register pressure and change floating-point reduction
    rounding. This option is off by default.

    With tensor-core-reduce and the tiled gradient contract, also split
    triangular FP16/BF16 atomic reductions. Assign each destination tile
    to one program, visit the contributing programs in ascending order,
    and store once. The contribution can reread immutable inputs, including
    disjoint read-only seeds. A seed cleared by the kernel prevents replay.
    This changes the order of an otherwise unordered reduction.

    In combined reverse mode, move a gradient store to the matching
    forward iteration when it eliminates a state tape. Its backward slice
    must use only the saved state, the matching slot, one gradient seed
    and values available before the loop. Prove that the destination and
    any corresponding seed clear are injective across programs, iterations
    and lanes. Keep the original seed consumption in the reverse sweep.

    For a gated FP32 matrix recurrence Y = A * X + B, a sum
    of X times its adjoint can also be carried as a vector or scalar.
    Match the replay of Y, the broadcast axes and the existing contractions
    of rank-one updates. Move the exclusive gradient store into the forward
    sweep, then reuse its value after a barrier. Require reassociable
    adjoint arithmetic. See docs/triton-state-adjoint.md for the identity.

    For a dense row launch, zeroed-args names private input adjoints
    initially filled with positive zero and disjoint from all other
    accesses. The caller guarantees a grid of (rows, column-tiles, 1),
    with positive signed i32 dimensions, and complete rows of row-width
    elements. The i32 arguments in width-args have that value at launch.
    Replace a single relaxed FP16 or BF16 atomic addition with a masked
    store only after proving exclusive ownership across programs and lanes.
    These types must preserve subnormals. Only enable FP32 on targets
    with flush-to-zero global atomics, via fp32-atomic-ftz. For one column
    tile, simplify the column program id to zero. With cuda-atomic-add,
    fold a conditional scalar update into the dense store when
    the original bounds prove the index lies in the same row. Keep the
    branch and scalar mask. Round both terms as for CUDA atomics.
    If gradient-grid proves unique ownership of a fresh row prefix,
    combine up to two earlier bounded scalar additions with its vector
    store in program order. For FP16/BF16 a single unmasked argument
    index may be checked at runtime. Retain the original atomic updates
    whenever the uniform index can cross the row boundary.

    With the tiled gradient contract, tensor-core-reduce also narrows
    dot inputs before removing relaxed gradient atomic adds. Preserve
    FP16/BF16 storage rounding. For an FP32 atomic add, accumulate one
    or two private dot contributions in FP32 without intermediate rounding.
    A dot of two promoted inputs can also stay in FP32 through a multiply
    when the scaled result feeds a gradient atomic add.

    After AD, fold-zero-sum-projections simplifies normalization of a
    uniformly scaled difference of probability rows. Require two stable
    log-softmax expressions and full support for both under any seed
    mask. The correction is zero in real arithmetic. As with
    detach-softmax-shift, this assumes finite logits except for masked
    negative infinities and permits different rounding of the derivative.

    After AD, cache-primal-exp can reuse exponentials from the forward
    sweep of a differentiated loop. Store an exponential in place of its
    input if only its result is needed in the reverse sweep. For two
    centered terms, the two slots can also encode the empty-lane predicate.
    Only enable where the reverse sweep can use a strict primal exponential
    for an equivalent fast-math operation.

    After AD, roll-fp32-dots tiles the contraction dimension of large
    IEEE FP32 dots in the named function. Load a slice of each operand
    per iteration and carry the original accumulator through the loop.
    Two projections can share a single sliced weight load. This limits
    unrolled instruction count and register pressure for SIMT lowering.
    Use where subdividing a dot into ordered partial dots is acceptable.

    After AD, tensor-core-reduce matches FP16/BF16 loop reductions of
    one or two truncated FP32 dots with promoted operands. Use FP16 or
    BF16 inputs for the dots and FP32 for the optional scaling, carry
    across consecutive loops and a directly consuming lane sum. For
    an intermediate dot rounded once and immediately extended for an
    FP32 addition, keep the result in FP32. Also widen the addition of
    an initial gradient to a dot that seeds the next reduction loop.
    The structural match applies throughout the named function, including
    the primal sweep in combined reverse mode. This changes rounding
    and can overflow or underflow a narrowed FP32 operand.

    With CUDA gradient information, a fast masked contribution such as
    select(mask, ext(trunc(dot(ext(A), ext(B)))), +0) can use A and B
    directly. Require both inputs to have the same FP16 or BF16 type
    as the rounded product. Preserve the result casts and mask.

    With narrow-paired-dot-inputs, tensor-core-reduce can round the
    FP32 seed of a scaled dot's pullback if its partner dot already
    uses the rounded seed. Keep the product in FP32 through the two
    scales. A positive-zero mask can precede both scales, and their
    derivatives can feed additional scales and loop-carried row sums.
    Require every use of the modified product to reach a relaxed gradient
    add through supported arithmetic. This changes rounding and requires
    explicit permission even if AD emits fast arithmetic on the product rule.

    With narrow-carried-dot-inputs, tensor-core-reduce can also round
    an FP32 loop argument or a value computed in the same loop body,
    such as dout * gate, at an individual gradient dot. The other input
    must be promoted from the FP16 or BF16 type to which the single-use
    result is rounded. The product must feed a gradient add, possibly
    through the next iteration's state. Accumulation and other uses of
    the input stay in FP32. The extra rounding can underflow or overflow.
    With narrow-negated-dot-inputs, also recover promoted FP16 or BF16
    operands behind a negation or subtraction from zero. The product can
    feed a gradient directly or through the next iteration's state.

    With tensor-core-reduce, if the only uses of a reloaded FP32 state
    are one FP16 and one BF16 truncation, save those two tiles instead.
    Each conversion takes the original FP32 state as input. The tape
    still holds four bytes per element and the loop state stays in FP32.

    In paired loops, tensor-core-reduce can reuse the rounded residual
    X - H @ X when the reverse sweep needs its transpose for another dot.
    X must be replayable and the arithmetic and state slots must match.
    Reuse one input-sized tape for the transposed result. Compared with
    replaying X alone this trades scratch for one fewer dot per iteration.

    After forward AD, simplify-rms-jvp cancels the factors of two in
    the derivative of an FP64 reciprocal root mean square. Reuse the
    inverse root and the reciprocal of the integer width. Equal-sized
    fragments of one row can share a reduction. Requires finite inputs,
    a positive width and a positive stabilized mean square. Factoring
    and reassociation can change both primal and tangent rounding.

    Before AD, detach-attention-shift recognizes a running
    weighted sum and mass with a common exponential rescale. Skip the
    shift derivative only in their quotient and optional log-sum-exp.
    A direct store of the mass must be through a write-only argument
    marked enzymexla_tt_ext.primal_only = 1 : i32. This requires a finite
    score per row in the first tile unless empty rows are guarded.
    A masked query can replace its denominator by one if both the
    quotient and the optional log-sum-exp are stored only on active rows.
    Support FP16 or BF16 weights and FP32 IEEE or TF32x3 value dots.
    Rounding the weights or the dot can affect the derivative.

    Before reverse AD, polynomial-output-args identifies disjoint
    write-only results whose primal values are unobserved. For a single
    TTIR kernel computing several homogeneous polynomials, expose one
    shared product per monomial before differentiating the projections.
    This explicitly permits distribution and reassociation of the FP32
    or FP64 primal arithmetic used to obtain the pullback. Intermediates
    must stay finite and in range. Rounding and signed zero can change.

    Before forward AD, expand-padded-dots can replace a zero-padded FP32
    dot with up to four outer products. Both loads must mask the same
    short prefix of the contraction dimension and fill the rest with zero.
    This avoids differentiating the padded matrix products. The change in
    accumulation order can affect both primal and tangent rounding.

    Before AD, optionally detach the common maximum of a finite softmax
    or log-softmax along the normalization axis. In FP32 log-sum-exp,
    detach the cancelling uses of the maximum together. This includes
    elementwise FP32 and FP64 addition trees that mirror a tree of maxima.
    A guarded shift can replace a -inf maximum with zero. For an online
    normalization starting at (-inf, 0), include the rescaling of the
    previous sum. The partial sums must not escape. Keep the empty-row
    guards and unrelated uses of the maximum. An unguarded row-wise
    recurrence requires a finite logit per row in the first tile. Several
    selected FP32 or FP64 log probabilities can share a shifted log
    normalizer. A separate store of that log requires the same write-only
    primal_only annotation as the attention mass.
    For FP32 and FP64 log-softmax (natural or base two), differentiate the
    normalized result directly.
    For an FP32 or FP64 sigmoid using a sign test and a bounded
    exponential z = exp(-abs(x)), use z / (1 + z)^2 for its derivative.
    This avoids cancellation after the primal rounds to one. In FP64 the
    primal shares the reciprocal of (1 + z), which can change its rounding.
    These rules may change derivative rounding. After AD run
    remove-unnecessary-enzyme-ops and enzyme-triton-opt without
    detach-softmax-shift to restore ordinary Triton operations.
  }];
  let dependentDialects = ["mlir::enzyme::EnzymeDialect", "gpu::GPUDialect"];
  let options = [
    Option<"max_iterations", "max_iterations", "int64_t", "100",
           "Maximum number of greedy rewrite iterations (-1 for no limit)">,
    Option<"top_down", "top_down", "bool", "false",
           "Use top-down traversal for the initial worklist">,
    Option<"foldExpandedSum", "fold-expanded-sum", "bool", "true",
           "Fold sums along a newly expanded dimension">,
    Option<"function", "function", "std::string", "\"\"",
           "Limit optimization to this tt.func (required for argument indices)">,
    ListOption<"readonlyArgs", "readonly-args", "int64_t",
               "Zero-based pointer arguments with immutable pointees">,
    ListOption<"noaliasArgs", "noalias-args", "int64_t",
               "Disjoint pointer arguments to analyze for immutable replay">,
    ListOption<"savedOutputArgs", "saved-output-args", "int64_t",
               "Disjoint write-only primal outputs already held by the caller">,
    ListOption<"polynomialOutputArgs", "polynomial-output-args", "int64_t",
               "Allow fast factoring of these write-only polynomial outputs before AD">,
    Option<"lowerSavedValues", "lower-saved-values", "bool", "false",
           "Substitute available primal values after reverse differentiation">,
    Option<"reuseSavedRsqrt", "reuse-saved-rsqrt", "bool", "false",
           "Use a saved FP32 rsqrt to evaluate its fast-math derivative">,
    ListOption<"fp32GradientArgs", "fp32-gradient-args", "int64_t",
               "Indices of narrow input gradients with FP32 storage">,
    Option<"reduceUniformAtomics", "reduce-uniform-atomics", "bool", "false",
           "Locally reassociate uniform-address CUDA gradient additions">,
    Option<"widenGradientSums", "widen-gradient-sums", "bool", "false",
           "Accumulate narrow gradient reductions and fast sums in FP32">,
    Option<"packWideColumnSums", "pack-wide-column-sums", "bool", "false",
           "Pack short widened FP32 moment sweeps into column reductions before AD">,
    Option<"reassociateGradientProducts", "reassociate-gradient-products", "bool", "false",
           "Factor and regroup fast FP32 and FP64 gradient products">,
    Option<"reuseSavedLSE", "reuse-saved-lse", "bool", "false",
           "Recenter normalized FP32 exponential gradients on a saved log-sum-exp">,
    ListOption<"gradientArgs", "gradient-args", "int64_t",
               "Disjoint gradient pointer arguments to check for unique writers">,
    ListOption<"gradientGrid", "gradient-grid", "int64_t",
               "Upper bounds on the three launch dimensions (x,y,z)">,
    ListOption<"gradientConstants", "gradient-constants", "int64_t",
               "Pairs of argument indices and exact i32 values for the writer proof">,
    Option<"cudaAtomicAdd", "cuda-atomic-add", "bool", "false",
           "Allow PTX for non-contracting updates of private gradients">,
    ListOption<"zeroedArgs", "zeroed-args", "int64_t",
               "Disjoint, initially zero gradient buffers">,
    ListOption<"widthArgs", "width-args", "int64_t",
               "Indices of i32 arguments equal to row-width">,
    Option<"rowWidth", "row-width", "int64_t", "0",
           "Number of contiguous elements in each gradient row">,
    Option<"columnTiles", "column-tiles", "int64_t", "0",
           "Number of programs along y (requires a unit z dimension)">,
    Option<"fp32AtomicFtz", "fp32-atomic-ftz", "bool", "false",
           "Target flushes subnormals in global FP32 atomic additions">,
    Option<"tensorCoreReduce", "tensor-core-reduce", "bool", "false",
           "Use FP16/BF16 dot operands and FP32 loop accumulators">,
    Option<"narrowCarriedDotInputs", "narrow-carried-dot-inputs", "bool", "false",
           "Round carried or locally computed FP32 inputs of gradient dots in loops">,
    Option<"narrowPairedDotInputs", "narrow-paired-dot-inputs", "bool", "false",
           "Allow paired gradient dots of scaled products to share a rounded FP32 seed">,
    Option<"narrowNegatedDotInputs", "narrow-negated-dot-inputs", "bool", "false",
           "Recover negated FP16/BF16 inputs of rounded gradient dots">,
    Option<"scheduleLoopLoads", "schedule-loop-loads", "unsigned", "0",
           "Launch stage count for scheduling loop and unrolled row loads after AD (0 disables)">,
    Option<"simplifyRmsJvp", "simplify-rms-jvp", "bool", "false",
           "Simplify widened FP64 RMS normalization after forward AD">,
    Option<"detachAttentionShift", "detach-attention-shift", "bool", "false",
           "Detach cancelling shifts in normalized online attention before AD">,
    Option<"foldZeroSumProjections", "fold-zero-sum-projections", "bool", "false",
           "Fold normalization corrections on zero-sum probability differences">,
    Option<"cachePrimalExp", "cache-primal-exp", "bool", "false",
           "Reuse primal exponentials in private loop tape slots after AD">,
    Option<"rollFP32Dots", "roll-fp32-dots", "bool", "false",
           "Tile large IEEE FP32 dots over the contraction dimension">,
    Option<"expandPaddedDots", "expand-padded-dots", "bool", "false",
           "Expand short zero-padded FP32 dot products before forward AD">,
    Option<"detachSoftmaxShift", "detach-softmax-shift", "bool", "false",
           "Recognize stable normalizations and detach cancelling maximum shifts before AD">
  ];
}

def SCFCPUify : Pass<"cpuify"> {
  let summary = "remove barrier ig";
  let dependentDialects =
      ["memref::MemRefDialect", "func::FuncDialect", "LLVM::LLVMDialect"];
  let options = [
  Option<"method", "method", "std::string", /*default=*/"\"distribute\"", "Method of doing distribution">
  ];
}

def ConvertTritonToTritonGPUPreservingModuleAttributesPass : Pass<
    "convert-triton-to-triton-gpu-preserving-module-attributes", "mlir::ModuleOp"> {
  let summary = "Triton generally compiles a single kernel, so they can specify the number of ctas and warps. However, we want to be able to compile multiple kernels. This pass will use the attributes from the module and use that to lower to TritonGPU.";
  let dependentDialects = [];
  let options = [
    Option<
        /*C++ variable name=*/"target",
        /*CLI argument=*/"target",
        /*type=*/"std::string",
        /*default=*/"\"\"",
        /*description=*/"the GPU target, e.g., cuda:80, hip:gfx942"
      >];
}

def LowerEnzymeTritonPass : Pass<"lower-enzyme-triton", "mlir::ModuleOp"> {
  let summary = "Lower bounded reverse-mode loop caches in TTIR to per-program scratch";
  let description = [{
    Run after remove-unnecessary-enzyme-ops and canonicalization on a
    combined reverse kernel. Replace contiguous tapes of scalars or tiles
    by Triton global scratch and ordinary Triton loads and stores. Compose
    subview offsets and strides and linearize nested loop coordinates in
    row-major order. Reserve the product of the dimension bounds and use
    the actual runtime sizes for indexing. Each dimension must be bounded.
    The launcher supplies the scratch allocation for the lifetime of the
    kernel. Run canonicalize afterwards to remove dead index computations.
  }];
}

def LowerTritonPass : Pass<"lower-triton", "mlir::ModuleOp"> {
  let summary = "Lower Triton to xla custom call";
  let dependentDialects = [
    "triton::TritonDialect",
    "func::FuncDialect",
    "enzymexla::triton_ext::TritonExtDialect",
    "stablehlo::StablehloDialect",
  ];
  let options = [
    Option<
        /*C++ variable name=*/"backend",
        /*CLI argument=*/"backend",
        /*type=*/"std::string",
        /*default=*/"\"cuda\"",
        /*description=*/"HW backend">];
}

def EnzymeBatchToStableHLOPass : Pass<"enzyme-batch-to-stablehlo"> {
  let summary = "Legalize batching specific enzyme ops to stablehlo dialect";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzyme::EnzymeDialect"
  ];
}

def LowerEnzymeJacobianStableHLO : Pass<"lower-enzyme-jacobian-stablehlo"> {
  let summary = "Lowers JVPs/VJPs in StableHLO to fwddiff/autodiff calls";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzyme::EnzymeDialect"
  ];
}

def PartialSymmetryAnnotatePass : Pass<"partial-symmetry-annotate", "ModuleOp"> {
  let summary = "Annotate operations using partial symmetry analysis";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "enzymexla::EnzymeXLADialect",
    "func::FuncDialect",
  ];
}

def ConvertAllConstantsToSplattedConstantPass : Pass<"convert-all-constants-to-splatted-constant", "ModuleOp"> {
  let summary = "Convert all constants to splatted constants. This is supposed to be used for debugging purposes when dumping the module.";
  let dependentDialects = [
    "stablehlo::StablehloDialect",
  ];
}

def AffineParallelReductionsPass : Pass<"affine-parallel-reductions"> {
  let summary = "Raise atomic accumulations in affine.parallel loops to "
                "reductions of those loops";
  let dependentDialects = [
    "affine::AffineDialect",
    "arith::ArithDialect",
    "enzyme::EnzymeDialect",
  ];
}

def RemoveAtomicsPass : Pass<"remove-atomics"> {
  let summary = "Remove unnecessary atomics";
  let dependentDialects = [
    "affine::AffineDialect",
    "enzymexla::EnzymeXLADialect",
  ];
}

def GpuModuleToBinarySink : Pass<"enzymexla-gpu-module-to-binary", ""> {
  let summary = "Serialize GPU modules to binaries, sinking cheap address "
                "arithmetic after the LLVM optimization pipeline";
  let description = [{
    Drop-in for the upstream `gpu-module-to-binary` pass that additionally
    rematerializes cheap integer/address computations next to their uses on
    the optimized LLVM IR, immediately before ISA generation. Running after
    the target's optimization pipeline means EarlyCSE/GVN can no longer
    re-hoist the clones, shortening live ranges that otherwise inflate
    register pressure in large kernels.

    By default, sets `-nvptx-fma-level=1` when the NVPTX target is registered
    and the option has not already been specified, matching nvcc/XLA FMA
    contraction behavior. Additional LLVM command-line options can be forwarded
    via `llvm-opts`.
  }];
  let options =
      [Option<"toolkitPath", "toolkit", "std::string", [{""}], "Toolkit path.">,
       ListOption<"linkFiles", "l", "std::string", "Extra files to link to.">,
       Option<"cmdOptions", "opts", "std::string", [{""}],
              "Command line options to pass to the tools.">,
       Option<"llvmOptions", "llvm-opts", "std::string", [{""}],
              "Command line options to forward to LLVM.">,
       Option<"compilationTarget", "format", "std::string", [{"fatbin"}],
              "The target representation of the compilation process.">,
       Option<"elfSection", "section", "std::string", [{""}],
              "ELF section where binary is to be located.">,
       Option<"sinkMode", "sink", "int", "2",
              "0: no sinking; 1: sink only within the defining loop; "
              "2: also sink into deeper loops">,
       Option<"dumpIR", "dump", "bool", "false",
              "Print each serialized module's LLVM IR as handed to "
              "instruction selection, after any sinking">,
       Option<"parallel", "parallel", "bool", "false",
              "Serialize gpu.modules concurrently on the context's thread "
              "pool (ignored when dump is set)">];
  let dependentDialects = ["gpu::GPUDialect", "LLVM::LLVMDialect", ];
}

#endif
