// RUN: enzymexlamlir-opt %s --lower-kernel-to-polygeist --mlir-print-debuginfo --mlir-print-local-scope | FileCheck %s

// The jit_call and the loop of a kernel are at the call, marked with the name
// of the kernel in the debug info, here that of the function Reactant's
// wrapper calls, so that XLA and gpu-kernel-outlining name them after it.

#di_file = #llvm.di_file<"kernel.jl" in ".">
#di_compile_unit = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_Julia, file = #di_file, producer = "julia", isOptimized = true, nameTableKind = None>
#di_subroutine_type = #llvm.di_subroutine_type<>
#di_subprogram = #llvm.di_subprogram<id = distinct[1]<>, compileUnit = #di_compile_unit, name = "gpu__square!", linkageName = "julia_gpu__square!_1", file = #di_file, subprogramFlags = "Definition|Optimized", type = #di_subroutine_type>

module {
  llvm.func private @square(%arg0: !llvm.ptr<1>) {
    %0 = llvm.load %arg0 : !llvm.ptr<1> -> f32
    %1 = llvm.fmul %0, %0 : f32
    llvm.store %1, %arg0 : f32, !llvm.ptr<1>
    llvm.return
  } loc(fused<#di_subprogram>["kernel.jl":1:0])

  llvm.func private @"##call__square"(%arg0: !llvm.ptr<1>) {
    llvm.call @square(%arg0) : (!llvm.ptr<1>) -> ()
    llvm.return
  }

  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %0 = enzymexla.kernel_call @"##call__square" blocks in(%c1, %c1, %c1) threads in(%c1, %c1, %c1) shmem = %c0 (%arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>) -> tensor<4xf32> loc("main.jl":10:0)
    return %0 : tensor<4xf32>
  }
}

// CHECK: enzymexla.jit_call {{.*}} loc(fused<"enzymexla.kernel">["gpu__square!"("main.jl":10:0)])
// CHECK: "enzymexla.gpu_wrapper"
// CHECK: -> index loc(fused<"enzymexla.kernel">["gpu__square!"("main.jl":10:0)])
