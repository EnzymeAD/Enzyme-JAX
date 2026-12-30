// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(lower-jit{dump_final_module=true},symbol-dce)" 2>&1 | FileCheck %s

// The jitted module needs the declaration of the reduction, which must not
// stay behind in the host module.

// CHECK:       define void @entry(
// CHECK:       omp.reduction.init:
// CHECK:       fadd float
// CHECK:       module {
// CHECK-NOT:     omp.declare_reduction
// CHECK:         func.func @main(
// CHECK-NEXT:      stablehlo.custom_call @enzymexla_compile_cpu(
module {
  omp.declare_reduction @add : f32 init {
  ^bb0(%arg: f32):
    %zero = llvm.mlir.constant(0.0 : f32) : f32
    omp.yield(%zero : f32)
  } combiner {
  ^bb0(%lhs: f32, %rhs: f32):
    %sum = llvm.fadd %lhs, %rhs : f32
    omp.yield(%sum : f32)
  }
  llvm.func private @sum(%a: !llvm.ptr, %m: !llvm.ptr) {
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c64 = llvm.mlir.constant(64 : i64) : i64
    omp.simd reduction(@add %m -> %priv : !llvm.ptr) {
      omp.loop_nest (%i) : i64 = (%c0) to (%c64) step (%c1) {
        %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %v = llvm.load %p : !llvm.ptr -> f32
        %acc = llvm.load %priv : !llvm.ptr -> f32
        %sum = llvm.fadd %acc, %v : f32
        llvm.store %sum, %priv : f32, !llvm.ptr
        omp.yield
      }
    }
    llvm.return
  }
  func.func @main(%a: tensor<64xf32>, %m: tensor<f32>) -> tensor<f32> {
    %0 = enzymexla.jit_call @sum (%a, %m) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]}> : (tensor<64xf32>, tensor<f32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
}
