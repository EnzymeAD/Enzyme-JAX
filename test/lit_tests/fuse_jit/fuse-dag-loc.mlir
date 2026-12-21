// RUN: enzymexlamlir-opt --fuse-jit="dag=true" --mlir-print-debuginfo --mlir-print-local-scope %s | FileCheck %s

// The fused call's location fuses those of the calls it replaces, so it still
// names both of them.

module {
  llvm.func @somefunc1(!llvm.ptr, !llvm.ptr)
  llvm.func @jitwrap1(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
    llvm.call @somefunc1(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }

  llvm.func @somefunc2(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @jitwrap2(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) {
    llvm.call @somefunc2(%arg0, %arg1, %arg2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }

  func.func @main() -> tensor<4xf64> {
    %0 = stablehlo.constant dense<0.000000e+00> : tensor<4xf64>
    %1:2 = enzymexla.jit_call @jitwrap1 (%0, %0) <{
      output_operand_aliases = [
        #stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>,
        #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>
      ]}> : (tensor<4xf64>, tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>) loc("kernel1"("kernel1.jl":1:0))
    %2 = enzymexla.jit_call @jitwrap2 (%1#0, %1#1, %0) <{
      output_operand_aliases = [
        #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 2, operand_tuple_indices = []>
      ]
    }> : (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64> loc("kernel2"("kernel2.jl":2:0))
    return %2 : tensor<4xf64>
  }
}

// CHECK: func.func @main
// CHECK: enzymexla.jit_call @fused{{.*}} loc(fused["kernel1"("kernel1.jl":1:0), "kernel2"("kernel2.jl":2:0)])
