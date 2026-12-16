// RUN: enzymexlamlir-opt --fuse-jit %s | FileCheck %s

// Fused arguments keep the address space of the wrapper arguments mapped onto
// them. A slot whose wrappers disagree takes the default address space and is
// cast to each wrapper's type.

module {
  llvm.func @wrap_a(%arg0: !llvm.ptr<1>, %arg1: !llvm.ptr<1>) {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %0 = llvm.getelementptr inbounds %arg0[%c1] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
    %1 = llvm.load %0 : !llvm.ptr<1> -> f64
    llvm.store %1, %arg1 : f64, !llvm.ptr<1>
    llvm.return
  }
  llvm.func @wrap_b(%arg0: !llvm.ptr<1>, %arg1: !llvm.ptr<1>) {
    %0 = llvm.load %arg0 : !llvm.ptr<1> -> f64
    %1 = llvm.fadd %0, %0 : f64
    llvm.store %1, %arg1 : f64, !llvm.ptr<1>
    llvm.return
  }
  func.func @same(%x: tensor<4xf64>, %y: tensor<4xf64>, %z: tensor<4xf64>) -> tensor<4xf64> {
    %0 = enzymexla.jit_call @wrap_a (%x, %y) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]> : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    %1 = enzymexla.jit_call @wrap_b (%0, %z) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]> : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    return %1 : tensor<4xf64>
  }

  llvm.func @wrap_c(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
    %0 = llvm.load %arg0 : !llvm.ptr -> f64
    llvm.store %0, %arg1 : f64, !llvm.ptr
    llvm.return
  }
  func.func @mixed(%x: tensor<4xf64>, %y: tensor<4xf64>, %z: tensor<4xf64>) -> tensor<4xf64> {
    %0 = enzymexla.jit_call @wrap_a (%x, %y) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]> : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    %1 = enzymexla.jit_call @wrap_c (%0, %z) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]> : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    return %1 : tensor<4xf64>
  }
}

// CHECK-LABEL: llvm.func @fused__wrap_a_wrap_c(
// CHECK-SAME: %[[A0:[^:]*]]: !llvm.ptr<1>, %[[A1:[^:]*]]: !llvm.ptr, %[[A2:[^:]*]]: !llvm.ptr)
// CHECK-NEXT: %[[CAST:.*]] = llvm.addrspacecast %[[A1]] : !llvm.ptr to !llvm.ptr<1>
// CHECK: llvm.getelementptr inbounds %[[A0]][1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f64
// CHECK: llvm.store %{{.*}}, %[[CAST]] : f64, !llvm.ptr<1>
// CHECK-NEXT: llvm.load %[[A1]] : !llvm.ptr -> f64
// CHECK-NEXT: llvm.store %{{.*}}, %[[A2]] : f64, !llvm.ptr
// CHECK-NEXT: llvm.return

// CHECK-LABEL: llvm.func @fused__wrap_a_wrap_b(
// CHECK-SAME: %[[B0:[^:]*]]: !llvm.ptr<1>, %[[B1:[^:]*]]: !llvm.ptr<1>, %[[B2:[^:]*]]: !llvm.ptr<1>)
// CHECK-NOT: llvm.addrspacecast
// CHECK: llvm.getelementptr inbounds %[[B0]][1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f64
// CHECK: llvm.store %{{.*}}, %[[B1]] : f64, !llvm.ptr<1>
// CHECK-NEXT: llvm.load %[[B1]] : !llvm.ptr<1> -> f64
// CHECK: llvm.store %{{.*}}, %[[B2]] : f64, !llvm.ptr<1>
// CHECK-NEXT: llvm.return
