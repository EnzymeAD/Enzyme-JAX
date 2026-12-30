// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file --verify-diagnostics | FileCheck %s

// Every lane along %t stores its own value to out[%e]: the program leaves
// the winner undefined, so lane 0's value is a sound refinement.
func.func @racy(%out: memref<8xf64, 1>, %in: memref<?xf64, 1>) {
  affine.parallel (%e, %t) = (0, 0) to (8, 32) {
    %v = affine.load %in[%e * 32 + %t] : memref<?xf64, 1>
    // expected-warning @below {{racy store: the stored value varies along a parallel axis the destination does not index; raising lane 0's write}}
    affine.store %v, %out[%e] : memref<8xf64, 1>
  }
  return
}

// CHECK:   func.func private @racy_raised(%arg0: tensor<8xf64>, %arg1: tensor<?xf64>) -> (tensor<8xf64>, tensor<?xf64>) {
// CHECK-NEXT:     %0 = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:     %c = stablehlo.constant dense<0> : tensor<8xi64>
// CHECK-NEXT:     %1 = stablehlo.add %0, %c : tensor<8xi64>
// CHECK-NEXT:     %c_0 = stablehlo.constant dense<1> : tensor<8xi64>
// CHECK-NEXT:     %2 = stablehlo.multiply %1, %c_0 : tensor<8xi64>
// CHECK-NEXT:     %3 = stablehlo.iota dim = 0 : tensor<32xi64>
// CHECK-NEXT:     %c_1 = stablehlo.constant dense<0> : tensor<32xi64>
// CHECK-NEXT:     %4 = stablehlo.add %3, %c_1 : tensor<32xi64>
// CHECK-NEXT:     %c_2 = stablehlo.constant dense<1> : tensor<32xi64>
// CHECK-NEXT:     %5 = stablehlo.multiply %4, %c_2 : tensor<32xi64>
// CHECK-NEXT:     %c_3 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %6 = stablehlo.get_dimension_size %arg1, dim = 0 : (tensor<?xf64>) -> tensor<i32>
// CHECK-NEXT:     %7 = stablehlo.convert %6 : (tensor<i32>) -> tensor<i64>
// CHECK-NEXT:     %8 = stablehlo.reshape %7 : (tensor<i64>) -> tensor<1xi64>
// CHECK-NEXT:     %c_4 = stablehlo.constant dense<256> : tensor<1xi64>
// CHECK-NEXT:     %9 = stablehlo.add %8, %c_3 : tensor<1xi64>
// CHECK-NEXT:     %10 = stablehlo.subtract %c_4, %9 : tensor<1xi64>
// CHECK-NEXT:     %c_5 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %11 = stablehlo.maximum %10, %c_5 : tensor<1xi64>
// CHECK-NEXT:     %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:     %c_6 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %12 = stablehlo.dynamic_pad %arg1, %cst, %c_3, %11, %c_6 : (tensor<?xf64>, tensor<f64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf64>
// CHECK-NEXT:     %13 = stablehlo.slice %12 [0:256] : (tensor<?xf64>) -> tensor<256xf64>
// CHECK-NEXT:     %14 = stablehlo.reshape %13 : (tensor<256xf64>) -> tensor<8x32xf64>
// CHECK-NEXT:     %c_7 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %c_8 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %c_9 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %c_10 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %c_11 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %c_12 = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT:     %15 = stablehlo.slice %14 [0:8, 0:1] : (tensor<8x32xf64>) -> tensor<8x1xf64>
// CHECK-NEXT:     %16 = stablehlo.reshape %15 : (tensor<8x1xf64>) -> tensor<8xf64>
// CHECK-NEXT:     %17 = stablehlo.dynamic_update_slice %arg0, %16, %c_12 : (tensor<8xf64>, tensor<8xf64>, tensor<i64>) -> tensor<8xf64>
// CHECK-NEXT:     return %17, %arg1 : tensor<8xf64>, tensor<?xf64>
// CHECK-NEXT:   }
// -----

// The same race through the scatter path (a strided destination).
func.func @racy_scatter(%out: memref<16xf64, 1>, %in: memref<?xf64, 1>) {
  affine.parallel (%e, %t) = (0, 0) to (8, 32) {
    %v = affine.load %in[%e * 32 + %t] : memref<?xf64, 1>
    // expected-warning @below {{racy store: the stored value varies along a parallel axis the destination does not index; raising one lane's write}}
    affine.store %v, %out[%e * 2] : memref<16xf64, 1>
  }
  return
}

// CHECK:   func.func private @racy_scatter_raised(%arg0: tensor<16xf64>, %arg1: tensor<?xf64>) -> (tensor<16xf64>, tensor<?xf64>) {
// CHECK-NEXT:     %0 = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:     %c = stablehlo.constant dense<0> : tensor<8xi64>
// CHECK-NEXT:     %1 = stablehlo.add %0, %c : tensor<8xi64>
// CHECK-NEXT:     %c_0 = stablehlo.constant dense<1> : tensor<8xi64>
// CHECK-NEXT:     %2 = stablehlo.multiply %1, %c_0 : tensor<8xi64>
// CHECK-NEXT:     %3 = stablehlo.iota dim = 0 : tensor<32xi64>
// CHECK-NEXT:     %c_1 = stablehlo.constant dense<0> : tensor<32xi64>
// CHECK-NEXT:     %4 = stablehlo.add %3, %c_1 : tensor<32xi64>
// CHECK-NEXT:     %c_2 = stablehlo.constant dense<1> : tensor<32xi64>
// CHECK-NEXT:     %5 = stablehlo.multiply %4, %c_2 : tensor<32xi64>
// CHECK-NEXT:     %c_3 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %6 = stablehlo.get_dimension_size %arg1, dim = 0 : (tensor<?xf64>) -> tensor<i32>
// CHECK-NEXT:     %7 = stablehlo.convert %6 : (tensor<i32>) -> tensor<i64>
// CHECK-NEXT:     %8 = stablehlo.reshape %7 : (tensor<i64>) -> tensor<1xi64>
// CHECK-NEXT:     %c_4 = stablehlo.constant dense<256> : tensor<1xi64>
// CHECK-NEXT:     %9 = stablehlo.add %8, %c_3 : tensor<1xi64>
// CHECK-NEXT:     %10 = stablehlo.subtract %c_4, %9 : tensor<1xi64>
// CHECK-NEXT:     %c_5 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %11 = stablehlo.maximum %10, %c_5 : tensor<1xi64>
// CHECK-NEXT:     %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:     %c_6 = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT:     %12 = stablehlo.dynamic_pad %arg1, %cst, %c_3, %11, %c_6 : (tensor<?xf64>, tensor<f64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf64>
// CHECK-NEXT:     %13 = stablehlo.slice %12 [0:256] : (tensor<?xf64>) -> tensor<256xf64>
// CHECK-NEXT:     %c_7 = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT:     %14 = stablehlo.broadcast_in_dim %c_7, dims = [] : (tensor<i64>) -> tensor<8xi64>
// CHECK-NEXT:     %15 = stablehlo.multiply %2, %14 : tensor<8xi64>
// CHECK-NEXT:     %16 = stablehlo.reshape %13 : (tensor<256xf64>) -> tensor<8x32xf64>
// CHECK-NEXT:     %17 = stablehlo.reshape %15 : (tensor<8xi64>) -> tensor<8x1xi64>
// CHECK-NEXT:     %18 = stablehlo.slice %16 [0:8, 0:1] : (tensor<8x32xf64>) -> tensor<8x1xf64>
// CHECK-NEXT:     %19 = stablehlo.reshape %18 : (tensor<8x1xf64>) -> tensor<8xf64>
// CHECK-NEXT:     %20 = "stablehlo.scatter"(%arg0, %17, %19) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = true}> ({
// CHECK-NEXT:     ^bb0(%arg2: tensor<f64>, %arg3: tensor<f64>):
// CHECK-NEXT:       stablehlo.return %arg3 : tensor<f64>
// CHECK-NEXT:     }) : (tensor<16xf64>, tensor<8x1xi64>, tensor<8xf64>) -> tensor<16xf64>
// CHECK-NEXT:     return %20, %arg1 : tensor<16xf64>, tensor<?xf64>
// CHECK-NEXT:   }
// -----

// Masked racy store with both a racy axis (%t, used by %v and %cond) and an
// unrelated mask axis (%u, used only by %cond): pre-reduction reduces %u
// before masked-pick (so %v is never broadcast across %u), and post-refinement
// re-reduction reduces %t after masked-pick drops %t from updateValueMap.
func.func @masked_racy_with_invariant_axis(%out: memref<8xf64, 1>, %in: memref<8x4xf64, 1>) {
  %c0_i32 = arith.constant 0 : i32
  %c4_i32 = arith.constant 4 : i32
  affine.parallel (%e, %t, %u) = (0, 0, 0) to (8, 4, 16) {
    %ei = arith.index_cast %e : index to i32
    %ti = arith.index_cast %t : index to i32
    %ui = arith.index_cast %u : index to i32
    %ce = arith.cmpi slt, %ei, %c4_i32 : i32
    %ct = arith.cmpi eq, %ti, %c0_i32 : i32
    %cu = arith.cmpi eq, %ui, %c0_i32 : i32
    %c1 = arith.andi %ce, %ct : i1
    %cond = arith.andi %c1, %cu : i1
    scf.if %cond {
      %v = affine.load %in[%e, %t] : memref<8x4xf64, 1>
      // expected-warning @below {{racy store: the stored value varies along a parallel axis the destination does not index; raising an admitted write}}
      affine.store %v, %out[%e] : memref<8xf64, 1>
    }
  }
  return
}

// CHECK-LABEL: func.func private @masked_racy_with_invariant_axis_raised(
// CHECK:       %[[M_NO_U:.+]] = stablehlo.reduce({{.+}}) applies stablehlo.or across dimensions = [2] : (tensor<8x4x16xi1>, tensor<i1>) -> tensor<8x4xi1>
// CHECK-NOT:   tensor<8x4x16xf64>
// CHECK:       %[[M_NO_TU:.+]] = stablehlo.reduce(%[[M_NO_U]] init: {{.+}}) applies stablehlo.or across dimensions = [1] : (tensor<8x4xi1>, tensor<i1>) -> tensor<8xi1>
// CHECK:       stablehlo.select %[[M_NO_TU]], %{{.+}}, %{{.+}} : tensor<8xi1>, tensor<8xf64>
// -----

// Flattened multi-axis mask (unused axis %u first: %u * 8 + %e): must expand
// to tensor<4x8xi1> before reducing dim 0 (%u).
func.func @masked_flattened_unused_axis_first(%out: memref<8xf64, 1>, %in: memref<8xf64, 1>, %mask: memref<32xi1, 1>) {
  affine.parallel (%e, %u) = (0, 0) to (8, 4) {
    %cond = affine.load %mask[%u * 8 + %e] : memref<32xi1, 1>
    scf.if %cond {
      %v = affine.load %in[%e] : memref<8xf64, 1>
      affine.store %v, %out[%e] : memref<8xf64, 1>
    }
  }
  return
}

// CHECK-LABEL: func.func private @masked_flattened_unused_axis_first_raised(
// CHECK:       %[[M2D:.+]] = stablehlo.reshape %{{.+}} : (tensor<32xi1>) -> tensor<4x8xi1>
// CHECK:       %[[M1D:.+]] = stablehlo.reduce(%[[M2D]] init: {{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<4x8xi1>, tensor<i1>) -> tensor<8xi1>
// CHECK:       stablehlo.select %[[M1D]], %{{.+}}, %{{.+}} : tensor<8xi1>, tensor<8xf64>
// -----

// Flattened multi-axis mask (destination axis %e first: %e * 4 + %u): must
// expand to tensor<8x4xi1> before reducing dim 1 (%u).
func.func @masked_flattened_dest_axis_first(%out: memref<8xf64, 1>, %in: memref<8xf64, 1>, %mask: memref<32xi1, 1>) {
  affine.parallel (%e, %u) = (0, 0) to (8, 4) {
    %cond = affine.load %mask[%e * 4 + %u] : memref<32xi1, 1>
    scf.if %cond {
      %v = affine.load %in[%e] : memref<8xf64, 1>
      affine.store %v, %out[%e] : memref<8xf64, 1>
    }
  }
  return
}

// CHECK-LABEL: func.func private @masked_flattened_dest_axis_first_raised(
// CHECK:       %[[M2D:.+]] = stablehlo.reshape %{{.+}} : (tensor<32xi1>) -> tensor<8x4xi1>
// CHECK:       %[[M1D:.+]] = stablehlo.reduce(%[[M2D]] init: {{.+}}) applies stablehlo.or across dimensions = [1] : (tensor<8x4xi1>, tensor<i1>) -> tensor<8xi1>
// CHECK:       stablehlo.select %[[M1D]], %{{.+}}, %{{.+}} : tensor<8xi1>, tensor<8xf64>
