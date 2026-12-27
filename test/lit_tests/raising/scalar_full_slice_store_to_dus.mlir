// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --canonicalize --cse --split-input-file | FileCheck %s

// Unmasked non-accumulating store with multiple scalar indexed dims and a
// full-slice dim raises directly to dynamic_update_slice.
module {
  func.func private @multi_scalar_store(%dst: memref<4x8x5xf64>,
                                        %val: memref<8xf64>,
                                        %kbuf: memref<2xi64>) {
    %k0 = affine.load %kbuf[0] : memref<2xi64>
    %k1 = affine.load %kbuf[1] : memref<2xi64>
    %i0 = arith.index_cast %k0 : i64 to index
    %i1 = arith.index_cast %k1 : i64 to index
    affine.parallel (%j) = (0) to (8) {
      %v = affine.load %val[%j] : memref<8xf64>
      memref.store %v, %dst[%i0, %j, %i1] : memref<4x8x5xf64>
    }
    return
  }
  func.func @main(%dst: tensor<4x8x5xf64>, %val: tensor<8xf64>,
                  %kbuf: tensor<2xi64>) -> tensor<4x8x5xf64> {
    %0 = enzymexla.jit_call @multi_scalar_store (%dst, %val, %kbuf) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x8x5xf64>, tensor<8xf64>, tensor<2xi64>) -> tensor<4x8x5xf64>
    return %0 : tensor<4x8x5xf64>
  }
}

// CHECK-LABEL: func.func private @multi_scalar_store_raised
// CHECK-NOT: stablehlo.scatter
// CHECK: stablehlo.dynamic_update_slice %arg0, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<4x8x5xf64>, tensor<1x8x1xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x8x5xf64>

// -----

// Masked scalar store must NOT use dynamic_update_slice (dynamic_update_slice
// clamps out-of-bounds indices rather than dropping masked-out lanes).
module {
  func.func private @masked_scalar_store(%dst: memref<4x8xf64>, %val: memref<8xf64>,
                                         %kbuf: memref<1xi64>, %cond: memref<1xi1>) {
    %k0 = affine.load %kbuf[0] : memref<1xi64>
    %k = arith.index_cast %k0 : i64 to index
    %c = affine.load %cond[0] : memref<1xi1>
    affine.parallel (%i) = (0) to (8) {
      scf.if %c {
        %v = affine.load %val[%i] : memref<8xf64>
        memref.store %v, %dst[%k, %i] : memref<4x8xf64>
      }
    }
    return
  }
  func.func @main(%dst: tensor<4x8xf64>, %val: tensor<8xf64>,
                  %kbuf: tensor<1xi64>, %cond: tensor<1xi1>) -> tensor<4x8xf64> {
    %0 = enzymexla.jit_call @masked_scalar_store (%dst, %val, %kbuf, %cond) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x8xf64>, tensor<8xf64>, tensor<1xi64>, tensor<1xi1>) -> tensor<4x8xf64>
    return %0 : tensor<4x8xf64>
  }
}

// CHECK-LABEL: func.func private @masked_scalar_store_raised
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"
// CHECK-SAME: update_window_dims = [0]
// CHECK-SAME: inserted_window_dims = [0]
// CHECK-SAME: scatter_dims_to_operand_dims = [0]

// -----

// Accumulating scalar store (`atomic_rmw addf`) must emit a window scatter
// rather than dynamic_update_slice.
module {
  func.func private @accumulating_scalar_store(%dst: memref<4x8xf64>, %val: memref<8xf64>,
                                               %kbuf: memref<1xi64>) {
    %k0 = affine.load %kbuf[0] : memref<1xi64>
    %k = arith.index_cast %k0 : i64 to index
    affine.parallel (%i) = (0) to (8) {
      %v = affine.load %val[%i] : memref<8xf64>
      %old = memref.atomic_rmw addf %v, %dst[%k, %i] : (f64, memref<4x8xf64>) -> f64
    }
    return
  }
  func.func @main(%dst: tensor<4x8xf64>, %val: tensor<8xf64>,
                  %kbuf: tensor<1xi64>) -> tensor<4x8xf64> {
    %0 = enzymexla.jit_call @accumulating_scalar_store (%dst, %val, %kbuf) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x8xf64>, tensor<8xf64>, tensor<1xi64>) -> tensor<4x8xf64>
    return %0 : tensor<4x8xf64>
  }
}

// CHECK-LABEL: func.func private @accumulating_scalar_store_raised
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"
// CHECK-SAME: update_window_dims = [0]
// CHECK-SAME: inserted_window_dims = [0]
// CHECK-SAME: scatter_dims_to_operand_dims = [0]

// -----

// Zero-sized indexed dimension must not emit an invalid dynamic_update_slice
// with slice size 1 into a size-0 operand dimension.
module {
  func.func private @zero_dim_store(%dst: memref<8x0xf64>, %val: memref<8xf64>,
                                    %kbuf: memref<1xi64>) {
    %k0 = affine.load %kbuf[0] : memref<1xi64>
    %k = arith.index_cast %k0 : i64 to index
    affine.parallel (%i) = (0) to (8) {
      %v = affine.load %val[%i] : memref<8xf64>
      memref.store %v, %dst[%i, %k] : memref<8x0xf64>
    }
    return
  }
  func.func @main(%dst: tensor<8x0xf64>, %val: tensor<8xf64>,
                  %kbuf: tensor<1xi64>) -> tensor<8x0xf64> {
    %0 = enzymexla.jit_call @zero_dim_store (%dst, %val, %kbuf) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<8x0xf64>, tensor<8xf64>, tensor<1xi64>) -> tensor<8x0xf64>
    return %0 : tensor<8x0xf64>
  }
}

// CHECK-LABEL: func.func private @zero_dim_store_raised
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

// -----

// Racy unmasked scalar store with an extra unindexed parallel IV slices the
// racy axis and still emits a valid dynamic_update_slice.
module {
  func.func private @racy_scalar_store(%dst: memref<4x8xf64>, %val: memref<8x3xf64>,
                                       %kbuf: memref<1xi64>) {
    %k0 = affine.load %kbuf[0] : memref<1xi64>
    %k = arith.index_cast %k0 : i64 to index
    affine.parallel (%i, %r) = (0, 0) to (8, 3) {
      %v = affine.load %val[%i, %r] : memref<8x3xf64>
      memref.store %v, %dst[%k, %i] : memref<4x8xf64>
    }
    return
  }
  func.func @main(%dst: tensor<4x8xf64>, %val: tensor<8x3xf64>,
                  %kbuf: tensor<1xi64>) -> tensor<4x8xf64> {
    %0 = enzymexla.jit_call @racy_scalar_store (%dst, %val, %kbuf) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x8xf64>, tensor<8x3xf64>, tensor<1xi64>) -> tensor<4x8xf64>
    return %0 : tensor<4x8xf64>
  }
}

// CHECK-LABEL: func.func private @racy_scalar_store_raised
// CHECK-NOT: stablehlo.scatter
// CHECK: stablehlo.dynamic_update_slice %arg0, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<4x8xf64>, tensor<1x8xf64>, tensor<i64>, tensor<i64>) -> tensor<4x8xf64>

// -----

// Store inside a 0-trip parallel loop executes 0 times (so %k may legally be
// out of bounds); must NOT emit dynamic_update_slice.
module {
  func.func private @zero_trip_outer_parallel_store(%dst: memref<4x8xf64>,
                                                    %val: memref<8xf64>,
                                                    %kbuf: memref<1xi64>) {
    %k0 = affine.load %kbuf[0] : memref<1xi64>
    %k = arith.index_cast %k0 : i64 to index
    affine.parallel (%i, %r) = (0, 0) to (8, 0) {
      %v = affine.load %val[%i] : memref<8xf64>
      memref.store %v, %dst[%k, %i] : memref<4x8xf64>
    }
    return
  }
  func.func @main(%dst: tensor<4x8xf64>, %val: tensor<8xf64>,
                  %kbuf: tensor<1xi64>) -> tensor<4x8xf64> {
    %0 = enzymexla.jit_call @zero_trip_outer_parallel_store (%dst, %val, %kbuf) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x8xf64>, tensor<8xf64>, tensor<1xi64>) -> tensor<4x8xf64>
    return %0 : tensor<4x8xf64>
  }
}

// CHECK-LABEL: func.func private @zero_trip_outer_parallel_store_raised
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"
