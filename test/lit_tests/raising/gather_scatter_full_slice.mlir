// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --canonicalize --cse --split-input-file | FileCheck %s

// Column-wise indirect gather + scatter (Yin-Yang halo fill shape):
// dim 0 (`k` in 0..8) is a full-slice identity IV independent of (ri, rj),
// so gather uses slice_sizes = [8, 1, 1] and scatter uses update_window_dims = [1]
// with 2D index tensor <10x2xi64> instead of <8x10x3xi64>.
module {
  func.func private @halo_kernel(%dst: memref<8x22x54xf64>, %src: memref<8x22x54xf64>,
                                 %ri: memref<10xi64>, %rj: memref<10xi64>,
                                 %di: memref<10xi64>, %dj: memref<10xi64>) {
    affine.parallel (%k, %n) = (0, 0) to (8, 10) {
      %a = affine.load %di[%n] : memref<10xi64>
      %b = affine.load %dj[%n] : memref<10xi64>
      %ai = arith.index_cast %a : i64 to index
      %bi = arith.index_cast %b : i64 to index
      %v = memref.load %src[%k, %bi, %ai] : memref<8x22x54xf64>
      %i = affine.load %ri[%n] : memref<10xi64>
      %j = affine.load %rj[%n] : memref<10xi64>
      %ii = arith.index_cast %i : i64 to index
      %ji = arith.index_cast %j : i64 to index
      memref.store %v, %dst[%k, %ji, %ii] : memref<8x22x54xf64>
    }
    return
  }
  func.func @main(%dst: tensor<8x22x54xf64>, %src: tensor<8x22x54xf64>,
                  %ri: tensor<10xi64>, %rj: tensor<10xi64>,
                  %di: tensor<10xi64>, %dj: tensor<10xi64>) -> tensor<8x22x54xf64> {
    %0 = enzymexla.jit_call @halo_kernel (%dst, %src, %ri, %rj, %di, %dj) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<8x22x54xf64>, tensor<8x22x54xf64>, tensor<10xi64>, tensor<10xi64>, tensor<10xi64>, tensor<10xi64>) -> tensor<8x22x54xf64>
    return %0 : tensor<8x22x54xf64>
  }
}

// CHECK-LABEL: func.func private @halo_kernel_raised
// CHECK: "stablehlo.gather"
// CHECK-SAME: offset_dims = [1]
// CHECK-SAME: collapsed_slice_dims = [1, 2]
// CHECK-SAME: start_index_map = [1, 2]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: slice_sizes = array<i64: 8, 1, 1>
// CHECK-SAME: (tensor<8x22x54xf64>, tensor<10x2xi64>) -> tensor<10x8xf64>
// CHECK: "stablehlo.scatter"
// CHECK-SAME: update_window_dims = [1]
// CHECK-SAME: inserted_window_dims = [1, 2]
// CHECK-SAME: scatter_dims_to_operand_dims = [1, 2]
// CHECK-SAME: index_vector_dim = 1
// CHECK: }) : (tensor<8x22x54xf64>, tensor<10x2xi64>, tensor<10x8xf64>) -> tensor<8x22x54xf64>

// -----

// Masked scatter where the mask depends ONLY on %n (not on %k):
// %k still becomes a full-slice window dim and dead %n lanes are sent to -1.
module {
  func.func private @masked_n_kernel(%dst: memref<4x8xf64>, %val: memref<4x5xf64>,
                                     %idx: memref<5xi64>, %cond: memref<5xi1>) {
    affine.parallel (%k, %n) = (0, 0) to (4, 5) {
      %c = affine.load %cond[%n] : memref<5xi1>
      scf.if %c {
        %v = affine.load %val[%k, %n] : memref<4x5xf64>
        %i = affine.load %idx[%n] : memref<5xi64>
        %ii = arith.index_cast %i : i64 to index
        memref.store %v, %dst[%k, %ii] : memref<4x8xf64>
      }
    }
    return
  }
  func.func @main(%dst: tensor<4x8xf64>, %val: tensor<4x5xf64>,
                  %idx: tensor<5xi64>, %cond: tensor<5xi1>) -> tensor<4x8xf64> {
    %0 = enzymexla.jit_call @masked_n_kernel (%dst, %val, %idx, %cond) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x8xf64>, tensor<4x5xf64>, tensor<5xi64>, tensor<5xi1>) -> tensor<4x8xf64>
    return %0 : tensor<4x8xf64>
  }
}

// CHECK-LABEL: func.func private @masked_n_kernel_raised
// CHECK: "stablehlo.scatter"
// CHECK-SAME: update_window_dims = [1]
// CHECK-SAME: inserted_window_dims = [1]
// CHECK-SAME: scatter_dims_to_operand_dims = [1]
// CHECK-SAME: index_vector_dim = 1
// CHECK: }) : (tensor<4x8xf64>, tensor<5x1xi64>, tensor<5x4xf64>) -> tensor<4x8xf64>

// -----

// Masked scatter where the mask DOES depend on %k: %k must NOT become a
// full-slice window dim, because individual %k lanes can be masked off.
module {
  func.func private @masked_k_kernel(%dst: memref<4x8xf64>, %val: memref<4x5xf64>,
                                     %idx: memref<5xi64>, %cond: memref<4x5xi1>) {
    affine.parallel (%k, %n) = (0, 0) to (4, 5) {
      %c = affine.load %cond[%k, %n] : memref<4x5xi1>
      scf.if %c {
        %v = affine.load %val[%k, %n] : memref<4x5xf64>
        %i = affine.load %idx[%n] : memref<5xi64>
        %ii = arith.index_cast %i : i64 to index
        memref.store %v, %dst[%k, %ii] : memref<4x8xf64>
      }
    }
    return
  }
  func.func @main(%dst: tensor<4x8xf64>, %val: tensor<4x5xf64>,
                  %idx: tensor<5xi64>, %cond: tensor<4x5xi1>) -> tensor<4x8xf64> {
    %0 = enzymexla.jit_call @masked_k_kernel (%dst, %val, %idx, %cond) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x8xf64>, tensor<4x5xf64>, tensor<5xi64>, tensor<4x5xi1>) -> tensor<4x8xf64>
    return %0 : tensor<4x8xf64>
  }
}

// CHECK-LABEL: func.func private @masked_k_kernel_raised
// CHECK: "stablehlo.scatter"
// CHECK-SAME: inserted_window_dims = [0, 1]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK: }) : (tensor<4x8xf64>, tensor<4x5x2xi64>, tensor<4x5xf64>) -> tensor<4x8xf64>

// -----

// Coupled index: %idx[%k, %n] depends on %k, so %k must NOT be promoted to an
// independent full-slice offset dim.
module {
  func.func private @coupled_gather(%dst: memref<4x5xf64>, %src: memref<4x8xf64>,
                                    %idx: memref<4x5xi64>) {
    affine.parallel (%k, %n) = (0, 0) to (4, 5) {
      %i = affine.load %idx[%k, %n] : memref<4x5xi64>
      %ii = arith.index_cast %i : i64 to index
      %v = memref.load %src[%k, %ii] : memref<4x8xf64>
      affine.store %v, %dst[%k, %n] : memref<4x5xf64>
    }
    return
  }
  func.func @main(%dst: tensor<4x5xf64>, %src: tensor<4x8xf64>,
                  %idx: tensor<4x5xi64>) -> tensor<4x5xf64> {
    %0 = enzymexla.jit_call @coupled_gather (%dst, %src, %idx) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x5xf64>, tensor<4x8xf64>, tensor<4x5xi64>) -> tensor<4x5xf64>
    return %0 : tensor<4x5xf64>
  }
}

// CHECK-LABEL: func.func private @coupled_gather_raised
// CHECK: "stablehlo.gather"
// CHECK-SAME: collapsed_slice_dims = [0, 1]
// CHECK-SAME: start_index_map = [0, 1]
// CHECK-SAME: slice_sizes = array<i64: 1, 1>
// CHECK-SAME: (tensor<4x8xf64>, tensor<4x5x2xi64>) -> tensor<4x5xf64>

// -----

// Runtime scalar dim-0 index with full-slice identity IVs on dims 1 and 2:
// raises directly to dynamic_slice and dynamic_update_slice with no gather
// or scatter.
module {
  func.func private @scalar_slice_kernel(%dst: memref<4x22x54xf64>,
                                         %src: memref<4x22x54xf64>,
                                         %kbuf: memref<1xi64>) {
    %k0 = affine.load %kbuf[0] : memref<1xi64>
    %k = arith.index_cast %k0 : i64 to index
    affine.parallel (%j, %i) = (0, 0) to (22, 54) {
      %v = memref.load %src[%k, %j, %i] : memref<4x22x54xf64>
      %sq = arith.mulf %v, %v : f64
      memref.store %sq, %dst[%k, %j, %i] : memref<4x22x54xf64>
    }
    return
  }
  func.func @main(%dst: tensor<4x22x54xf64>, %src: tensor<4x22x54xf64>,
                  %kbuf: tensor<1xi64>) -> tensor<4x22x54xf64> {
    %0 = enzymexla.jit_call @scalar_slice_kernel (%dst, %src, %kbuf) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x22x54xf64>, tensor<4x22x54xf64>, tensor<1xi64>) -> tensor<4x22x54xf64>
    return %0 : tensor<4x22x54xf64>
  }
}

// CHECK-LABEL: func.func private @scalar_slice_kernel_raised
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.dynamic_slice %arg1, %{{.*}}, %{{.*}}, %{{.*}}, sizes = [1, 22, 54]
// CHECK-NOT: stablehlo.scatter
// CHECK: stablehlo.dynamic_update_slice %arg0, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<4x22x54xf64>, tensor<1x22x54xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x22x54xf64>

// -----

// Diagonal access A[i, i, idx[n]]: dim 2 remains dynamically indexed so the
// all-indexed fallback does not trigger; `usedElsewhere` must prevent dims 0
// and 1 from being promoted to full-slice.
module {
  func.func private @diagonal_kernel(%dst: memref<8x8x10xf64>, %src: memref<8x8x10xf64>, %idx: memref<5xi64>) {
    affine.parallel (%i, %n) = (0, 0) to (8, 5) {
      %j = affine.load %idx[%n] : memref<5xi64>
      %ji = arith.index_cast %j : i64 to index
      %v = memref.load %src[%i, %i, %ji] : memref<8x8x10xf64>
      memref.store %v, %dst[%i, %i, %ji] : memref<8x8x10xf64>
    }
    return
  }
  func.func @main(%dst: tensor<8x8x10xf64>, %src: tensor<8x8x10xf64>, %idx: tensor<5xi64>) -> tensor<8x8x10xf64> {
    %0 = enzymexla.jit_call @diagonal_kernel (%dst, %src, %idx) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<8x8x10xf64>, tensor<8x8x10xf64>, tensor<5xi64>) -> tensor<8x8x10xf64>
    return %0 : tensor<8x8x10xf64>
  }
}

// CHECK-LABEL: func.func private @diagonal_kernel_raised
// CHECK: "stablehlo.gather"
// CHECK-SAME: collapsed_slice_dims = [0, 1, 2]
// CHECK-SAME: slice_sizes = array<i64: 1, 1, 1>
// CHECK: "stablehlo.scatter"
// CHECK-SAME: inserted_window_dims = [0, 1, 2]

// -----

// Multi-dim non-contiguous full-slice dims with permuted IV order:
// src[j, idx[n], i] -> dst[j, idx[n], i] where loop IVs are (i, n, j).
module {
  func.func private @permuted_multi_full_slice(%dst: memref<5x20x4xf64>,
                                               %src: memref<5x20x4xf64>,
                                               %idx: memref<6xi64>) {
    affine.parallel (%i, %n, %j) = (0, 0, 0) to (4, 6, 5) {
      %r = affine.load %idx[%n] : memref<6xi64>
      %ri = arith.index_cast %r : i64 to index
      %v = memref.load %src[%j, %ri, %i] : memref<5x20x4xf64>
      memref.store %v, %dst[%j, %ri, %i] : memref<5x20x4xf64>
    }
    return
  }
  func.func @main(%dst: tensor<5x20x4xf64>, %src: tensor<5x20x4xf64>,
                  %idx: tensor<6xi64>) -> tensor<5x20x4xf64> {
    %0 = enzymexla.jit_call @permuted_multi_full_slice (%dst, %src, %idx) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<5x20x4xf64>, tensor<5x20x4xf64>, tensor<6xi64>) -> tensor<5x20x4xf64>
    return %0 : tensor<5x20x4xf64>
  }
}

// CHECK-LABEL: func.func private @permuted_multi_full_slice_raised
// CHECK: "stablehlo.gather"
// CHECK-SAME: offset_dims = [1, 2]
// CHECK-SAME: collapsed_slice_dims = [1]
// CHECK-SAME: start_index_map = [1]
// CHECK-SAME: slice_sizes = array<i64: 5, 1, 4>
// CHECK-SAME: (tensor<5x20x4xf64>, tensor<6x1xi64>) -> tensor<6x5x4xf64>
// CHECK: "stablehlo.scatter"
// CHECK-SAME: update_window_dims = [1, 2]
// CHECK-SAME: inserted_window_dims = [1]
// CHECK-SAME: scatter_dims_to_operand_dims = [1]
// CHECK: }) : (tensor<5x20x4xf64>, tensor<6x1xi64>, tensor<6x5x4xf64>) -> tensor<5x20x4xf64>

// -----

// Guarded negative constant scalar index must stay a valid dynamic_slice
// (never fold to an invalid negative static slice).
module {
  func.func private @guarded_neg_scalar_load(%dst: memref<8xf64>,
                                             %src: memref<8x4xf64>,
                                             %cond: memref<1xi1>) {
    %cm1 = arith.constant -1 : index
    %c = affine.load %cond[0] : memref<1xi1>
    affine.parallel (%i) = (0) to (8) {
      scf.if %c {
        %v = memref.load %src[%i, %cm1] : memref<8x4xf64>
        affine.store %v, %dst[%i] : memref<8xf64>
      }
    }
    return
  }
  func.func @main(%dst: tensor<8xf64>, %src: tensor<8x4xf64>,
                  %cond: tensor<1xi1>) -> tensor<8xf64> {
    %0 = enzymexla.jit_call @guarded_neg_scalar_load (%dst, %src, %cond) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<8xf64>, tensor<8x4xf64>, tensor<1xi1>) -> tensor<8xf64>
    return %0 : tensor<8xf64>
  }
}

// CHECK-LABEL: func.func private @guarded_neg_scalar_load_raised
// CHECK: stablehlo.dynamic_slice %arg1, %{{.*}}, %{{.*}}, sizes = [8, 1]

// -----

// Non-identity IVs (nonzero lower bound, step != 1, or lb = 0 with
// ub != dimSize) must not be promoted to full-slice dims.
module {
  func.func private @non_identity_ivs(%dst: memref<8x4xf64>, %src: memref<16x8xf64>,
                                      %idx: memref<4xi64>) {
    affine.parallel (%i, %n) = (2, 0) to (10, 4) {
      %r = affine.load %idx[%n] : memref<4xi64>
      %ri = arith.index_cast %r : i64 to index
      %v = memref.load %src[%i, %ri] : memref<16x8xf64>
      affine.store %v, %dst[%i - 2, %n] : memref<8x4xf64>
    }
    return
  }
  func.func @main(%dst: tensor<8x4xf64>, %src: tensor<16x8xf64>,
                  %idx: tensor<4xi64>) -> tensor<8x4xf64> {
    %0 = enzymexla.jit_call @non_identity_ivs (%dst, %src, %idx) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<8x4xf64>, tensor<16x8xf64>, tensor<4xi64>) -> tensor<8x4xf64>
    return %0 : tensor<8x4xf64>
  }
}

// CHECK-LABEL: func.func private @non_identity_ivs_raised
// CHECK: "stablehlo.gather"
// CHECK-SAME: collapsed_slice_dims = [0, 1]
// CHECK-SAME: slice_sizes = array<i64: 1, 1>

// -----

// Non-identity IV with step = 2 must not be promoted to full-slice.
module {
  func.func private @non_identity_step2(%dst: memref<8x4xf64>, %src: memref<16x8xf64>,
                                        %idx: memref<4xi64>) {
    affine.parallel (%i, %n) = (0, 0) to (16, 4) step (2, 1) {
      %r = affine.load %idx[%n] : memref<4xi64>
      %ri = arith.index_cast %r : i64 to index
      %v = memref.load %src[%i, %ri] : memref<16x8xf64>
      affine.store %v, %dst[%i floordiv 2, %n] : memref<8x4xf64>
    }
    return
  }
  func.func @main(%dst: tensor<8x4xf64>, %src: tensor<16x8xf64>,
                  %idx: tensor<4xi64>) -> tensor<8x4xf64> {
    %0 = enzymexla.jit_call @non_identity_step2 (%dst, %src, %idx) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<8x4xf64>, tensor<16x8xf64>, tensor<4xi64>) -> tensor<8x4xf64>
    return %0 : tensor<8x4xf64>
  }
}

// CHECK-LABEL: func.func private @non_identity_step2_raised
// CHECK: "stablehlo.gather"
// CHECK-SAME: collapsed_slice_dims = [0, 1]
// CHECK-SAME: slice_sizes = array<i64: 1, 1>

// -----

// Non-identity IV with lb = 0 and ub != dimSize must not be promoted.
module {
  func.func private @non_identity_ub_mismatch(%dst: memref<4x4xf64>, %src: memref<8x8xf64>,
                                              %idx: memref<4xi64>) {
    affine.parallel (%i, %n) = (0, 0) to (4, 4) {
      %r = affine.load %idx[%n] : memref<4xi64>
      %ri = arith.index_cast %r : i64 to index
      %v = memref.load %src[%i, %ri] : memref<8x8xf64>
      affine.store %v, %dst[%i, %n] : memref<4x4xf64>
    }
    return
  }
  func.func @main(%dst: tensor<4x4xf64>, %src: tensor<8x8xf64>,
                  %idx: tensor<4xi64>) -> tensor<4x4xf64> {
    %0 = enzymexla.jit_call @non_identity_ub_mismatch (%dst, %src, %idx) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4x4xf64>, tensor<8x8xf64>, tensor<4xi64>) -> tensor<4x4xf64>
    return %0 : tensor<4x4xf64>
  }
}

// CHECK-LABEL: func.func private @non_identity_ub_mismatch_raised
// CHECK: "stablehlo.gather"
// CHECK-SAME: collapsed_slice_dims = [0, 1]
// CHECK-SAME: slice_sizes = array<i64: 1, 1>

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

// Zero-sized full-slice candidate dimension must not be promoted to a
// zero-sized dynamic_update_slice window.
module {
  func.func private @zero_full_slice_dim(%dst: memref<0x8xf64>, %val: memref<0xf64>,
                                         %kbuf: memref<1xi64>) {
    %k0 = affine.load %kbuf[0] : memref<1xi64>
    %k = arith.index_cast %k0 : i64 to index
    affine.parallel (%i) = (0) to (0) {
      %v = affine.load %val[%i] : memref<0xf64>
      memref.store %v, %dst[%i, %k] : memref<0x8xf64>
    }
    return
  }
  func.func @main(%dst: tensor<0x8xf64>, %val: tensor<0xf64>,
                  %kbuf: tensor<1xi64>) -> tensor<0x8xf64> {
    %0 = enzymexla.jit_call @zero_full_slice_dim (%dst, %val, %kbuf) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<0x8xf64>, tensor<0xf64>, tensor<1xi64>) -> tensor<0x8xf64>
    return %0 : tensor<0x8xf64>
  }
}

// CHECK-LABEL: func.func private @zero_full_slice_dim_raised
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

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
