// RUN: enzymexlamlir-opt --affine-cfg --split-input-file %s | FileCheck %s

// Two stores m[%i - 1] and m[%i] inside `affine.for %i` differ by a constant
// offset in each iteration, yet write the same element across adjacent
// iterations: `m[%i - 1]` at iteration `i` overwrites what `m[%i]` wrote at
// iteration `i - 1`. AffineForReductionIter must not treat them as disjoint
// and carry `m[%i]`'s value across the loop.

module {
  func.func @adjacent_loop_iv_stores_not_apart(%m: memref<4xf64>) {
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 3 {
      affine.store %c7, %m[%i - 1] : memref<4xf64>
      %v = affine.load %m[%i - 1] : memref<4xf64>
      affine.store %v, %m[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @adjacent_loop_iv_stores_not_apart(
// CHECK-NOT:     iter_args
// CHECK:         affine.for %[[I:.+]] = 1 to 3 {
// CHECK-NEXT:      affine.store %{{.+}}, %arg0[%[[I]] - 1]
// CHECK-NEXT:      %[[V:.+]] = affine.load %arg0[%[[I]] - 1]
// CHECK-NEXT:      affine.store %[[V]], %arg0[%[[I]]]
// CHECK-NEXT:    }

// -----

// Two stores indexed by an outer loop variable (`w[%i]` and `w[%i + 25]`) are
// invariant in the inner reduction loop `%k` and remain disjoint across every
// pair of `%k` iterations, so both still carry.

module {
  func.func @outer_iv_accumulators_still_apart(%w: memref<50xf64>, %x: memref<4xf64>) {
    affine.parallel (%i) = (0) to (25) {
      affine.for %k = 0 to 4 {
        %xk = affine.load %x[%k] : memref<4xf64>
        %a = affine.load %w[%i] : memref<50xf64>
        %a1 = arith.addf %a, %xk : f64
        affine.store %a1, %w[%i] : memref<50xf64>
        %b = affine.load %w[%i + 25] : memref<50xf64>
        %b1 = arith.subf %b, %xk : f64
        affine.store %b1, %w[%i + 25] : memref<50xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @outer_iv_accumulators_still_apart(
// CHECK:         affine.for %{{.+}} = 0 to 4 iter_args(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) -> (f64, f64)

// -----

// 2D positive: dim 0 varies with `%k` (not invariant), while dim 1 is
// invariant in `%k` and differs by a nonzero constant (`%r` vs `%r + 1`),
// so the two stores remain disjoint across all iterations of `%k`.

module {
  func.func @two_d_invariant_second_dim_apart(%m: memref<4x8xf64>, %x: memref<4xf64>) {
    %c7 = arith.constant 7.0 : f64
    affine.parallel (%r) = (0) to (4) {
      affine.for %k = 1 to 3 {
        %xk = affine.load %x[%k] : memref<4xf64>
        affine.store %c7, %m[%k - 1, %r + 1] : memref<4x8xf64>
        %acc = affine.load %m[%k - 1, %r] : memref<4x8xf64>
        %s = arith.addf %acc, %xk : f64
        affine.store %s, %m[%k, %r] : memref<4x8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @two_d_invariant_second_dim_apart(
// CHECK:         affine.for %{{.+}} = 1 to 3 iter_args(%{{.+}} = %{{.+}}) -> (f64)

// -----

// 2D negative: dim 0 is invariant and equal (`%r`), while dim 1 varies with
// `%k` (`%k - 1` vs `%k`), so iteration `k` overwrites iteration `k - 1`.

module {
  func.func @two_d_variant_second_dim_not_apart(%m: memref<4x4xf64>) {
    %c7 = arith.constant 7.0 : f64
    affine.parallel (%r) = (0) to (4) {
      affine.for %k = 1 to 3 {
        affine.store %c7, %m[%r, %k - 1] : memref<4x4xf64>
        %v = affine.load %m[%r, %k - 1] : memref<4x4xf64>
        affine.store %v, %m[%r, %k] : memref<4x4xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @two_d_variant_second_dim_not_apart(
// CHECK-NOT:     iter_args
// CHECK:         affine.for %[[K:.+]] = 1 to 3 {
// CHECK-NEXT:      affine.store %{{.+}}, %arg0[%[[R:.+]], %[[K]] - 1]
// CHECK-NEXT:      %[[V:.+]] = affine.load %arg0[%[[R]], %[[K]] - 1]
// CHECK-NEXT:      affine.store %[[V]], %arg0[%[[R]], %[[K]]]
// CHECK-NEXT:    }

// -----

// AffineForReductionSink: an `iter_args`-carrying loop must not sink a store
// `m[%i]` past the loop when another store writes `m[%i - 1]` inside the same
// loop (overwriting what `m[%i]` wrote on the previous iteration).

module {
  func.func @reduction_sink_adjacent_stores_not_apart(%m: memref<4xf64>, %init: f64) -> f64 {
    %c7 = arith.constant 7.0 : f64
    %c1 = arith.constant 1.0 : f64
    %res = affine.for %i = 1 to 3 iter_args(%acc = %init) -> (f64) {
      %next = arith.addf %acc, %c1 : f64
      affine.store %c7, %m[%i - 1] : memref<4xf64>
      affine.store %next, %m[%i] : memref<4xf64>
      affine.yield %next : f64
    }
    return %res : f64
  }
}

// CHECK-LABEL: func.func @reduction_sink_adjacent_stores_not_apart(
// CHECK:         affine.for %[[I:.+]] = 1 to 3 iter_args(%[[ACC:.+]] = %arg1) -> (f64) {
// CHECK:           affine.store %{{.+}}, %arg0[%[[I]] - 1]
// CHECK-NEXT:      affine.store %[[NEXT:.+]], %arg0[%[[I]]]
// CHECK-NEXT:      affine.yield %[[NEXT]] : f64
// CHECK-NEXT:    }
// CHECK-NEXT:    return

// -----

// Different dim/symbol partitions over the same operand list must not be
// compared as matching AffineMap indices (guards am.getNumDims() != bm.getNumDims()).

module {
  func.func @mismatched_num_dims_not_apart(%m: memref<4x8xf64>, %n: index) {
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 3 {
      affine.store %c7, %m[%i - 1, symbol(%n)] : memref<4x8xf64>
      %v = affine.load %m[%i - 1, %n] : memref<4x8xf64>
      affine.store %v, %m[%i, %n] : memref<4x8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @mismatched_num_dims_not_apart(
// CHECK-NOT:     iter_args
// CHECK:         affine.for %{{.+}} = 1 to 3 {

// -----

// A symbol operand defined inside the loop (`%s`) is not treated as invariant
// by `storesApart` (exercises the symbol-operand invariance check).

module {
  func.func @loop_local_symbol_not_apart(%m: memref<8xf64>, %buf: memref<?xf64>) {
    %c0 = arith.constant 0 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 4 {
      %s = memref.dim %buf, %c0 : memref<?xf64>
      affine.store %c7, %m[symbol(%s) - 1] : memref<8xf64>
      %v = affine.load %m[symbol(%s) - 1] : memref<8xf64>
      affine.store %v, %m[symbol(%s)] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @loop_local_symbol_not_apart(
// CHECK-NOT:     iter_args
// CHECK:         affine.for %{{.+}} = 1 to 4 {

// -----

// Non-identity (broadcast/strided) layout: logical indices `0` and `1` alias
// physically under `strided<[0]>`, so storesApart must return false.

module {
  func.func @non_identity_strided_layout_not_apart(%m: memref<2xf64, strided<[0]>>, %init: f64) -> f64 {
    %c7 = arith.constant 7.0 : f64
    %c1 = arith.constant 1.0 : f64
    %res = affine.for %i = 0 to 4 iter_args(%acc = %init) -> (f64) {
      %next = arith.addf %acc, %c1 : f64
      affine.store %c7, %m[0] : memref<2xf64, strided<[0]>>
      affine.store %next, %m[1] : memref<2xf64, strided<[0]>>
      affine.yield %next : f64
    }
    return %res : f64
  }
}

// CHECK-LABEL: func.func @non_identity_strided_layout_not_apart(
// CHECK:         affine.for %{{.+}} = 0 to 4 iter_args(%{{.+}} = %arg1) -> (f64) {
// CHECK:           affine.store %{{.+}}, %arg0[0] : memref<2xf64, strided<[0]>>
// CHECK-NEXT:      affine.store %[[NEXT:.+]], %arg0[1] : memref<2xf64, strided<[0]>>
// CHECK-NEXT:      affine.yield %[[NEXT]] : f64
// CHECK-NEXT:    }
// CHECK-NEXT:    return
