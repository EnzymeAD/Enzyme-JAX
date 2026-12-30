// RUN: enzymexlamlir-opt %s --affine-cfg --canonicalize --split-input-file | FileCheck %s --check-prefix=AFFINE
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(raise-affine-to-stablehlo{enable_lockstep_for=true})" --split-input-file | FileCheck %s --check-prefix=RAISE

// An affine.for loop containing llvm.intr.assume still parallelizes cleanly
// (isLoopMemoryParallel).
func.func @affine_for_with_assume_parallelizes(%dst: memref<8xf64>,
                                               %src: memref<8xf64>) {
  %c8_i64 = arith.constant 8 : i64
  affine.for %i = 0 to 8 {
    %ii = arith.index_cast %i : index to i64
    %c = arith.cmpi ult, %ii, %c8_i64 : i64
    llvm.intr.assume %c : i1
    %x = affine.load %src[%i] : memref<8xf64>
    affine.store %x, %dst[%i] : memref<8xf64>
  }
  return
}

// AFFINE-LABEL: func.func @affine_for_with_assume_parallelizes
// AFFINE: affine.parallel (%{{.*}}) = (0) to (8)
// RAISE-LABEL: func.func private @affine_for_with_assume_parallelizes_raised
// RAISE-NOT: stablehlo.while
// RAISE-NOT: llvm.intr.assume

// -----

// PrepMergeNestedAffineParallelLoops sinks llvm.intr.assume from outer into
// inner affine.parallel so nested parallel loops merge cleanly.
func.func @nested_parallel_with_assume_merges(%dst: memref<4x8xf64>,
                                              %src: memref<4x8xf64>,
                                              %k: i64) {
  %c4_i64 = arith.constant 4 : i64
  affine.parallel (%i) = (0) to (4) {
    %cond = arith.cmpi ult, %k, %c4_i64 : i64
    llvm.intr.assume %cond : i1
    affine.parallel (%j) = (0) to (8) {
      %v = affine.load %src[%i, %j] : memref<4x8xf64>
      affine.store %v, %dst[%i, %j] : memref<4x8xf64>
    }
  }
  return
}

// AFFINE-LABEL: func.func @nested_parallel_with_assume_merges
// AFFINE: affine.parallel (%{{.*}}, %{{.*}}) = (0, 0) to (4, 8)
// AFFINE-NOT: affine.parallel
// RAISE-LABEL: func.func @nested_parallel_with_assume_merges

// -----

// A non-parallel loop (WAR dependence: loads buf[k + 1], stores buf[k]) that
// contains llvm.intr.assume still raises in lock step rather than falling back
// to stablehlo.while (isLoopMemoryLockStepExecutable).
func.func @lockstep_for_with_assume(%buf: memref<8xf64>) {
  %c8_i64 = arith.constant 8 : i64
  affine.for %k = 0 to 7 {
    %k64 = arith.index_cast %k : index to i64
    %c = arith.cmpi ult, %k64, %c8_i64 : i64
    llvm.intr.assume %c : i1
    %v = affine.load %buf[%k + 1] : memref<8xf64>
    affine.store %v, %buf[%k] : memref<8xf64>
  }
  return
}

// AFFINE-LABEL: func.func @lockstep_for_with_assume
// AFFINE: affine.for
// RAISE-LABEL: func.func private @lockstep_for_with_assume_raised
// RAISE-NOT: stablehlo.while
// RAISE-NOT: llvm.intr.assume
// RAISE: stablehlo.slice
// RAISE: stablehlo.dynamic_update_slice

// -----

// An intervening llvm.intr.assume does not count as a write to a buffer
// (mayWriteTo), so LiftMemrefRead still hoists a conditional-indexed load.
#set = affine_set<(d0) : (d0 - 2 >= 0)>
func.func @lift_memref_read_past_assume(%src: memref<8xf64>,
                                        %dst: memref<8xf64>) {
  %c0 = arith.constant 0 : index
  %c8_i64 = arith.constant 8 : i64
  affine.parallel (%i) = (0) to (8) {
    %idx = affine.if #set(%i) -> index {
      affine.yield %i : index
    } else {
      affine.yield %c0 : index
    }
    %idx64 = arith.index_cast %idx : index to i64
    %cond = arith.cmpi ult, %idx64, %c8_i64 : i64
    llvm.intr.assume %cond : i1
    %v = memref.load %src[%idx] : memref<8xf64>
    affine.store %v, %dst[%i] : memref<8xf64>
  }
  return
}

// AFFINE-LABEL: func.func @lift_memref_read_past_assume
// AFFINE: affine.if
// AFFINE-NEXT: affine.load
// AFFINE: } else {
// AFFINE-NEXT: affine.load
// AFFINE-NOT: affine.if
// AFFINE-NOT: memref.load
// RAISE-LABEL: func.func private @lift_memref_read_past_assume_raised
