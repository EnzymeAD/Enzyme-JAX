// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(affine-cfg,canonicalize)" --split-input-file | FileCheck %s

// An intervening store to the same buffer between the conditional and the load
// prevents hoisting the load into the earlier conditional; instead the load
// splits in place after the store so it observes the written value.
module {
  func.func @intervening_store_splits_after(%m: memref<3xf64>) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 3 {
      %im1 = arith.subi %i, %c1 : index
      %cond = arith.cmpi sgt, %i, %c1 : index
      %idx = arith.select %cond, %im1, %i : index
      affine.store %c7, %m[%i - 1] : memref<3xf64>
      %v = memref.load %m[%idx] : memref<3xf64>
      affine.store %v, %m[%i] : memref<3xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_store_splits_after(
// CHECK: affine.for %[[I:.+]] = 1 to 3 {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]] - 1]
// CHECK-NEXT: %[[V:.+]] = affine.if
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[1]
// CHECK-NEXT: affine.yield %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[1]
// CHECK-NEXT: affine.yield %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[V]], %arg0[%[[I]]]

// -----

// When the conditional yields a branch-local value, an in-place copy cannot
// be formed at the load; an intervening store must block hoisting altogether.
module {
  func.func @intervening_store_branch_local_yield(%m: memref<6xf64>, %out: memref<4xf64> {llvm.noalias}, %c: i1) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 0 to 4 {
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      affine.store %c7, %m[%i] : memref<6xf64>
      %v = memref.load %m[%idx] : memref<6xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_store_branch_local_yield(
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK-NEXT: %[[IDX:.+]] = scf.if %arg2 -> (index) {
// CHECK-NOT: load
// CHECK: } else {
// CHECK-NOT: load
// CHECK: }
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: %[[V:.+]] = memref.load %arg0[%[[IDX]]]
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[I]]]

// -----

// An intervening store to another argument without llvm.noalias may alias the
// loaded buffer, so hoisting above the store is blocked.
module {
  func.func @intervening_store_aliasing_arg(%m: memref<6xf64>, %other: memref<6xf64>, %out: memref<4xf64> {llvm.noalias}, %c: i1) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 0 to 4 {
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      affine.store %c7, %other[%i] : memref<6xf64>
      %v = memref.load %m[%idx] : memref<6xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_store_aliasing_arg(
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK-NEXT: %[[IDX:.+]] = scf.if %arg3 -> (index) {
// CHECK-NOT: load
// CHECK: } else {
// CHECK-NOT: load
// CHECK: }
// CHECK-NEXT: affine.store %{{.+}}, %arg1[%[[I]]]
// CHECK-NEXT: %[[V:.+]] = memref.load %arg0[%[[IDX]]]
// CHECK-NEXT: affine.store %[[V]], %arg2[%[[I]]]

// -----

// With llvm.noalias, the intervening store to %other cannot alias %m, so the
// load still hoists into the conditional above the store.
module {
  func.func @intervening_store_noalias_lifts(%m: memref<6xf64> {llvm.noalias}, %other: memref<6xf64>, %out: memref<4xf64> {llvm.noalias}, %c: i1) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 0 to 4 {
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      affine.store %c7, %other[%i] : memref<6xf64>
      %v = memref.load %m[%idx] : memref<6xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_store_noalias_lifts(
// CHECK: affine.parallel (%[[I:.+]]) = (0) to (4) {
// CHECK-NEXT: %[[V:.+]] = scf.if %arg3 -> (f64) {
// CHECK: affine.load %arg0[%[[I]] + 1]
// CHECK: } else {
// CHECK: affine.load %arg0[%[[I]]]
// CHECK: }
// CHECK-NEXT: affine.store %{{.+}}, %arg1[%[[I]]]
// CHECK-NEXT: affine.store %[[V]], %arg2[%[[I]]]

// -----

// A write nested inside an intervening scf.if must also block hoisting.
module {
  func.func @intervening_nested_if_store(%m: memref<6xf64>, %out: memref<4xf64> {llvm.noalias}, %c: i1, %g: i1) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 0 to 4 {
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      scf.if %g {
        affine.store %c7, %m[%i] : memref<6xf64>
      }
      %v = memref.load %m[%idx] : memref<6xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_nested_if_store(
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK-NEXT: %[[IDX:.+]] = scf.if %arg2 -> (index) {
// CHECK-NOT: load
// CHECK: } else {
// CHECK-NOT: load
// CHECK: }
// CHECK-NEXT: scf.if %arg3 {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: }
// CHECK-NEXT: %[[V:.+]] = memref.load %arg0[%[[IDX]]]
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[I]]]

// -----

// An intervening unknown call may write to an escaped argument buffer.
module {
  func.func private @clobber()
  func.func @intervening_call_blocks(%m: memref<6xf64>, %out: memref<4xf64> {llvm.noalias}, %c: i1) {
    %c1 = arith.constant 1 : index
    affine.for %i = 0 to 4 {
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      func.call @clobber() : () -> ()
      %v = memref.load %m[%idx] : memref<6xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_call_blocks(
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK-NEXT: %[[IDX:.+]] = scf.if %arg2 -> (index) {
// CHECK-NOT: load
// CHECK: } else {
// CHECK-NOT: load
// CHECK: }
// CHECK-NEXT: call @clobber()
// CHECK-NEXT: %[[V:.+]] = memref.load %arg0[%[[IDX]]]
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[I]]]

// -----

// A non-captured stack alloca cannot be written by @clobber, so the load still
// hoists above the call.
module {
  func.func private @clobber()
  func.func @intervening_call_noncaptured_alloca(%out: memref<4xf64> {llvm.noalias}, %c: i1, %x: f64) {
    %c1 = arith.constant 1 : index
    %alloca = memref.alloca() : memref<6xf64>
    affine.for %i = 0 to 4 {
      affine.store %x, %alloca[%i] : memref<6xf64>
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      func.call @clobber() : () -> ()
      %v = memref.load %alloca[%idx] : memref<6xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_call_noncaptured_alloca(
// CHECK: %[[A:.+]] = memref.alloca()
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK-NEXT: affine.store %arg2, %[[A]][%[[I]]]
// CHECK-NEXT: %[[V:.+]] = scf.if %arg1 -> (f64) {
// CHECK: affine.load %[[A]][%[[I]] + 1]
// CHECK: } else {
// CHECK: affine.load %[[A]][%[[I]]]
// CHECK: }
// CHECK-NEXT: call @clobber()
// CHECK-NEXT: affine.store %[[V]], %arg0[%[[I]]]

// -----

// When the conditional selects the memref itself (with a non-affine index so
// MoveLoadToAffine does not handle it first), a store to either branch buffer
// between the conditional and the load must block hoisting.
module {
  func.func @conditional_selected_memref(%out: memref<4xf64> {llvm.noalias}, %c: i1, %x: f64) {
    %c7 = arith.constant 7.0 : f64
    %a = memref.alloca() : memref<20xf64>
    %b = memref.alloca() : memref<20xf64>
    affine.for %i = 0 to 4 {
      affine.store %x, %a[%i] : memref<20xf64>
      affine.store %x, %b[%i] : memref<20xf64>
      %buf = scf.if %c -> (memref<16xf64, strided<[1], offset: ?>>) {
        %sa = memref.subview %a[1] [16] [1] : memref<20xf64> to memref<16xf64, strided<[1], offset: 1>>
        %ca = memref.cast %sa : memref<16xf64, strided<[1], offset: 1>> to memref<16xf64, strided<[1], offset: ?>>
        scf.yield %ca : memref<16xf64, strided<[1], offset: ?>>
      } else {
        %sb = memref.subview %b[0] [16] [1] : memref<20xf64> to memref<16xf64, strided<[1], offset: 0>>
        %cb = memref.cast %sb : memref<16xf64, strided<[1], offset: 0>> to memref<16xf64, strided<[1], offset: ?>>
        scf.yield %cb : memref<16xf64, strided<[1], offset: ?>>
      }
      affine.store %c7, %a[%i + 1] : memref<20xf64>
      %k = arith.muli %i, %i : index
      %v = memref.load %buf[%k] : memref<16xf64, strided<[1], offset: ?>>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @conditional_selected_memref(
// CHECK: %[[A:.+]] = memref.alloca()
// CHECK: %[[B:.+]] = memref.alloca()
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK: %[[BUF:.+]] = scf.if %arg1 -> (memref<16xf64, strided<[1], offset: ?>>) {
// CHECK-NOT: load
// CHECK: } else {
// CHECK-NOT: load
// CHECK: }
// CHECK-NEXT: affine.store %cst, %[[A]][%[[I]] + 1]
// CHECK-NEXT: %[[K:.+]] = arith.muli %[[I]], %[[I]]
// CHECK-NEXT: %[[V:.+]] = memref.load %[[BUF]][%[[K]]]
// CHECK-NEXT: affine.store %[[V]], %arg0[%[[I]]]

// -----

// Path B (impure op between conditional and load) with an intervening store
// between postOp and the load must keep the load after the store.
module {
  func.func @path_b_intervening_store(%c: i1, %k: memref<1xindex> {llvm.noalias}, %m: memref<8xf64>, %out: memref<4xf64> {llvm.noalias}) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 0 to 4 {
      %r = scf.if %c -> (index) {
        scf.yield %c0 : index
      } else {
        scf.yield %c1 : index
      }
      %off = memref.load %k[%c0] : memref<1xindex>
      %idx0 = arith.addi %r, %i : index
      %idx = arith.addi %idx0, %off : index
      affine.store %c7, %m[%i] : memref<8xf64>
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @path_b_intervening_store(
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK-NEXT: %[[OFF:.+]] = affine.load %arg1[0]
// CHECK-NEXT: affine.store %cst, %arg2[%[[I]]]
// CHECK-NEXT: %[[V:.+]] = scf.if %arg0 -> (f64) {
// CHECK: %[[TIDX:.+]] = arith.addi %[[I]], %[[OFF]]
// CHECK: memref.load %arg2[%[[TIDX]]]
// CHECK: } else {
// CHECK: %[[E0:.+]] = arith.addi %[[OFF]], %[[I]]
// CHECK: %[[EIDX:.+]] = arith.addi %[[E0]], %c1
// CHECK: memref.load %arg2[%[[EIDX]]]
// CHECK: affine.store %[[V]], %arg3[%[[I]]]

// -----

// An intervening linalg.fill (carries both HasRecursiveMemoryEffects and
// MemoryEffectOpInterface) writes to %m and must block hoisting.
module {
  func.func @intervening_linalg_fill_blocks(%m: memref<6xf64>, %out: memref<4xf64> {llvm.noalias}, %c: i1) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 0 to 4 {
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      linalg.fill ins(%c7 : f64) outs(%m : memref<6xf64>)
      %v = memref.load %m[%idx] : memref<6xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_linalg_fill_blocks(
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK-NEXT: %[[IDX:.+]] = scf.if %arg2 -> (index) {
// CHECK-NOT: load
// CHECK: } else {
// CHECK-NOT: load
// CHECK: }
// CHECK-NEXT: linalg.fill ins(%{{.+}} : f64) outs(%arg0 : memref<6xf64>)
// CHECK-NEXT: %[[V:.+]] = memref.load %arg0[%[[IDX]]]
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[I]]]

// -----

// An intervening barrier synchronizes an earlier write to %m from other
// threads and must block hoisting the subsequent load above the barrier.
module {
  func.func @intervening_barrier_blocks(%m: memref<6xf64>, %out: memref<4xf64> {llvm.noalias}, %c: i1) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.parallel (%i) = (0) to (4) {
      affine.store %c7, %m[%i] : memref<6xf64>
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      "enzymexla.barrier"(%i) : (index) -> ()
      %v = memref.load %m[%idx] : memref<6xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @intervening_barrier_blocks(
// CHECK: affine.parallel (%[[I:.+]]) = (0) to (4) {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: %[[IDX:.+]] = scf.if %arg2 -> (index) {
// CHECK-NOT: load
// CHECK: } else {
// CHECK-NOT: load
// CHECK: }
// CHECK-NEXT: "enzymexla.barrier"(%[[I]])
// CHECK-NEXT: %[[V:.+]] = memref.load %arg0[%[[IDX]]]
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[I]]]

// -----

// Conditional selecting external memrefs directly with an intervening store to
// one branch buffer splits the load in place after the store.
#set_ext = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @conditional_selected_external_memref(%out: memref<4xf64> {llvm.noalias}, %x: f64) {
    %c7 = arith.constant 7.0 : f64
    %a = memref.alloca() : memref<16xf64>
    %b = memref.alloca() : memref<16xf64>
    affine.for %i = 0 to 4 {
      affine.store %x, %a[%i] : memref<16xf64>
      affine.store %x, %b[%i] : memref<16xf64>
      %buf = affine.if #set_ext(%i) -> memref<16xf64> {
        affine.yield %a : memref<16xf64>
      } else {
        affine.yield %b : memref<16xf64>
      }
      affine.store %c7, %a[%i] : memref<16xf64>
      %k = arith.muli %i, %i : index
      %v = memref.load %buf[%k] : memref<16xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @conditional_selected_external_memref(
// CHECK: %[[A:.+]] = memref.alloca()
// CHECK: %[[B:.+]] = memref.alloca()
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK: affine.store %cst, %[[A]][%[[I]]]
// CHECK-NEXT: %[[V:.+]] = affine.if
// CHECK: memref.load %[[A]][
// CHECK: } else {
// CHECK: memref.load %[[B]][
// CHECK: affine.store %[[V]], %arg0[%[[I]]]

// -----

// A write after the load inside a guaranteed-to-run loop can modify the buffer
// for subsequent iterations; with a branch-local yield, hoisting out of the
// loop must be rejected.
module {
  func.func @loop_write_after_load_no_hoist(%m: memref<6xf64>, %out: memref<4xf64> {llvm.noalias}, %c: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 0 to 4 {
      %idx = scf.if %c -> (index) {
        %i1 = arith.addi %i, %c1 : index
        scf.yield %i1 : index
      } else {
        scf.yield %i : index
      }
      scf.for %j = %c0 to %c4 step %c1 {
        %v = memref.load %m[%idx] : memref<6xf64>
        memref.store %v, %out[%j] : memref<4xf64>
        memref.store %c7, %m[%j] : memref<6xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @loop_write_after_load_no_hoist(
// CHECK: affine.for %[[I:.+]] = 0 to 4 {
// CHECK-NEXT: %[[IDX:.+]] = scf.if %arg2 -> (index) {
// CHECK-NOT: load
// CHECK: } else {
// CHECK-NOT: load
// CHECK: }
// CHECK-NEXT: affine.for %[[J:.+]] = 0 to 4 {
// CHECK-NEXT: %[[V:.+]] = memref.load %arg0[%[[IDX]]]
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[J]]]
// CHECK-NEXT: affine.store %cst, %arg0[%[[J]]]
