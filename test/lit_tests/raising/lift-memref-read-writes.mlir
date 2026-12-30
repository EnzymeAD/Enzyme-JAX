// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(affine-cfg)" --split-input-file | FileCheck %s

// LiftMemrefRead moves a load whose index comes out of a conditional into that
// conditional, so that each branch loads with its own index. That takes the
// load ahead of everything between the two. Here a store to the buffer sits
// there, and the element the first branch reads is the one it writes: the load
// has to stay behind the store, in a copy of the conditional.

module {
  func.func @store_between(%m: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}) {
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %im1 = arith.subi %i, %c1 : index
      %cond = arith.cmpi sge, %i, %c3 : index
      %idx = arith.select %cond, %i, %im1 : index
      affine.store %c7, %m[%i] : memref<8xf64>
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @store_between(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: %[[V:.+]] = affine.if #{{.+}}(%[[I]]) -> f64 {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]]]
// CHECK-NEXT: affine.yield %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] - 1]
// CHECK-NEXT: affine.yield %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[I]]]

// -----

// The store is to another buffer, which may be the same one.

module {
  func.func @store_to_other_buffer(%m: memref<8xf64>, %s: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}) {
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %im1 = arith.subi %i, %c1 : index
      %cond = arith.cmpi sge, %i, %c3 : index
      %idx = arith.select %cond, %i, %im1 : index
      affine.store %c7, %s[%i] : memref<8xf64>
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @store_to_other_buffer(
// CHECK: affine.store %{{.+}}, %arg1[%[[I:arg[0-9]+]]]
// CHECK-NEXT: %[[V:.+]] = affine.if #{{.+}}(%[[I]]) -> f64 {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]]]
// CHECK-NEXT: affine.yield %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] - 1]
// CHECK-NEXT: affine.yield %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[V]], %arg2[%[[I]]]

// -----

// The other buffer cannot be the one loaded from: the load still joins the
// conditional, ahead of the store.

module {
  func.func @store_to_distinct_buffer(%m: memref<8xf64> {llvm.noalias}, %s: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}) {
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %im1 = arith.subi %i, %c1 : index
      %cond = arith.cmpi sge, %i, %c3 : index
      %idx = arith.select %cond, %i, %im1 : index
      affine.store %c7, %s[%i] : memref<8xf64>
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @store_to_distinct_buffer(
// CHECK: {{^ *}}%[[V:.+]] = affine.if #{{.+}}(%[[I:arg[0-9]+]]) -> f64 {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]]]
// CHECK-NEXT: affine.yield %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] - 1]
// CHECK-NEXT: affine.yield %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %{{.+}}, %arg1[%[[I]]]
// CHECK-NEXT: affine.store %[[V]], %arg2[%[[I]]]

// -----

// A call may write to the buffer.

module {
  func.func private @clobber()
  func.func @call_between(%m: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}) {
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    affine.for %i = 1 to 5 {
      %im1 = arith.subi %i, %c1 : index
      %cond = arith.cmpi sge, %i, %c3 : index
      %idx = arith.select %cond, %i, %im1 : index
      func.call @clobber() : () -> ()
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @call_between(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK-NEXT: call @clobber()
// CHECK-NEXT: %[[V:.+]] = affine.if #{{.+}}(%[[I]]) -> f64 {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]]]
// CHECK-NEXT: affine.yield %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] - 1]
// CHECK-NEXT: affine.yield %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[I]]]

// -----

// The store is under a condition of its own.

module {
  func.func @guarded_store_between(%m: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}, %g: i1) {
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %im1 = arith.subi %i, %c1 : index
      %cond = arith.cmpi sge, %i, %c3 : index
      %idx = arith.select %cond, %i, %im1 : index
      scf.if %g {
        affine.store %c7, %m[%i] : memref<8xf64>
      }
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @guarded_store_between(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK-NEXT: scf.if %arg2 {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: }
// CHECK-NEXT: %[[V:.+]] = affine.if #{{.+}}(%[[I]]) -> f64 {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]]]
// CHECK-NEXT: affine.yield %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] - 1]
// CHECK-NEXT: affine.yield %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[V]], %arg1[%[[I]]]

// -----

// The conditional's result is first used ahead of the store, by an operation
// that can go into the copy with the load. The copy still has to go behind
// the store.

module {
  func.func @first_use_before_store(%m: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}, %p: i1, %k: index) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %im1 = arith.subi %i, %c1 : index
      %r = scf.if %p -> (index) {
        scf.yield %i : index
      } else {
        scf.yield %im1 : index
      }
      %idx = arith.addi %r, %k : index
      affine.store %c7, %m[%i] : memref<8xf64>
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @first_use_before_store(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: %[[R:.+]]:2 = scf.if %arg2 -> (index, f64) {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]] + symbol(%arg3)]
// CHECK-NEXT: scf.yield %[[I]], %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] + symbol(%arg3) - 1]
// CHECK-NEXT: scf.yield %{{.+}}, %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[R]]#1, %arg1[%[[I]]]

// -----

// Nothing between the first use of the conditional's result and the load may
// write to the buffer: the copy goes at that use, as before, which here is
// ahead of the loop the load is in.

module {
  func.func @first_use_outside_loop(%m: memref<8xf64> {llvm.noalias}, %k: memref<1xindex>, %out: memref<8xf64>, %p: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    affine.for %i = 1 to 5 {
      %im1 = arith.subi %i, %c1 : index
      %r = scf.if %p -> (index) {
        scf.yield %i : index
      } else {
        scf.yield %im1 : index
      }
      %kv = affine.load %k[0] : memref<1xindex>
      %idx = arith.addi %r, %kv : index
      scf.for %j = %c0 to %c4 step %c1 {
        %v = memref.load %m[%idx] : memref<8xf64>
        memref.store %v, %out[%i] : memref<8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @first_use_outside_loop(
// CHECK: affine.load %arg1[0]
// CHECK-NEXT: %[[R:.+]]:2 = scf.if %arg3 -> (index, f64) {
// CHECK-NEXT: arith.addi
// CHECK-NEXT: %[[T:.+]] = memref.load %arg0[
// CHECK-NEXT: scf.yield %{{.+}}, %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: arith.addi
// CHECK-NEXT: %[[E:.+]] = memref.load %arg0[
// CHECK-NEXT: scf.yield %{{.+}}, %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.for %{{.+}} = 0 to 4 {
// CHECK-NEXT: affine.store %[[R]]#1, %arg2[

// -----

// The same, with a store to the buffer in the loop: the copy goes into the
// loop, right before the load.

module {
  func.func @first_use_outside_loop_that_stores(%m: memref<8xf64>, %p: i1, %k: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %im1 = arith.subi %i, %c1 : index
      %r = scf.if %p -> (index) {
        scf.yield %i : index
      } else {
        scf.yield %im1 : index
      }
      %idx = arith.addi %r, %k : index
      scf.for %j = %c0 to %c4 step %c1 {
        %v = memref.load %m[%idx] : memref<8xf64>
        %w = arith.addf %v, %c7 : f64
        memref.store %w, %m[%j] : memref<8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @first_use_outside_loop_that_stores(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK-NEXT: arith.subi
// CHECK-NEXT: affine.for %[[J:.+]] = 0 to 4 {
// CHECK-NEXT: %[[R:.+]]:2 = scf.if %arg1 -> (index, f64) {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]] + symbol(%arg2)]
// CHECK-NEXT: scf.yield %[[I]], %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] + symbol(%arg2) - 1]
// CHECK-NEXT: scf.yield %{{.+}}, %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: %[[W:.+]] = arith.addf %[[R]]#1,
// CHECK-NEXT: affine.store %[[W]], %arg0[%[[J]]]

// -----

// What the branches yield is computed inside them, so that the copy behind the
// store holds the branches' operations as well as their yields.

module {
  func.func @yields_inside_branches(%m: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}, %p: i1) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %idx = scf.if %p -> (index) {
        scf.yield %i : index
      } else {
        %im1 = arith.subi %i, %c1 : index
        scf.yield %im1 : index
      }
      affine.store %c7, %m[%i] : memref<8xf64>
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @yields_inside_branches(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: %[[R:.+]]:2 = scf.if %arg2 -> (index, f64) {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]]]
// CHECK-NEXT: scf.yield %[[I]], %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: arith.subi
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] - 1]
// CHECK-NEXT: scf.yield %{{.+}}, %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[R]]#1, %arg1[%[[I]]]

// -----

// The same, with the conditional's result first used by an addition.

module {
  func.func @yields_inside_branches_then_added(%m: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}, %p: i1, %k: index) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %r = scf.if %p -> (index) {
        scf.yield %i : index
      } else {
        %im1 = arith.subi %i, %c1 : index
        scf.yield %im1 : index
      }
      %idx = arith.addi %r, %k : index
      affine.store %c7, %m[%i] : memref<8xf64>
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @yields_inside_branches_then_added(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: %[[R:.+]]:2 = scf.if %arg2 -> (index, f64) {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]] + symbol(%arg3)]
// CHECK-NEXT: scf.yield %[[I]], %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: arith.subi
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[%[[I]] + symbol(%arg3) - 1]
// CHECK-NEXT: scf.yield %{{.+}}, %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[R]]#1, %arg1[%[[I]]]

// -----

// The branches load what they yield, which a copy cannot do a second time:
// the load stays as it is.

module {
  func.func @branches_load_what_they_yield(%m: memref<8xf64>, %k: memref<8xindex> {llvm.noalias}, %out: memref<8xf64> {llvm.noalias}, %p: i1) {
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %idx = scf.if %p -> (index) {
        %a = affine.load %k[%i] : memref<8xindex>
        scf.yield %a : index
      } else {
        %b = affine.load %k[%i - 1] : memref<8xindex>
        scf.yield %b : index
      }
      affine.store %c7, %m[%i] : memref<8xf64>
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @branches_load_what_they_yield(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK-NEXT: %[[IDX:.+]] = scf.if %arg3 -> (index) {
// CHECK: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: %[[V:.+]] = memref.load %arg0[%[[IDX]]]
// CHECK-NEXT: affine.store %[[V]], %arg2[%[[I]]]

// -----

// The conditional chooses the buffer, and the store is to one of the two.

module {
  func.func @buffer_from_conditional(%a: memref<8xf64>, %b: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}, %p: i1) {
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %buf = scf.if %p -> (memref<8xf64>) {
        scf.yield %a : memref<8xf64>
      } else {
        scf.yield %b : memref<8xf64>
      }
      affine.store %c7, %a[%i] : memref<8xf64>
      %ii = arith.muli %i, %i : index
      %v = memref.load %buf[%ii] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @buffer_from_conditional(
// CHECK: affine.for %[[I:.+]] = 1 to 5 {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: %[[II:.+]] = arith.muli %[[I]], %[[I]]
// CHECK-NEXT: %[[R:.+]]:2 = scf.if %arg3 -> (memref<8xf64>, f64) {
// CHECK-NEXT: %[[T:.+]] = memref.load %arg0[%[[II]]]
// CHECK-NEXT: scf.yield %arg0, %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = memref.load %arg1[%[[II]]]
// CHECK-NEXT: scf.yield %arg1, %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[R]]#1, %arg2[%[[I]]]

// -----

// A barrier stands for what the other threads wrote ahead of it: thread i
// reads the element that thread 3 - i stores.

module {
  func.func @barrier_between(%m: memref<8xf64>, %out: memref<8xf64> {llvm.noalias}, %p: i1) {
    %c3 = arith.constant 3 : index
    %c7 = arith.constant 7.0 : f64
    affine.parallel (%i) = (0) to (4) {
      affine.store %c7, %m[%i] : memref<8xf64>
      %other = arith.subi %c3, %i : index
      %idx = scf.if %p -> (index) {
        scf.yield %i : index
      } else {
        scf.yield %other : index
      }
      "enzymexla.barrier"(%i) : (index) -> ()
      %v = memref.load %m[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @barrier_between(
// CHECK: affine.parallel (%[[I:.+]]) = (0) to (4) {
// CHECK-NEXT: affine.store %{{.+}}, %arg0[%[[I]]]
// CHECK-NEXT: arith.subi
// CHECK-NEXT: "enzymexla.barrier"(%[[I]])
// CHECK-NEXT: %[[R:.+]]:2 = scf.if %arg2 -> (index, f64) {
// CHECK-NEXT: %[[T:.+]] = affine.load %arg0[%[[I]]]
// CHECK-NEXT: scf.yield %[[I]], %[[T]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[E:.+]] = affine.load %arg0[-%[[I]] + 3]
// CHECK-NEXT: scf.yield %{{.+}}, %[[E]]
// CHECK-NEXT: }
// CHECK-NEXT: affine.store %[[R]]#1, %arg1[%[[I]]]
