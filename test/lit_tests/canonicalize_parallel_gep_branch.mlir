// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(canonicalize-parallel)" --split-input-file | FileCheck %s

// A gep chosen by a branch runs once, over a branch of what the arms
// disagree on: one operand (the base), or the leading constant index a gep
// keeps in an attribute rather than in its operands. Chains then collapse
// to a single branch over a scalar offset.

#set = affine_set<()[s0] : (s0 >= 1)>
module {
  // arms yield geps that differ only in the base
  func.func private @diff_base(%b1: !llvm.ptr<3>, %b2: !llvm.ptr<3>, %i: i64, %s: index) -> !llvm.ptr<3> {
    %r = affine.if #set()[%s] -> !llvm.ptr<3> {
      %g = llvm.getelementptr inbounds|nuw %b2[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
      affine.yield %g : !llvm.ptr<3>
    } else {
      %g = llvm.getelementptr inbounds|nuw %b1[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
      affine.yield %g : !llvm.ptr<3>
    }
    return %r : !llvm.ptr<3>
  }
  // arms yield geps off one base that differ only in a constant index
  func.func private @diff_const(%b: !llvm.ptr<3>, %s: index) -> !llvm.ptr<3> {
    %r = affine.if #set()[%s] -> !llvm.ptr<3> {
      %g = llvm.getelementptr inbounds|nuw %b[576] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
      affine.yield %g : !llvm.ptr<3>
    } else {
      %g = llvm.getelementptr inbounds|nuw %b[288] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
      affine.yield %g : !llvm.ptr<3>
    }
    return %r : !llvm.ptr<3>
  }
  // the chained case: gep-of-gep, both levels multiplexed
  func.func private @chained(%b: !llvm.ptr<3>, %i: i64, %s: index) -> memref<?xf64> {
    %p1 = llvm.getelementptr inbounds|nuw %b[288] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
    %p2 = llvm.getelementptr inbounds|nuw %b[576] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
    %r = affine.if #set()[%s] -> memref<?xf64> {
      %g = llvm.getelementptr inbounds|nuw %p2[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
      %v = "enzymexla.pointer2memref"(%g) : (!llvm.ptr<3>) -> memref<?xf64>
      affine.yield %v : memref<?xf64>
    } else {
      %g = llvm.getelementptr inbounds|nuw %p1[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
      %v = "enzymexla.pointer2memref"(%g) : (!llvm.ptr<3>) -> memref<?xf64>
      affine.yield %v : memref<?xf64>
    }
    return %r : memref<?xf64>
  }
}

// CHECK: func.func private @diff_base(%arg0: !llvm.ptr<3>, %arg1: !llvm.ptr<3>, %arg2: i64, %arg3: index) -> !llvm.ptr<3> {
// CHECK-NEXT: %0 = affine.if #set()[%arg3] -> !llvm.ptr<3> {
// CHECK-NEXT: affine.yield %arg1 : !llvm.ptr<3>
// CHECK-NEXT: } else {
// CHECK-NEXT: affine.yield %arg0 : !llvm.ptr<3>
// CHECK-NEXT: }
// CHECK-NEXT: %1 = llvm.getelementptr inbounds|nuw %0[%arg2] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
// CHECK-NEXT: return %1 : !llvm.ptr<3>
// CHECK-NEXT: }

// CHECK: func.func private @diff_const(%arg0: !llvm.ptr<3>, %arg1: index) -> !llvm.ptr<3> {
// CHECK-NEXT: %c288_i64 = arith.constant 288 : i64
// CHECK-NEXT: %c576_i64 = arith.constant 576 : i64
// CHECK-NEXT: %0 = affine.if #set()[%arg1] -> i64 {
// CHECK-NEXT: affine.yield %c576_i64 : i64
// CHECK-NEXT: } else {
// CHECK-NEXT: affine.yield %c288_i64 : i64
// CHECK-NEXT: }
// CHECK-NEXT: %1 = llvm.getelementptr inbounds|nuw %arg0[%0] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
// CHECK-NEXT: return %1 : !llvm.ptr<3>
// CHECK-NEXT: }

// CHECK: func.func private @chained(%arg0: !llvm.ptr<3>, %arg1: i64, %arg2: index) -> memref<?xf64> {
// CHECK-NEXT: %c288_i64 = arith.constant 288 : i64
// CHECK-NEXT: %c576_i64 = arith.constant 576 : i64
// CHECK-NEXT: %0 = affine.if #set()[%arg2] -> i64 {
// CHECK-NEXT: affine.yield %c576_i64 : i64
// CHECK-NEXT: } else {
// CHECK-NEXT: affine.yield %c288_i64 : i64
// CHECK-NEXT: }
// CHECK-NEXT: %1 = llvm.getelementptr inbounds|nuw %arg0[%0] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
// CHECK-NEXT: %2 = llvm.getelementptr inbounds|nuw %1[%arg1] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
// CHECK-NEXT: %3 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<3>) -> memref<?xf64>
// CHECK-NEXT: return %3 : memref<?xf64>
// CHECK-NEXT: }

// -----



// A select is an if whose arms only yield: the same two matches apply.

module {
  // select of geps differing only in the base
  func.func private @sel_base(%b1: !llvm.ptr<3>, %b2: !llvm.ptr<3>, %i: i64, %c: i1) -> !llvm.ptr<3> {
    %g1 = llvm.getelementptr inbounds|nuw %b1[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
    %g2 = llvm.getelementptr inbounds|nuw %b2[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
    %r = arith.select %c, %g1, %g2 : !llvm.ptr<3>
    return %r : !llvm.ptr<3>
  }
  // select of geps off one base differing in a constant index
  func.func private @sel_const(%b: !llvm.ptr<3>, %c: i1) -> !llvm.ptr<3> {
    %g1 = llvm.getelementptr inbounds|nuw %b[288] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
    %g2 = llvm.getelementptr inbounds|nuw %b[576] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
    %r = arith.select %c, %g1, %g2 : !llvm.ptr<3>
    return %r : !llvm.ptr<3>
  }
  // chained through a select
  func.func private @sel_chain(%b: !llvm.ptr<3>, %i: i64, %c: i1) -> memref<?xf64> {
    %p1 = llvm.getelementptr inbounds|nuw %b[288] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
    %p2 = llvm.getelementptr inbounds|nuw %b[576] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
    %g1 = llvm.getelementptr inbounds|nuw %p1[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
    %g2 = llvm.getelementptr inbounds|nuw %p2[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
    %v1 = "enzymexla.pointer2memref"(%g1) : (!llvm.ptr<3>) -> memref<?xf64>
    %v2 = "enzymexla.pointer2memref"(%g2) : (!llvm.ptr<3>) -> memref<?xf64>
    %r = arith.select %c, %v1, %v2 : memref<?xf64>
    return %r : memref<?xf64>
  }
}

// CHECK: func.func private @sel_base(%arg0: !llvm.ptr<3>, %arg1: !llvm.ptr<3>, %arg2: i64, %arg3: i1) -> !llvm.ptr<3> {
// CHECK-NEXT: %0 = arith.select %arg3, %arg0, %arg1 : !llvm.ptr<3>
// CHECK-NEXT: %1 = llvm.getelementptr inbounds|nuw %0[%arg2] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
// CHECK-NEXT: return %1 : !llvm.ptr<3>
// CHECK-NEXT: }

// CHECK: func.func private @sel_const(%arg0: !llvm.ptr<3>, %arg1: i1) -> !llvm.ptr<3> {
// CHECK-NEXT: %c288_i64 = arith.constant 288 : i64
// CHECK-NEXT: %c576_i64 = arith.constant 576 : i64
// CHECK-NEXT: %0 = arith.select %arg1, %c288_i64, %c576_i64 : i64
// CHECK-NEXT: %1 = llvm.getelementptr inbounds|nuw %arg0[%0] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
// CHECK-NEXT: return %1 : !llvm.ptr<3>
// CHECK-NEXT: }

// CHECK: func.func private @sel_chain(%arg0: !llvm.ptr<3>, %arg1: i64, %arg2: i1) -> memref<?xf64> {
// CHECK-NEXT: %c288_i64 = arith.constant 288 : i64
// CHECK-NEXT: %c576_i64 = arith.constant 576 : i64
// CHECK-NEXT: %0 = arith.select %arg2, %c288_i64, %c576_i64 : i64
// CHECK-NEXT: %1 = llvm.getelementptr inbounds|nuw %arg0[%0] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
// CHECK-NEXT: %2 = llvm.getelementptr inbounds|nuw %1[%arg1] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<8 x i8>
// CHECK-NEXT: %3 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<3>) -> memref<?xf64>
// CHECK-NEXT: return %3 : memref<?xf64>
// CHECK-NEXT: }

// -----

// The arms need not agree on the no-wrap flags or on the element type: the
// rebuilt gep keeps only the guarantees both made, and element types that
// disagree share no index scale, so the choice becomes a byte offset.

#set = affine_set<()[s0] : (s0 >= 1)>
module {
  // the real shape: same base, different element types AND different nowrap flags
  func.func private @mixed_elem_and_flags(%b: !llvm.ptr<3>, %i: i64, %j: i64, %s: index) -> !llvm.ptr<3> {
    %g1 = llvm.getelementptr inbounds %b[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, !llvm.array<288 x i8>
    %g2 = llvm.getelementptr inbounds|nuw %b[%j] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    %r = affine.if #set()[%s] -> !llvm.ptr<3> {
      affine.yield %g1 : !llvm.ptr<3>
    } else {
      affine.yield %g2 : !llvm.ptr<3>
    }
    return %r : !llvm.ptr<3>
  }
  // same element type, differing flags only
  func.func private @flags_only(%b: !llvm.ptr<3>, %i: i64, %j: i64, %s: index) -> !llvm.ptr<3> {
    %g1 = llvm.getelementptr inbounds %b[%i] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f64
    %g2 = llvm.getelementptr inbounds|nuw %b[%j] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f64
    %r = affine.if #set()[%s] -> !llvm.ptr<3> {
      affine.yield %g1 : !llvm.ptr<3>
    } else {
      affine.yield %g2 : !llvm.ptr<3>
    }
    return %r : !llvm.ptr<3>
  }
}

// CHECK:  func.func private @mixed_elem_and_flags(%[[f1:.+]]: !llvm.ptr<3>, %[[f2:.+]]: i64, %[[f3:.+]]: i64, %[[f4:.+]]: index) -> !llvm.ptr<3> {
// CHECK-NEXT:  %[[f5:.+]] = arith.constant 288 : i64
// CHECK-NEXT:  %[[f6:.+]] = affine.if #set()[%[[f4]]] -> i64 {
// CHECK-NEXT:  %[[f7:.+]] = arith.muli %[[f2]], %[[f5]] : i64
// CHECK-NEXT:  affine.yield %[[f7]] : i64
// CHECK-NEXT:  } else {
// CHECK-NEXT:  affine.yield %[[f3]] : i64
// CHECK-NEXT:  }
// CHECK-NEXT:  %[[f8:.+]] = llvm.getelementptr inbounds %[[f1]][%[[f6]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
// CHECK-NEXT:  return %[[f8]] : !llvm.ptr<3>
// CHECK-NEXT:  }

// CHECK:  func.func private @flags_only(%[[f1:.+]]: !llvm.ptr<3>, %[[f2:.+]]: i64, %[[f3:.+]]: i64, %[[f4:.+]]: index) -> !llvm.ptr<3> {
// CHECK-NEXT:  %[[f5:.+]] = affine.if #set()[%[[f4]]] -> i64 {
// CHECK-NEXT:  affine.yield %[[f2]] : i64
// CHECK-NEXT:  } else {
// CHECK-NEXT:  affine.yield %[[f3]] : i64
// CHECK-NEXT:  }
// CHECK-NEXT:  %[[f6:.+]] = llvm.getelementptr inbounds %[[f1]][%[[f5]]] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f64
// CHECK-NEXT:  return %[[f6]] : !llvm.ptr<3>
// CHECK-NEXT:  }

// -----

// A C++ vtable slot is a constant gep carrying inrange, which LLVM IR permits
// only on constant geps. Choosing between two classes' vtables makes the gep's
// base a select (or a branch result), no longer a constant, so the merged gep
// drops inrange.

module {
  llvm.mlir.global external constant @vtA() : !llvm.struct<(array<4 x ptr>)>
  llvm.mlir.global external constant @vtB() : !llvm.struct<(array<4 x ptr>)>
  func.func private @sel_vtable(%c: i1) -> !llvm.ptr {
    %a = llvm.mlir.addressof @vtA : !llvm.ptr
    %b = llvm.mlir.addressof @vtB : !llvm.ptr
    %o = llvm.mlir.constant(16 : i64) : i64
    %ga = llvm.getelementptr inbounds|nuw inrange <i64, -16, 16> %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %gb = llvm.getelementptr inbounds|nuw inrange <i64, -16, 16> %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = arith.select %c, %ga, %gb : !llvm.ptr
    return %r : !llvm.ptr
  }
  func.func private @if_vtable(%s: index) -> !llvm.ptr {
    %o = llvm.mlir.constant(16 : i64) : i64
    %r = affine.if affine_set<()[s0] : (s0 >= 1)>()[%s] -> !llvm.ptr {
      %a = llvm.mlir.addressof @vtA : !llvm.ptr
      %ga = llvm.getelementptr inbounds|nuw inrange <i64, -16, 16> %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      affine.yield %ga : !llvm.ptr
    } else {
      %b = llvm.mlir.addressof @vtB : !llvm.ptr
      %gb = llvm.getelementptr inbounds|nuw inrange <i64, -16, 16> %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      affine.yield %gb : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
}

// CHECK: func.func private @sel_vtable(%arg0: i1) -> !llvm.ptr {
// CHECK-NEXT: %0 = llvm.mlir.addressof @vtA : !llvm.ptr
// CHECK-NEXT: %1 = llvm.mlir.addressof @vtB : !llvm.ptr
// CHECK-NEXT: %2 = arith.select %arg0, %0, %1 : !llvm.ptr
// CHECK-NEXT: %3 = llvm.getelementptr inbounds|nuw %2[16] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: return %3 : !llvm.ptr
// CHECK-NEXT: }
// CHECK: func.func private @if_vtable(%arg0: index) -> !llvm.ptr {
// CHECK-NEXT: %0 = llvm.mlir.addressof @vtB : !llvm.ptr
// CHECK-NEXT: %1 = llvm.mlir.addressof @vtA : !llvm.ptr
// CHECK-NEXT: %2 = affine.if #set()[%arg0] -> !llvm.ptr {
// CHECK-NEXT: affine.yield %1 : !llvm.ptr
// CHECK-NEXT: } else {
// CHECK-NEXT: affine.yield %0 : !llvm.ptr
// CHECK-NEXT: }
// CHECK-NEXT: %3 = llvm.getelementptr inbounds|nuw %2[16] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: return %3 : !llvm.ptr
// CHECK-NEXT: }

// -----

// Multi-hop single-index GEP chains with mixed element types collapse into a
// single GEP over the largest element type whose byte size divides all steps.

!elem48 = !llvm.struct<(f64, f64, f64, f64, f64, f64)>
module {
  func.func private @sel_multihop(%b: !llvm.ptr, %i: i64, %c: i1) -> !llvm.ptr {
    %g1 = llvm.getelementptr inbounds %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !elem48
    %g2 = llvm.getelementptr inbounds %g1[-48] : (!llvm.ptr) -> !llvm.ptr, i8
    %r = arith.select %c, %g2, %b : !llvm.ptr
    return %r : !llvm.ptr
  }
  func.func private @if_multihop(%b: !llvm.ptr, %i: i64, %c: i1) -> !llvm.ptr {
    %r = scf.if %c -> (!llvm.ptr) {
      %g1 = llvm.getelementptr inbounds %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !elem48
      %g2 = llvm.getelementptr inbounds %g1[-48] : (!llvm.ptr) -> !llvm.ptr, i8
      scf.yield %g2 : !llvm.ptr
    } else {
      scf.yield %b : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
}

// CHECK-LABEL: func.func private @sel_multihop(
// CHECK-SAME: %[[B:.+]]: !llvm.ptr, %[[I:.+]]: i64, %[[C:.+]]: i1) -> !llvm.ptr {
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : i64
// CHECK-DAG: %[[CM1:.+]] = arith.constant -1 : i64
// CHECK: %[[PREV:.+]] = arith.addi %[[I]], %[[CM1]] : i64
// CHECK-NEXT: %[[IDX:.+]] = arith.select %[[C]], %[[PREV]], %[[C0]] : i64
// CHECK-NEXT: %[[GEP:.+]] = llvm.getelementptr inbounds %[[B]][%[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f64, f64, f64, f64, f64, f64)>
// CHECK-NEXT: return %[[GEP]] : !llvm.ptr
// CHECK-NEXT: }

// CHECK-LABEL: func.func private @if_multihop(
// CHECK-SAME: %[[B:.+]]: !llvm.ptr, %[[I:.+]]: i64, %[[C:.+]]: i1) -> !llvm.ptr {
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : i64
// CHECK-DAG: %[[CM1:.+]] = arith.constant -1 : i64
// CHECK: %[[IDX:.+]] = scf.if %[[C]] -> (i64) {
// CHECK-NEXT: %[[PREV:.+]] = arith.addi %[[I]], %[[CM1]] : i64
// CHECK-NEXT: scf.yield %[[PREV]] : i64
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[C0]] : i64
// CHECK-NEXT: }
// CHECK-NEXT: %[[GEP:.+]] = llvm.getelementptr inbounds %[[B]][%[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f64, f64, f64, f64, f64, f64)>
// CHECK-NEXT: return %[[GEP]] : !llvm.ptr
// CHECK-NEXT: }

// -----

// Multi-hop wrap flag handling: standalone `nusw` must be stripped (not
// preserved by `nusw & inbounds`), and `nuw` is stripped while `inbounds` is
// preserved when all hops carry `inbounds`.

module {
  func.func private @sel_multihop_nusw_dropped(%b: !llvm.ptr, %i: i64, %c: i1) -> !llvm.ptr {
    %g1 = llvm.getelementptr nusw %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g2 = llvm.getelementptr nusw %g1[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %r = arith.select %c, %g2, %b : !llvm.ptr
    return %r : !llvm.ptr
  }
  func.func private @sel_multihop_inbounds_nuw(%b: !llvm.ptr, %i: i64, %c: i1) -> !llvm.ptr {
    %g1 = llvm.getelementptr inbounds|nuw %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g2 = llvm.getelementptr inbounds|nuw %g1[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %r = arith.select %c, %g2, %b : !llvm.ptr
    return %r : !llvm.ptr
  }
  // Heterogeneous dynamic index widths (i32 and i64) normalize to pointer
  // index width (i64) via arith.extsi.
  func.func private @sel_mixed_dynamic_widths(%b: !llvm.ptr, %i32: i32, %i64: i64, %c: i1) -> !llvm.ptr {
    %g1 = llvm.getelementptr inbounds %b[%i32] : (!llvm.ptr, i32) -> !llvm.ptr, f64
    %g2 = llvm.getelementptr inbounds %b[%i64] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %r = arith.select %c, %g1, %g2 : !llvm.ptr
    return %r : !llvm.ptr
  }
}

// CHECK-LABEL: func.func private @sel_multihop_nusw_dropped(
// CHECK-SAME: %[[B:.+]]: !llvm.ptr, %[[I:.+]]: i64, %[[C:.+]]: i1) -> !llvm.ptr {
// CHECK: %[[IDX:.+]] = arith.select %[[C]], %{{.+}}, %{{.+}} : i64
// CHECK-NEXT: %[[GEP:.+]] = llvm.getelementptr %[[B]][%[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NEXT: return %[[GEP]] : !llvm.ptr
// CHECK-NEXT: }

// CHECK-LABEL: func.func private @sel_multihop_inbounds_nuw(
// CHECK-SAME: %[[B:.+]]: !llvm.ptr, %[[I:.+]]: i64, %[[C:.+]]: i1) -> !llvm.ptr {
// CHECK: %[[IDX:.+]] = arith.select %[[C]], %{{.+}}, %{{.+}} : i64
// CHECK-NEXT: %[[GEP:.+]] = llvm.getelementptr inbounds %[[B]][%[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NEXT: return %[[GEP]] : !llvm.ptr
// CHECK-NEXT: }

// CHECK-LABEL: func.func private @sel_mixed_dynamic_widths(
// CHECK-SAME: %[[B:.+]]: !llvm.ptr, %[[I32:.+]]: i32, %[[I64:.+]]: i64, %[[C:.+]]: i1) -> !llvm.ptr {
// CHECK: %[[EXT:.+]] = arith.extsi %[[I32]] : i32 to i64
// CHECK-NEXT: %[[IDX:.+]] = arith.select %[[C]], %[[EXT]], %[[I64]] : i64
// CHECK-NEXT: %[[GEP:.+]] = llvm.getelementptr inbounds %[[B]][%[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT: return %[[GEP]] : !llvm.ptr
// CHECK-NEXT: }

// -----

// Heterogeneous dynamic index widths on a 32-bit pointer address space
// normalize via both arith.trunci (i64 -> i32) and arith.extsi (i16 -> i32).
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<1>, dense<[32, 32, 32, 32]> : vector<4xi64>>>} {
  func.func private @sel_mixed_widths_ptr32(%b: !llvm.ptr<1>, %i64: i64, %i16: i16, %c: i1) -> !llvm.ptr<1> {
    %g1 = llvm.getelementptr inbounds %b[%i64] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
    %g2 = llvm.getelementptr inbounds %b[%i16] : (!llvm.ptr<1>, i16) -> !llvm.ptr<1>, f64
    %r = arith.select %c, %g1, %g2 : !llvm.ptr<1>
    return %r : !llvm.ptr<1>
  }
}

// CHECK-LABEL: func.func private @sel_mixed_widths_ptr32(
// CHECK-SAME: %[[B:.+]]: !llvm.ptr<1>, %[[I64:.+]]: i64, %[[I16:.+]]: i16, %[[C:.+]]: i1) -> !llvm.ptr<1> {
// CHECK-DAG: %[[TRUNC:.+]] = arith.trunci %[[I64]] : i64 to i32
// CHECK-DAG: %[[EXT:.+]] = arith.extsi %[[I16]] : i16 to i32
// CHECK: %[[IDX:.+]] = arith.select %[[C]], %[[TRUNC]], %[[EXT]] : i32
// CHECK-NEXT: %[[GEP:.+]] = llvm.getelementptr inbounds %[[B]][%[[IDX]]] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f64
// CHECK-NEXT: return %[[GEP]] : !llvm.ptr<1>
// CHECK-NEXT: }
