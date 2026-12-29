// RUN: enzymexlamlir-opt --polygeist-mem2reg --split-input-file %s | FileCheck %s

// A lane's copy of a by-value capture, stored whole and read back at an index
// that depends on the lane: the members read become an allocation of their own,
// and the members never read (the pointer among them) are dropped.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @lane(%cap: !llvm.ptr, %out: memref<2x2xf64>) {
    %one = arith.constant 1 : i64
    %v = "enzymexla.pointer2memref"(%cap) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>>
    %agg = affine.load %v[0] : memref<?x!llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>>
    affine.parallel (%qx) = (0) to (2) {
      %copy = llvm.alloca %one x !llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)> : (i64) -> !llvm.ptr
      %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>>
      affine.store %agg, %w[0] : memref<?x!llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>>
      %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
      %b0 = affine.load %d[%qx * 2 + 2] : memref<?xf64>
      %b1 = affine.load %d[%qx * 2 + 3] : memref<?xf64>
      affine.store %b0, %out[%qx, 0] : memref<2x2xf64>
      affine.store %b1, %out[%qx, 1] : memref<2x2xf64>
    }
    return
  }
}

// CHECK-LABEL:   func.func @lane(
// CHECK-SAME:                    %[[ARG0:[a-z0-9]+]]: !llvm.ptr,
// CHECK-SAME:                    %[[ARG1:[a-z0-9]+]]: memref<2x2xf64>) {
// CHECK:           %[[CONSTANT_0:.*]] = arith.constant 1 : i64
// CHECK:           %[[POINTER2MEMREF_0:.*]] = "enzymexla.pointer2memref"(%[[ARG0]]) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>>
// CHECK:           %[[LOAD_0:.*]] = affine.load %[[POINTER2MEMREF_0]][0] : memref<?x!llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>>
// CHECK:           affine.parallel (%[[VAL_0:.*]]) = (0) to (2) {
// CHECK:             %[[ALLOCA_0:.*]] = memref.alloca() : memref<4xf64>
// CHECK:             %[[EXTRACTVALUE_0:.*]] = llvm.extractvalue %[[LOAD_0]][2, 0, 0] : !llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>
// CHECK:             affine.store %[[EXTRACTVALUE_0]], %[[ALLOCA_0]][0] : memref<4xf64>
// CHECK:             %[[EXTRACTVALUE_1:.*]] = llvm.extractvalue %[[LOAD_0]][2, 0, 1] : !llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>
// CHECK:             affine.store %[[EXTRACTVALUE_1]], %[[ALLOCA_0]][1] : memref<4xf64>
// CHECK:             %[[EXTRACTVALUE_2:.*]] = llvm.extractvalue %[[LOAD_0]][2, 1, 0] : !llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>
// CHECK:             affine.store %[[EXTRACTVALUE_2]], %[[ALLOCA_0]][2] : memref<4xf64>
// CHECK:             %[[EXTRACTVALUE_3:.*]] = llvm.extractvalue %[[LOAD_0]][2, 1, 1] : !llvm.struct<(i32, ptr, array<2 x array<2 x f64>>)>
// CHECK:             affine.store %[[EXTRACTVALUE_3]], %[[ALLOCA_0]][3] : memref<4xf64>
// CHECK:             %[[LOAD_1:.*]] = affine.load %[[ALLOCA_0]][%[[VAL_0]] * 2] : memref<4xf64>
// CHECK:             %[[LOAD_2:.*]] = affine.load %[[ALLOCA_0]][%[[VAL_0]] * 2 + 1] : memref<4xf64>
// CHECK:             affine.store %[[LOAD_1]], %[[ARG1]][%[[VAL_0]], 0] : memref<2x2xf64>
// CHECK:             affine.store %[[LOAD_2]], %[[ARG1]][%[[VAL_0]], 1] : memref<2x2xf64>
// CHECK:           }
// CHECK:           return
// CHECK:         }

// -----

// The same before loops are affine: an scf.for, and memref accesses at an
// index computed in arith.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @scf(%cap: !llvm.ptr, %out: memref<2xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %one = arith.constant 1 : i64
    %v = "enzymexla.pointer2memref"(%cap) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    %agg = memref.load %v[%c0] : memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    %copy = llvm.alloca %one x !llvm.struct<(i32, ptr, array<2 x f64>)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.for %k = %c0 to %c2 step %c1 {
      %i = arith.addi %k, %c2 : index
      %x = memref.load %d[%i] : memref<?xf64>
      memref.store %x, %out[%k] : memref<2xf64>
    }
    return
  }
}

// CHECK-LABEL:   func.func @scf(
// CHECK-SAME:                   %[[ARG0:[a-z0-9]+]]: !llvm.ptr,
// CHECK-SAME:                   %[[ARG1:[a-z0-9]+]]: memref<2xf64>) {
// CHECK:           %[[CONSTANT_0:.*]] = arith.constant 0 : index
// CHECK:           %[[CONSTANT_1:.*]] = arith.constant 1 : index
// CHECK:           %[[CONSTANT_2:.*]] = arith.constant 2 : index
// CHECK:           %[[CONSTANT_3:.*]] = arith.constant 1 : i64
// CHECK:           %[[POINTER2MEMREF_0:.*]] = "enzymexla.pointer2memref"(%[[ARG0]]) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
// CHECK:           %[[LOAD_0:.*]] = memref.load %[[POINTER2MEMREF_0]][%[[CONSTANT_0]]] : memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
// CHECK:           %[[ALLOCA_0:.*]] = memref.alloca() : memref<2xf64>
// CHECK:           %[[EXTRACTVALUE_0:.*]] = llvm.extractvalue %[[LOAD_0]][2, 0] : !llvm.struct<(i32, ptr, array<2 x f64>)>
// CHECK:           affine.store %[[EXTRACTVALUE_0]], %[[ALLOCA_0]][0] : memref<2xf64>
// CHECK:           %[[EXTRACTVALUE_1:.*]] = llvm.extractvalue %[[LOAD_0]][2, 1] : !llvm.struct<(i32, ptr, array<2 x f64>)>
// CHECK:           affine.store %[[EXTRACTVALUE_1]], %[[ALLOCA_0]][1] : memref<2xf64>
// CHECK:           scf.for %[[VAL_0:.*]] = %[[CONSTANT_0]] to %[[CONSTANT_2]] step %[[CONSTANT_1]] {
// CHECK:             %[[ADDI_0:.*]] = arith.addi %[[VAL_0]], %[[CONSTANT_2]] : index
// CHECK:             %[[CONSTANT_4:.*]] = arith.constant 2 : index
// CHECK:             %[[SUBI_0:.*]] = arith.subi %[[ADDI_0]], %[[CONSTANT_4]] : index
// CHECK:             %[[LOAD_1:.*]] = memref.load %[[ALLOCA_0]][%[[SUBI_0]]] : memref<2xf64>
// CHECK:             memref.store %[[LOAD_1]], %[[ARG1]][%[[VAL_0]]] : memref<2xf64>
// CHECK:           }
// CHECK:           return
// CHECK:         }

// -----

// A capture built member by member, one member copied in from memory it does
// not own, and loaded whole only for the members read: each read member is
// answered by what was stored or copied into it.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @copied(%mat: !llvm.ptr, %a: f64, %p: !llvm.ptr, %out: memref<3xf64>) {
    %one = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %cap = llvm.alloca %one x !llvm.struct<(f64, ptr, struct<(f64, f64)>)> : (i64) -> !llvm.ptr
    %f = "enzymexla.pointer2memref"(%cap) : (!llvm.ptr) -> memref<?xf64>
    affine.store %a, %f[0] : memref<?xf64>
    %q = "enzymexla.pointer2memref"(%cap) : (!llvm.ptr) -> memref<?x!llvm.ptr>
    affine.store %p, %q[1] : memref<?x!llvm.ptr>
    %m = llvm.getelementptr %cap[16] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%m, %mat, %c16) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v = "enzymexla.pointer2memref"(%cap) : (!llvm.ptr) -> memref<?x!llvm.struct<(f64, ptr, struct<(f64, f64)>)>>
    %agg = affine.load %v[0] : memref<?x!llvm.struct<(f64, ptr, struct<(f64, f64)>)>>
    %x = llvm.extractvalue %agg[0] : !llvm.struct<(f64, ptr, struct<(f64, f64)>)>
    %y = llvm.extractvalue %agg[2, 0] : !llvm.struct<(f64, ptr, struct<(f64, f64)>)>
    %z = llvm.extractvalue %agg[2, 1] : !llvm.struct<(f64, ptr, struct<(f64, f64)>)>
    affine.store %x, %out[0] : memref<3xf64>
    affine.store %y, %out[1] : memref<3xf64>
    affine.store %z, %out[2] : memref<3xf64>
    return
  }
}

// CHECK-LABEL: func.func @copied(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: !llvm.ptr, %[[V1:[^ ,:)]+]]: f64, %[[V2:[^ ,:)]+]]: !llvm.ptr, %[[V3:[^ ,:)]+]]: memref<3xf64>) {
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = arith.constant 1 : i64
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = arith.constant 16 : i64
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = llvm.load %[[V0]] <alignment = 1> : !llvm.ptr -> f64
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = llvm.getelementptr %[[V0]][8] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = llvm.load %[[V7]] <alignment = 1> : !llvm.ptr -> f64
// CHECK-NEXT: affine.store %[[V1]], %[[V3]][0] : memref<3xf64>
// CHECK-NEXT: affine.store %[[V6]], %[[V3]][1] : memref<3xf64>
// CHECK-NEXT: affine.store %[[V8]], %[[V3]][2] : memref<3xf64>
// CHECK-NEXT: return
// CHECK-NEXT: }

// -----

// A pointer to the copy escapes: nothing is known of what reads it, so it
// stays whole.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  llvm.func @use(!llvm.ptr)
  func.func @escapes(%agg: !llvm.struct<(i32, ptr, array<2 x f64>)>, %out: memref<2xf64>) {
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.struct<(i32, ptr, array<2 x f64>)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    affine.store %agg, %w[0] : memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    llvm.call @use(%copy) : (!llvm.ptr) -> ()
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    affine.for %k = 0 to 2 {
      %x = affine.load %d[%k + 2] : memref<?xf64>
      affine.store %x, %out[%k] : memref<2xf64>
    }
    return
  }
}

// CHECK-LABEL:   func.func @escapes(
// CHECK-SAME:                       %[[ARG0:[a-z0-9]+]]: !llvm.struct<(i32, ptr, array<2 x f64>)>,
// CHECK-SAME:                       %[[ARG1:[a-z0-9]+]]: memref<2xf64>) {
// CHECK:           %[[CONSTANT_0:.*]] = arith.constant 1 : i64
// CHECK:           %[[ALLOCA_0:.*]] = llvm.alloca %[[CONSTANT_0]] x !llvm.struct<(i32, ptr, array<2 x f64>)> : (i64) -> !llvm.ptr
// CHECK:           %[[POINTER2MEMREF_0:.*]] = "enzymexla.pointer2memref"(%[[ALLOCA_0]]) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
// CHECK:           affine.store %[[ARG0]], %[[POINTER2MEMREF_0]][0] : memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
// CHECK:           llvm.call @use(%[[ALLOCA_0]]) : (!llvm.ptr) -> ()
// CHECK:           %[[POINTER2MEMREF_1:.*]] = "enzymexla.pointer2memref"(%[[ALLOCA_0]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK:           affine.for %[[VAL_0:.*]] = 0 to 2 {
// CHECK:             %[[LOAD_0:.*]] = affine.load %[[POINTER2MEMREF_1]][%[[VAL_0]] + 2] : memref<?xf64>
// CHECK:             affine.store %[[LOAD_0]], %[[ARG1]][%[[VAL_0]]] : memref<2xf64>
// CHECK:           }
// CHECK:           return
// CHECK:         }

// -----

// A temporary stored whole, written a member at a time, and copied out: the
// copy reads its runs, which go where the copy put them, and the temporary
// goes.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @copy_out(%init: !llvm.struct<(array<8 x i8>, f64, array<3 x f64>)>, %x: f64, %dst: !llvm.ptr) {
    %one = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %t = llvm.alloca %one x !llvm.struct<(array<8 x i8>, f64, array<3 x f64>)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%t) : (!llvm.ptr) -> memref<?x!llvm.struct<(array<8 x i8>, f64, array<3 x f64>)>>
    affine.store %init, %w[0] : memref<?x!llvm.struct<(array<8 x i8>, f64, array<3 x f64>)>>
    %d = "enzymexla.pointer2memref"(%t) : (!llvm.ptr) -> memref<?xf64>
    affine.store %x, %d[2] : memref<?xf64>
    affine.store %x, %d[3] : memref<?xf64>
    affine.store %x, %d[4] : memref<?xf64>
    %r = llvm.getelementptr %t[16] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%dst, %r, %c24) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
}

// CHECK-LABEL: func.func @copy_out(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: !llvm.struct<(array<8 x i8>, f64, array<3 x f64>)>, %[[V1:[^ ,:)]+]]: f64, %[[V2:[^ ,:)]+]]: !llvm.ptr) {
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = arith.constant 1 : i64
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = arith.constant 24 : i64
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = llvm.extractvalue %[[V0]][2, 0] : !llvm.struct<(array<8 x i8>, f64, array<3 x f64>)>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = llvm.extractvalue %[[V0]][2, 1] : !llvm.struct<(array<8 x i8>, f64, array<3 x f64>)>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = llvm.extractvalue %[[V0]][2, 2] : !llvm.struct<(array<8 x i8>, f64, array<3 x f64>)>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = "enzymexla.pointer2memref"(%[[V2]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK-NEXT: affine.store %[[V1]], %[[V8]][0] : memref<?xf64>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = llvm.getelementptr %[[V2]][8] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = "enzymexla.pointer2memref"(%[[V9]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK-NEXT: affine.store %[[V1]], %[[V10]][0] : memref<?xf64>
// CHECK-NEXT: %[[V11:[^ ,:)]+]] = llvm.getelementptr %[[V2]][16] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: %[[V12:[^ ,:)]+]] = "enzymexla.pointer2memref"(%[[V11]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK-NEXT: affine.store %[[V1]], %[[V12]][0] : memref<?xf64>
// CHECK-NEXT: return
// CHECK-NEXT: }

// -----

// A temporary stored whole, its two i128 members then written behind an
// 8-aligned pointer, and those copied out through one: the stores in the
// copy's place are of that run, and keep the 8 bytes the copy promised of its
// pointer rather than claim the integer's ABI alignment of 16.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i128 = dense<128> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @copy_out_wide(%init: !llvm.struct<(ptr, i128, i128)>, %x: i128, %dst: !llvm.ptr) {
    %one = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %t = llvm.alloca %one x !llvm.struct<(ptr, i128, i128)> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%t) : (!llvm.ptr) -> memref<?x!llvm.struct<(ptr, i128, i128)>>
    affine.store %init, %w[0] : memref<?x!llvm.struct<(ptr, i128, i128)>>
    %d = "enzymexla.pointer2memref"(%t) : (!llvm.ptr) -> memref<?xi128>
    affine.store %x, %d[1] {alignment = 8 : i64} : memref<?xi128>
    affine.store %x, %d[2] {alignment = 8 : i64} : memref<?xi128>
    %r = llvm.getelementptr %t[16] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%dst, %r, %c32) <{arg_attrs = [{llvm.align = 8 : i64}, {llvm.align = 8 : i64}, {}], isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
}

// CHECK-LABEL: func.func @copy_out_wide(%arg0: !llvm.struct<(ptr, i128, i128)>, %arg1: i128, %arg2: !llvm.ptr) {
// CHECK-NEXT:   %c1_i64 = arith.constant 1 : i64
// CHECK-NEXT:   %c32_i64 = arith.constant 32 : i64
// CHECK-NEXT:   %0 = llvm.extractvalue %arg0[1] : !llvm.struct<(ptr, i128, i128)> 
// CHECK-NEXT:   %1 = llvm.extractvalue %arg0[2] : !llvm.struct<(ptr, i128, i128)> 
// CHECK-NEXT:   %2 = "enzymexla.pointer2memref"(%arg2) : (!llvm.ptr) -> memref<?xi128>
// CHECK-NEXT:   affine.store %arg1, %2[0] {alignment = 8 : i64} : memref<?xi128>
// CHECK-NEXT:   %3 = llvm.getelementptr %arg2[16] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT:   %4 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr) -> memref<?xi128>
// CHECK-NEXT:   affine.store %arg1, %4[0] {alignment = 8 : i64} : memref<?xi128>
// CHECK-NEXT:   return
// CHECK-NEXT: }

// -----

// An scf.for with a step: its last index is the last one that the steps reach,
// which is within the allocation though the upper bound less one is not.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @strided(%agg: !llvm.struct<(ptr, array<3 x f64>)>, %out: memref<5xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c5 = arith.constant 5 : index
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.struct<(ptr, array<3 x f64>)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(ptr, array<3 x f64>)>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.struct<(ptr, array<3 x f64>)>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.for %k = %c1 to %c5 step %c2 {
      %x = memref.load %d[%k] : memref<?xf64>
      memref.store %x, %out[%k] : memref<5xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @strided(
// CHECK-NOT:     llvm.alloca
// CHECK:         %[[ALLOCA:.+]] = memref.alloca() : memref<3xf64>
// CHECK:         scf.for %[[K:[^ ]+]] = %{{.+}} to %{{.+}} step %{{.+}} {
// CHECK-NEXT:      %[[C1:.+]] = arith.constant 1 : index
// CHECK-NEXT:      %[[I:.+]] = arith.subi %[[K]], %[[C1]] : index
// CHECK-NEXT:      %{{.+}} = memref.load %[[ALLOCA]][%[[I]]] : memref<3xf64>

// -----

// A 32-bit induction variable extended with zeros: not negative, it is the
// value that is extended.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @zero_extended(%agg: !llvm.struct<(i32, ptr, array<2 x f64>)>, %out: memref<4xf64>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %k0 = arith.constant 0 : i32
    %k1 = arith.constant 1 : i32
    %k2 = arith.constant 2 : i32
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.struct<(i32, ptr, array<2 x f64>)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.for %k = %k0 to %k2 step %k1 : i32 {
      %e = arith.extui %k : i32 to i64
      %i = arith.index_cast %e : i64 to index
      %j = arith.addi %i, %c2 : index
      %x = memref.load %d[%j] : memref<?xf64>
      memref.store %x, %out[%j] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @zero_extended(
// CHECK-NOT:     llvm.alloca
// CHECK:         %[[ALLOCA:.+]] = memref.alloca() : memref<2xf64>
// CHECK:           %[[E:.+]] = arith.extui %{{.+}} : i32 to i64
// CHECK-NEXT:      %[[I:.+]] = arith.index_cast %[[E]] : i64 to index
// CHECK-NEXT:      %[[J:.+]] = arith.addi %[[I]], %{{.+}} : index
// CHECK-NEXT:      %[[C2:.+]] = arith.constant 2 : index
// CHECK-NEXT:      %[[R:.+]] = arith.subi %[[J]], %[[C2]] : index
// CHECK-NEXT:      %{{.+}} = memref.load %[[ALLOCA]][%[[R]]] : memref<2xf64>

// -----

// An index that a zero extension makes of a value that may be negative is not
// that value: k - 1 is -1 and 0 in 8 bits, 255 and 0 as an index, and the
// accesses are at 258 and 3, not at 2 and 3. The allocation stays whole.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @zero_extended_negative(%agg: !llvm.array<300 x f64>, %out: memref<2xf64>) {
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %k0 = arith.constant 0 : i8
    %k1 = arith.constant 1 : i8
    %k2 = arith.constant 2 : i8
    %km1 = arith.constant -1 : i8
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.array<300 x f64> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.array<300 x f64>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.array<300 x f64>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.for %k = %k0 to %k2 step %k1 : i8 {
      %a = arith.addi %k, %km1 : i8
      %b = arith.index_castui %a : i8 to index
      %i = arith.addi %b, %c3 : index
      %x = memref.load %d[%i] : memref<?xf64>
      %ki = arith.index_cast %k : i8 to index
      memref.store %x, %out[%ki] : memref<2xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @zero_extended_negative(
// CHECK-NOT:     memref.alloca
// CHECK:         %[[COPY:.+]] = llvm.alloca %{{.+}} x !llvm.array<300 x f64>
// CHECK:         %[[D:.+]] = "enzymexla.pointer2memref"(%[[COPY]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK:           %[[B:.+]] = arith.index_castui %{{.+}} : i8 to index
// CHECK-NEXT:      %[[I:.+]] = arith.addi %[[B]], %{{.+}} : index
// CHECK-NEXT:      %{{.+}} = memref.load %[[D]][%[[I]]] : memref<?xf64>

// -----

// A remainder by a constant is below it: the index is 2 or 3.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @remainder(%agg: !llvm.struct<(i32, ptr, array<2 x f64>)>, %out: memref<8xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.struct<(i32, ptr, array<2 x f64>)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.struct<(i32, ptr, array<2 x f64>)>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.for %k = %c0 to %c8 step %c1 {
      %m = arith.remui %k, %c2 : index
      %j = arith.addi %m, %c2 : index
      %x = memref.load %d[%j] : memref<?xf64>
      memref.store %x, %out[%k] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @remainder(
// CHECK-NOT:     llvm.alloca
// CHECK:         %[[ALLOCA:.+]] = memref.alloca() : memref<2xf64>
// CHECK:           %[[M:.+]] = arith.remui %{{.+}}, %{{.+}} : index
// CHECK-NEXT:      %[[J:.+]] = arith.addi %[[M]], %{{.+}} : index
// CHECK-NEXT:      %[[C2:.+]] = arith.constant 2 : index
// CHECK-NEXT:      %[[R:.+]] = arith.subi %[[J]], %[[C2]] : index
// CHECK-NEXT:      %{{.+}} = memref.load %[[ALLOCA]][%[[R]]] : memref<2xf64>

// -----

// The induction variable of an scf.parallel is within its bounds.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @parallel(%agg: !llvm.struct<(ptr, array<2 x f64>)>, %out: memref<3xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.struct<(ptr, array<2 x f64>)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(ptr, array<2 x f64>)>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.struct<(ptr, array<2 x f64>)>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.parallel (%k) = (%c1) to (%c3) step (%c1) {
      %x = memref.load %d[%k] : memref<?xf64>
      memref.store %x, %out[%k] : memref<3xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @parallel(
// CHECK-NOT:     llvm.alloca
// CHECK:         %[[ALLOCA:.+]] = memref.alloca() : memref<2xf64>
// CHECK:         scf.parallel (%[[K:[^ ]+]]) = (%{{.+}}) to (%{{.+}}) step (%{{.+}}) {
// CHECK-NEXT:      %[[C1:.+]] = arith.constant 1 : index
// CHECK-NEXT:      %[[I:.+]] = arith.subi %[[K]], %[[C1]] : index
// CHECK-NEXT:      %{{.+}} = memref.load %[[ALLOCA]][%[[I]]] : memref<2xf64>

// -----

// A value that an scf.for carries is not its induction variable: the bounds of
// the loop say nothing of it, and the allocation stays whole.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @carried_index(%agg: !llvm.struct<(array<2 x f64>, ptr)>, %out: memref<2xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.struct<(array<2 x f64>, ptr)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(array<2 x f64>, ptr)>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.struct<(array<2 x f64>, ptr)>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    %last = scf.for %k = %c0 to %c2 step %c1 iter_args(%j = %c1) -> (index) {
      %x = memref.load %d[%j] : memref<?xf64>
      memref.store %x, %out[%k] : memref<2xf64>
      %next = arith.subi %j, %k : index
      scf.yield %next : index
    }
    return
  }
}

// CHECK-LABEL: func.func @carried_index(
// CHECK-NOT:     memref.alloca
// CHECK:         %[[COPY:.+]] = llvm.alloca
// CHECK:         %[[D:.+]] = "enzymexla.pointer2memref"(%[[COPY]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         scf.for %{{.+}} iter_args(%[[J:[^ ]+]] = %{{.+}}) -> (index) {
// CHECK-NEXT:      %{{.+}} = memref.load %[[D]][%[[J]]] : memref<?xf64>

// -----

// A loop that compares unsigned runs past an upper bound that is negative: with
// n = -1 the inner loop takes k from 1 to the largest index, not to 3, and
// k / 2^60 goes from 0 to 15, not only 0. The allocation stays whole.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @unsigned_bound(%agg: !llvm.array<16 x f64>, %out: memref<16xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cm1 = arith.constant -1 : index
    %c5 = arith.constant 5 : index
    %c2p60 = arith.constant 1152921504606846976 : i64
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.array<16 x f64> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.array<16 x f64>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.array<16 x f64>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.for %n = %cm1 to %c5 step %c1 {
      scf.for unsigned %k = %c1 to %n step %c1 {
        %k64 = arith.index_cast %k : index to i64
        %q = arith.divui %k64, %c2p60 : i64
        %i = arith.index_cast %q : i64 to index
        %x = memref.load %d[%i] : memref<?xf64>
        memref.store %x, %out[%i] : memref<16xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @unsigned_bound(
// CHECK-NOT:     memref.alloca
// CHECK:         %[[COPY:.+]] = llvm.alloca
// CHECK:         %[[D:.+]] = "enzymexla.pointer2memref"(%[[COPY]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK:             %[[Q:.+]] = arith.divui %{{.+}}, %{{.+}} : i64
// CHECK-NEXT:        %[[I:.+]] = arith.index_cast %[[Q]] : i64 to index
// CHECK-NEXT:        %{{.+}} = memref.load %[[D]][%[[I]]] : memref<?xf64>

// -----

// The same of an scf.parallel that compares unsigned.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @unsigned_parallel_bound(%agg: !llvm.array<16 x f64>, %out: memref<16xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cm1 = arith.constant -1 : index
    %c5 = arith.constant 5 : index
    %c2p60 = arith.constant 1152921504606846976 : i64
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.array<16 x f64> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.array<16 x f64>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.array<16 x f64>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.for %n = %cm1 to %c5 step %c1 {
      scf.parallel unsigned (%k) = (%c1) to (%n) step (%c1) {
        %k64 = arith.index_cast %k : index to i64
        %q = arith.divui %k64, %c2p60 : i64
        %i = arith.index_cast %q : i64 to index
        %x = memref.load %d[%i] : memref<?xf64>
        memref.store %x, %out[%i] : memref<16xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @unsigned_parallel_bound(
// CHECK-NOT:     memref.alloca
// CHECK:         %[[COPY:.+]] = llvm.alloca
// CHECK:         %[[D:.+]] = "enzymexla.pointer2memref"(%[[COPY]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK:             %[[Q:.+]] = arith.divui %{{.+}}, %{{.+}} : i64
// CHECK-NEXT:        %[[I:.+]] = arith.index_cast %[[Q]] : i64 to index
// CHECK-NEXT:        %{{.+}} = memref.load %[[D]][%[[I]]] : memref<?xf64>

// -----

// A step that is zero without being a constant: nothing is said of the loop.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @zero_step(%agg: !llvm.struct<(ptr, array<2 x f64>)>, %out: memref<3xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %one = arith.constant 1 : i64
    %zero = arith.subi %c1, %c1 : index
    %copy = llvm.alloca %one x !llvm.struct<(ptr, array<2 x f64>)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(ptr, array<2 x f64>)>>
    memref.store %agg, %w[%c0] : memref<?x!llvm.struct<(ptr, array<2 x f64>)>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    scf.for %k = %c1 to %c3 step %zero {
      %x = memref.load %d[%k] : memref<?xf64>
      memref.store %x, %out[%k] : memref<3xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @zero_step(
// CHECK-NOT:     memref.alloca
// CHECK:         %[[COPY:.+]] = llvm.alloca
// CHECK:         %[[D:.+]] = "enzymexla.pointer2memref"(%[[COPY]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         scf.for %[[K:[^ ]+]] = %{{.+}} to %{{.+}} step %{{.+}} {
// CHECK-NEXT:      %{{.+}} = memref.load %[[D]][%[[K]]] : memref<?xf64>

// -----

// An index whose terms cancel: (k + 1) * 2 - k * 2 is 2 whatever k is.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, f64 = dense<64> : vector<2xi64>>} {
  func.func @cancelling(%agg: !llvm.struct<(ptr, ptr, f64, ptr)>, %out: memref<2xf64>) {
    %one = arith.constant 1 : i64
    %copy = llvm.alloca %one x !llvm.struct<(ptr, ptr, f64, ptr)> : (i64) -> !llvm.ptr
    %w = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?x!llvm.struct<(ptr, ptr, f64, ptr)>>
    affine.store %agg, %w[0] : memref<?x!llvm.struct<(ptr, ptr, f64, ptr)>>
    %d = "enzymexla.pointer2memref"(%copy) : (!llvm.ptr) -> memref<?xf64>
    affine.for %k = 0 to 2 {
      %x = affine.load %d[(%k + 1) * 2 - %k * 2] : memref<?xf64>
      affine.store %x, %out[%k] : memref<2xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @cancelling(
// CHECK-NOT:     llvm.alloca
// CHECK:         %[[ALLOCA:.+]] = memref.alloca() : memref<1xf64>
// CHECK:           %{{.+}} = affine.load %[[ALLOCA]][(%[[K:.+]] + 1) * 2 - %[[K]] * 2 - 2] : memref<1xf64>
