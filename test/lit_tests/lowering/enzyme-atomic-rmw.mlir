// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm=backend=cuda | FileCheck %s

func.func @atomic_rmw(%idx: index, %x: f32, %mem: memref<?xf32>) {
  enzyme.atomic_rmw addf %x, %mem[%idx] monotonic <{alignment = 4 : i64}> : (f32, memref<?xf32>) -> f32
  return
}

// CHECK-LABEL:   llvm.func @atomic_rmw(
// CHECK-SAME:      %[[ARG0:.*]]: i64,
// CHECK-SAME:      %[[ARG1:.*]]: f32,
// CHECK-SAME:      %[[ARG2:.*]]: !llvm.ptr) {
// CHECK:           %[[GETELEMENTPTR_0:.*]] = llvm.getelementptr %[[ARG2]]{{\[}}%[[ARG0]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK:           %[[ATOMICRMW_0:.*]] = llvm.atomicrmw ignore_denormal_mode fadd %[[GETELEMENTPTR_0]], %[[ARG1]] monotonic <alignment = 4> : !llvm.ptr, f32
// CHECK:           llvm.return
// CHECK:         }

// A scalar shadow in global memory, which every thread accumulates into.
func.func @atomic_rmw_scalar_global(%x: f32, %mem: memref<f32, 1>) {
  enzyme.atomic_rmw addf %x, %mem[] monotonic : (f32, memref<f32, 1>) -> f32
  return
}

// CHECK-LABEL:   llvm.func @atomic_rmw_scalar_global(
// CHECK-SAME:      %[[ARG0:.*]]: f32,
// CHECK-SAME:      %[[ARG1:.*]]: !llvm.ptr<1>) {
// CHECK:           llvm.atomicrmw ignore_denormal_mode fadd %{{.*}}, %[[ARG0]] monotonic : !llvm.ptr<1>, f32

// Only the floating-point accumulation is told to ignore denormals.
func.func @atomic_rmw_int(%idx: index, %x: i32, %mem: memref<?xi32>) {
  enzyme.atomic_rmw addi %x, %mem[%idx] monotonic : (i32, memref<?xi32>) -> i32
  return
}

// CHECK-LABEL:   llvm.func @atomic_rmw_int(
// CHECK:           llvm.atomicrmw add %{{.*}}, %{{.*}} monotonic : !llvm.ptr, i32
