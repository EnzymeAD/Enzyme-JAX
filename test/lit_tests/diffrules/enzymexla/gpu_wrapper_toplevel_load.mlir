// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme=dataflow --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math | FileCheck %s

// A value loaded at the top level of the gpu_wrapper and needed by the reverse
// kernel is cached through a device buffer: the load stays in the forward
// kernel, which stores the value, and the reverse kernel loads it back.

func.func private @toplevel_load(%ptr: !llvm.ptr, %sptr: !llvm.ptr) {
  %c1 = arith.constant 1 : index
  %c120 = arith.constant 120 : index
  %code = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c120, %c1, %c1) ({
    %smem = "enzymexla.pointer2memref"(%sptr) : (!llvm.ptr) -> memref<?xf32>
    %s = affine.load %smem[0] : memref<?xf32>
    affine.parallel (%iv) = (0) to (120) {
      %mem = "enzymexla.pointer2memref"(%ptr) : (!llvm.ptr) -> memref<?xf32>
      %val = affine.load %mem[%iv] : memref<?xf32>
      %prod = arith.mulf %val, %s : f32
      affine.store %prod, %mem[%iv] : memref<?xf32>
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

func.func @dtoplevel_load(%ptr: !llvm.ptr, %dptr: !llvm.ptr, %sptr: !llvm.ptr, %dsptr: !llvm.ptr) {
  enzyme.autodiff @toplevel_load(%ptr, %dptr, %sptr, %dsptr) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
    ret_activity = []
  }> : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
  return
}

// CHECK-LABEL:   func.func private @diffetoplevel_load(
// CHECK-SAME:      %[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: !llvm.ptr, %[[ARG2:.*]]: !llvm.ptr, %[[ARG3:.*]]: !llvm.ptr) {
// CHECK:           %[[SCALAR_CACHE:.*]] = gpu.alloc  () : memref<f32, 1>
// CHECK:           %[[VAL_CACHE:.*]] = gpu.alloc  () : memref<120xf32, 1>
// CHECK:           "enzymexla.gpu_wrapper"
// CHECK:             %[[SMEM:.*]] = "enzymexla.pointer2memref"(%[[ARG2]]) : (!llvm.ptr) -> memref<?xf32>
// CHECK:             %[[S:.*]] = affine.load %[[SMEM]][0] : memref<?xf32>
// CHECK:             memref.store %[[S]], %[[SCALAR_CACHE]][] : memref<f32, 1>
// CHECK:             affine.parallel
// CHECK:               %[[V:.*]] = affine.load
// CHECK:               memref.store %[[V]], %[[VAL_CACHE]]
// CHECK:               arith.mulf %[[V]], %[[S]] : f32
// CHECK:           "enzymexla.gpu_wrapper"
// CHECK:             %[[S_REV:.*]] = memref.load %[[SCALAR_CACHE]][] : memref<f32, 1>
// CHECK:             affine.parallel
// CHECK:               arith.mulf %{{.*}}, %[[S_REV]] fastmath<fast> : f32
// CHECK:           gpu.dealloc  %[[VAL_CACHE]] : memref<120xf32, 1>
// CHECK:           gpu.dealloc  %[[SCALAR_CACHE]] : memref<f32, 1>
// CHECK:           return
