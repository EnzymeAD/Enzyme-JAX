// RUN: enzymexlamlir-opt %s --gpu-polyhedral-opt="block-size-x=16 block-size-y=1" | FileCheck %s

// Commutative atomic read-modify-writes of the same kind need no order between
// them: the scatter of a stencil adjoint is still parallel.

#prev = affine_map<(d0) -> (d0 - 1)>
#next = affine_map<(d0) -> (d0 + 1)>
module {
  func.func @adjoint(%x: memref<64xf32>, %d: memref<64xf32>) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
      affine.for %i = 1 to 63 {
        %v = affine.load %x[%i] : memref<64xf32>
        %a = enzyme.affine_atomic_rmw addf %v, %d, (#prev) [%i] monotonic : (f32, memref<64xf32>) -> f32
        %b = enzyme.affine_atomic_rmw addf %v, %d, (#next) [%i] monotonic : (f32, memref<64xf32>) -> f32
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index
    return
  }

  func.func @assign(%x: memref<64xf32>, %d: memref<64xf32>) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
      affine.for %i = 1 to 63 {
        %v = affine.load %x[%i] : memref<64xf32>
        %a = enzyme.affine_atomic_rmw assign %v, %d, (#prev) [%i] monotonic : (f32, memref<64xf32>) -> f32
        %b = enzyme.affine_atomic_rmw assign %v, %d, (#next) [%i] monotonic : (f32, memref<64xf32>) -> f32
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index
    return
  }
}

// CHECK-LABEL: func.func @adjoint
// CHECK: affine.parallel
// CHECK: affine.parallel
// CHECK: enzyme.affine_atomic_rmw addf
// CHECK: enzyme.affine_atomic_rmw addf
// CHECK: } {gpu.par.block}
// CHECK: } {gpu.par.grid}

// CHECK-LABEL: func.func @assign
// CHECK-NOT: gpu.par
// CHECK: affine.for
// CHECK: enzyme.affine_atomic_rmw assign
// CHECK: enzyme.affine_atomic_rmw assign
// CHECK-NOT: gpu.par
// CHECK: return
