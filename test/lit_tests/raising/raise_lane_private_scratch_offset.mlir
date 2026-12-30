// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file | FileCheck %s

// A buffer allocated inside a batched loop has one copy per iteration (see
// raise_lane_private_scratch.mlir). The copies are laid out from the first
// iteration on, so an iteration's copy is at the distance of the induction
// variable from its lower bound, not at the induction variable: the loop here
// starts at 1, its five copies are at 0 to 4, and the buffer does not have to
// be padded for the copy of iteration 5.

func.func @from_one(%out: memref<8xf64>, %m: memref<8xf64>) {
  affine.parallel (%i) = (1) to (6) {
    %t = memref.alloca() : memref<1xf64>
    %a = affine.load %m[%i + 1] : memref<8xf64>
    affine.store %a, %t[0] : memref<1xf64>
    %b = affine.load %t[0] : memref<1xf64>
    affine.store %b, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @from_one_raised(
// CHECK-NOT: stablehlo.pad
// CHECK: %[[A:.+]] = stablehlo.slice %arg1 [2:7]
// CHECK: %[[Z:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[AB:.+]] = stablehlo.broadcast_in_dim %[[A]], dims = [0]
// CHECK: %[[T:.+]] = stablehlo.dynamic_update_slice %{{.+}}, %[[AB]], %[[Z]],
// CHECK: %[[B:.+]] = stablehlo.reshape %[[T]]
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[B]],

// -----

// With a step of 2 the three copies are that far apart, at 0, 2 and 4.

func.func @step_two(%out: memref<8xf64>, %m: memref<8xf64>) {
  affine.parallel (%i) = (1) to (6) step (2) {
    %t = memref.alloca() : memref<1xf64>
    %a = affine.load %m[%i + 1] : memref<8xf64>
    affine.store %a, %t[0] : memref<1xf64>
    %b = affine.load %t[0] : memref<1xf64>
    affine.store %b, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @step_two_raised(
// CHECK: stablehlo.constant dense<0.000000e+00> : tensor<5x1xf64>
// CHECK: %[[T:.+]] = "stablehlo.scatter"(
// CHECK: stablehlo.slice %[[T]] [0:5:2, 0:1]

// -----

// An access at an index that is not affine is raised to a gather or a scatter
// whose indices start with the copy's: the induction variable less 1.

func.func @not_affine(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c2 = arith.constant 2 : index
  affine.parallel (%i) = (1) to (6) {
    %t = memref.alloca() : memref<2xf64>
    %sq = arith.muli %i, %i : index
    %x = arith.remui %sq, %c2 : index
    %a = affine.load %m[%i + 1] : memref<8xf64>
    memref.store %a, %t[%x] : memref<2xf64>
    %b = memref.load %t[%x] : memref<2xf64>
    affine.store %b, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @not_affine_raised(
// CHECK: %[[I:.+]] = stablehlo.multiply
// CHECK: %[[M:.+]] = stablehlo.constant dense<-1> : tensor<i64>
// CHECK: %[[MB:.+]] = stablehlo.broadcast_in_dim %[[M]]
// CHECK: %[[P:.+]] = stablehlo.add %[[I]], %[[MB]]
// CHECK: %[[PR:.+]] = stablehlo.reshape %[[P]]
// CHECK: %[[S:.+]] = stablehlo.concatenate %[[PR]],
// CHECK: %[[T:.+]] = "stablehlo.scatter"(%{{.+}}, %[[S]],
// CHECK: %[[N:.+]] = stablehlo.constant dense<-1> : tensor<i64>
// CHECK: %[[NB:.+]] = stablehlo.broadcast_in_dim %[[N]]
// CHECK: %[[Q:.+]] = stablehlo.add %[[I]], %[[NB]]
// CHECK: %[[QR:.+]] = stablehlo.reshape %[[Q]]
// CHECK: %[[G:.+]] = stablehlo.concatenate %[[QR]],
// CHECK: "stablehlo.gather"(%[[T]], %[[G]])

// -----

// A load at a clamped index takes a view of the buffer along each of its
// dimensions; along that of the copies, every second one.

func.func @clamped(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  affine.parallel (%i) = (1) to (6) step (2) {
    %t = memref.alloca() : memref<2xf64>
    %a = affine.load %m[%i + 1] : memref<8xf64>
    affine.store %a, %t[0] : memref<2xf64>
    affine.store %a, %t[1] : memref<2xf64>
    %lo = arith.maxsi %i, %c0 : index
    %x = arith.minsi %lo, %c1 : index
    %b = memref.load %t[%x] : memref<2xf64>
    affine.store %b, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @clamped_raised(
// CHECK: stablehlo.slice %{{.+}} [0:5:2, 1:2]
