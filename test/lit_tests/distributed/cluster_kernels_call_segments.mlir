// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels=kernel-order=source %s | FileCheck %s

// The calls of a body split it into call segments, and ops of two segments
// never share a kernel. Both kernel orders keep each segment's kernels between
// the calls around it.

// The slices of one stacked operand, each read by its own call, share a basis
// but stay in separate kernels. Each kernel and the collective reducing its
// slice come just before the slice's call.
// CHECK-LABEL: module @slices_split_at_calls
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:8]
// CHECK-NOT: stablehlo.slice
// CHECK: distributed.Collective
// CHECK-NOT: stablehlo.slice
// CHECK: distributed.DistributedCall @layer
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.slice %{{.*}} [1:2, 0:8]
// CHECK: distributed.Collective
// CHECK: distributed.DistributedCall @layer
module @slices_split_at_calls {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func private @layer(%h: tensor<8xf32>, %w: tensor<1x8xf32>) -> tensor<8xf32> {
    %r = stablehlo.reshape %w : (tensor<1x8xf32>) -> tensor<8xf32>
    %m = stablehlo.multiply %h, %r : tensor<8xf32>
    return %m : tensor<8xf32>
  }
  func.func @main(%stack: tensor<2x8xf32>, %x: tensor<8xf32>) -> tensor<8xf32> {
    %w0 = stablehlo.slice %stack [0:1, 0:8] : (tensor<2x8xf32>) -> tensor<1x8xf32>
    %h0 = func.call @layer(%x, %w0) : (tensor<8xf32>, tensor<1x8xf32>) -> tensor<8xf32>
    %w1 = stablehlo.slice %stack [1:2, 0:8] : (tensor<2x8xf32>) -> tensor<1x8xf32>
    %h1 = func.call @layer(%h0, %w1) : (tensor<8xf32>, tensor<1x8xf32>) -> tensor<8xf32>
    return %h1 : tensor<8xf32>
  }
}

// -----

// Slices of one stack with no call between them still share a kernel.
// CHECK-LABEL: module @slices_without_call_merge
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:8]
// CHECK-NEXT: stablehlo.slice %{{.*}} [1:2, 0:8]
// CHECK: distributed.DistributedCall @layer
module @slices_without_call_merge {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func private @layer(%h: tensor<8xf32>, %w: tensor<1x8xf32>, %v: tensor<1x8xf32>) -> tensor<8xf32> {
    %r = stablehlo.reshape %w : (tensor<1x8xf32>) -> tensor<8xf32>
    %s = stablehlo.reshape %v : (tensor<1x8xf32>) -> tensor<8xf32>
    %m = stablehlo.multiply %r, %s : tensor<8xf32>
    %a = stablehlo.add %h, %m : tensor<8xf32>
    return %a : tensor<8xf32>
  }
  func.func @main(%stack: tensor<2x8xf32>, %x: tensor<8xf32>) -> tensor<8xf32> {
    %w0 = stablehlo.slice %stack [0:1, 0:8] : (tensor<2x8xf32>) -> tensor<1x8xf32>
    %w1 = stablehlo.slice %stack [1:2, 0:8] : (tensor<2x8xf32>) -> tensor<1x8xf32>
    %h = func.call @layer(%x, %w0, %w1) : (tensor<8xf32>, tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<8xf32>
    return %h : tensor<8xf32>
  }
}

// -----

// A chain that crosses a call without feeding it splits at the call: a kernel
// spanning it would move one of its ops to the other side of the call.
// CHECK-LABEL: module @chain_split_at_call
// CHECK: stablehlo.multiply
// CHECK-NOT: stablehlo.add
// CHECK: distributed.DistributedCall @layer
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.add
module @chain_split_at_call {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func private @layer(%h: tensor<8xf32>) -> tensor<8xf32> {
    %n = stablehlo.negate %h : tensor<8xf32>
    return %n : tensor<8xf32>
  }
  func.func @main(%x: tensor<8xf32>, %y: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
    %m = stablehlo.multiply %x, %x : tensor<8xf32>
    %h = func.call @layer(%y) : (tensor<8xf32>) -> tensor<8xf32>
    %a = stablehlo.add %m, %m : tensor<8xf32>
    return %h, %a : tensor<8xf32>, tensor<8xf32>
  }
}

// -----

// A transpose that reads only a stencil term would be glue in the term's
// kernel, but a call between them keeps it out.
// CHECK-LABEL: module @term_glue_split_at_call
// CHECK: distributed.DistributedKernel
// CHECK: distributed.Term "stencil"
// CHECK-NEXT: distributed.DistributedYield
// CHECK: distributed.DistributedCall @layer
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.transpose
module @term_glue_split_at_call {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func private @layer(%h: tensor<8xf32>) -> tensor<8xf32> {
    %n = stablehlo.negate %h : tensor<8xf32>
    return %n : tensor<8xf32>
  }
  func.func @main(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>, %y: tensor<8xf32>) -> (tensor<8xf32>, tensor<32x64xf32>) {
    %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 1} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
    %h = func.call @layer(%y) : (tensor<8xf32>) -> tensor<8xf32>
    %r = stablehlo.transpose %0, dims = [1, 0] : (tensor<64x32xf32>) -> tensor<32x64xf32>
    return %h, %r : tensor<8xf32>, tensor<32x64xf32>
  }
}
