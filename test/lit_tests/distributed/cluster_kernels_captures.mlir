// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s

// A value of the body that a member's nested region reads (a reducer's capture)
// is as much a kernel's input, and a dependency between kernels, as a direct
// operand. These cases use the default kernel order.

// capture_from_other_kernel: the reducer captures the dot's result, which the
// dot's kernel computes. The reduce's kernel takes it as an input, the awaited
// reduction of the dot, and the reducer reads the kernel's block argument. A
// capturing reducer is not a known associative kind, so the reduce runs whole
// along the reduced dimension and no reduction collective follows it.
// CHECK-LABEL: module @capture_from_other_kernel
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.dot_general
// CHECK: distributed.Await
// CHECK: distributed.DistributedKernel ({{.*}}, %{{.+}} : tensor<f32>)
// CHECK: ^bb0({{.*}}, %[[CAPTURED:.+]]: tensor<f32>):
// CHECK: stablehlo.reduce
// CHECK: stablehlo.multiply %{{.+}}, %[[CAPTURED]]
// CHECK-NOT: distributed.Collective
// CHECK: }) :
module @capture_from_other_kernel {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<2x2xf32>, %y: tensor<2xf32>, %z: tensor<2xf32>, %init: tensor<f32>) -> tensor<2xf32> {
    %k = stablehlo.dot_general %y, %z, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
    %r = stablehlo.reduce(%x init: %init) across dimensions = [1] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %s = stablehlo.add %a, %b : tensor<f32>
      %t = stablehlo.multiply %s, %k : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }
    return %r : tensor<2xf32>
  }
}

// -----

// capture_in_same_kernel: the negate and the reduce share a kernel, so the
// reducer keeps reading the negate's result inside it: the negate is neither
// an input nor an output of the kernel.
// CHECK-LABEL: module @capture_in_same_kernel
// CHECK: distributed.DistributedKernel (%{{.+}} : tensor<f32>, %{{.+}} : tensor<f32>)
// CHECK-NEXT: -> (tensor<f32>)
// CHECK: %[[NEGATE:.+]] = stablehlo.negate
// CHECK: stablehlo.reduce
// CHECK: stablehlo.multiply %{{.+}}, %[[NEGATE]]
// CHECK: distributed.DistributedYield (%{{[^,]+}} : tensor<f32>)
module @capture_in_same_kernel {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<f32>, %init: tensor<f32>) -> tensor<f32> {
    %s = stablehlo.negate %init : tensor<f32>
    %r = stablehlo.reduce(%x init: %init) across dimensions = [] : (tensor<f32>, tensor<f32>) -> tensor<f32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %u = stablehlo.add %a, %b : tensor<f32>
      %t = stablehlo.multiply %u, %s : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }
    return %r : tensor<f32>
  }
}

// -----

// capture_orders_kernels: the dot, the reduce and the add share their
// shardable axes, and only the reducer's capture orders the dot's reduction
// before the reduce. Counting the capture keeps the dot out of the kernel of
// the reduce and the add; one kernel holding all three would read the dot's
// reduction and feed it.
// CHECK-LABEL: module @capture_orders_kernels
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.dot_general
// CHECK-NOT: stablehlo.reduce
// CHECK: distributed.DistributedYield
// CHECK: distributed.Await
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.reduce
// CHECK: stablehlo.add %{{.+}}, %{{.+}} : tensor<2xf32>
module @capture_orders_kernels {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<2x2xf32>, %y: tensor<2xf32>, %z: tensor<2xf32>, %init: tensor<f32>) -> tensor<2xf32> {
    %k = stablehlo.dot_general %y, %z, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
    %r = stablehlo.reduce(%x init: %init) across dimensions = [1] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %s = stablehlo.add %a, %b : tensor<f32>
      %t = stablehlo.multiply %s, %k : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }
    %w = stablehlo.add %y, %r : tensor<2xf32>
    return %w : tensor<2xf32>
  }
}

// -----

// capture_constant_from_other_kernel: the reducer captures a constant, which
// clusters into its own kernel. The reduce's kernel takes the constant
// kernel's result as an input, replicated, and the reducer reads the kernel's
// block argument.
// CHECK-LABEL: module @capture_constant_from_other_kernel
// CHECK: %[[CONSTANT:.+]] = distributed.DistributedKernel
// CHECK: stablehlo.constant
// CHECK: distributed.DistributedKernel ({{.*}}%[[CONSTANT]] : tensor<f32>)
// CHECK: ^bb0({{.*}}, %[[CAPTURED:.+]]: tensor<f32>):
// CHECK: stablehlo.reduce
// CHECK: stablehlo.multiply %{{.+}}, %[[CAPTURED]]
module @capture_constant_from_other_kernel {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<4x4xf32>, %init: tensor<f32>) -> tensor<4xf32> {
    %s = stablehlo.constant dense<2.0> : tensor<f32>
    %r = stablehlo.reduce(%x init: %init) across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %u = stablehlo.add %a, %b : tensor<f32>
      %t = stablehlo.multiply %u, %s : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }
    return %r : tensor<4xf32>
  }
}

// -----

// capture_result_from_other_kernel: the reducer captures the negate's result,
// which another kernel computes. The reduce's kernel takes it as a replicated
// input, and the reducer reads the kernel's block argument.
// CHECK-LABEL: module @capture_result_from_other_kernel
// CHECK: %[[NEGATED:.+]] = distributed.DistributedKernel
// CHECK: stablehlo.negate
// CHECK: distributed.DistributedKernel ({{.*}}%[[NEGATED]] : tensor<f32>)
// CHECK: ^bb0({{.*}}, %[[CAPTURED:.+]]: tensor<f32>):
// CHECK: stablehlo.reduce
// CHECK: stablehlo.multiply %{{.+}}, %[[CAPTURED]]
module @capture_result_from_other_kernel {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<4x4xf32>, %init: tensor<f32>) -> tensor<4xf32> {
    %s = stablehlo.negate %init : tensor<f32>
    %r = stablehlo.reduce(%x init: %init) across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %u = stablehlo.add %a, %b : tensor<f32>
      %t = stablehlo.multiply %u, %s : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }
    return %r : tensor<4xf32>
  }
}
