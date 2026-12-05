// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-annotate-kernel-latency %s | FileCheck %s

// The optimistic estimate prices a kernel whole (RooflineBackend.h): an
// elementwise chain of five ops on 16x16xf32 (1024 bytes) moves its two
// arguments and its result, 3072 bytes, at M = 1 byte/ns, against 1280 flops
// at F = 1000 per ns. The price sits on the last op and the others carry 0.
// CHECK-LABEL: func.func @chain_costs_boundary
// CHECK: stablehlo.add {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK-NEXT: stablehlo.multiply {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK-NEXT: stablehlo.subtract {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK-NEXT: stablehlo.negate {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK-NEXT: stablehlo.exponential {{.*}} {distributed.latency = 3.072000e+03 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "optimistic", flops = 1.0e12, memory_bandwidth = 1.0e9}}
func.func @chain_costs_boundary(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>, %b : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>):
    %0 = stablehlo.add %x, %y : tensor<16x16xf32>
    %1 = stablehlo.multiply %0, %y : tensor<16x16xf32>
    %2 = stablehlo.subtract %1, %x : tensor<16x16xf32>
    %3 = stablehlo.negate %2 : tensor<16x16xf32>
    %4 = stablehlo.exponential %3 : tensor<16x16xf32>
    distributed.DistributedYield (%4 : tensor<16x16xf32>)
  }
  return %r : tensor<16x16xf32>
}

// -----

// The per-op model, the default and named here, prices the same chain op by
// op, every intermediate through memory: 3072 for each binary op and 2048
// for each unary one, 13312 in all against the estimate's 3072.
// CHECK-LABEL: func.func @per_op_model
// CHECK: stablehlo.add {{.*}} {distributed.latency = 3.072000e+03 : f64}
// CHECK-NEXT: stablehlo.multiply {{.*}} {distributed.latency = 3.072000e+03 : f64}
// CHECK-NEXT: stablehlo.subtract {{.*}} {distributed.latency = 3.072000e+03 : f64}
// CHECK-NEXT: stablehlo.negate {{.*}} {distributed.latency = 2.048000e+03 : f64}
// CHECK-NEXT: stablehlo.exponential {{.*}} {distributed.latency = 2.048000e+03 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "per_op", flops = 1.0e12, memory_bandwidth = 1.0e9}}
func.func @per_op_model(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>, %b : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>):
    %0 = stablehlo.add %x, %y : tensor<16x16xf32>
    %1 = stablehlo.multiply %0, %y : tensor<16x16xf32>
    %2 = stablehlo.subtract %1, %x : tensor<16x16xf32>
    %3 = stablehlo.negate %2 : tensor<16x16xf32>
    %4 = stablehlo.exponential %3 : tensor<16x16xf32>
    distributed.DistributedYield (%4 : tensor<16x16xf32>)
  }
  return %r : tensor<16x16xf32>
}

// -----

// launch is charged once per kernel: 1e-6 s adds 1000 ns to the chain's 3072.
// CHECK-LABEL: func.func @launch_charged_once
// CHECK: stablehlo.negate {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK-NEXT: stablehlo.exponential {{.*}} {distributed.latency = 4.072000e+03 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "optimistic", flops = 1.0e12, memory_bandwidth = 1.0e9, launch = 1.0e-6}}
func.func @launch_charged_once(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>, %b : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>):
    %0 = stablehlo.add %x, %y : tensor<16x16xf32>
    %1 = stablehlo.multiply %0, %y : tensor<16x16xf32>
    %2 = stablehlo.subtract %1, %x : tensor<16x16xf32>
    %3 = stablehlo.negate %2 : tensor<16x16xf32>
    %4 = stablehlo.exponential %3 : tensor<16x16xf32>
    distributed.DistributedYield (%4 : tensor<16x16xf32>)
  }
  return %r : tensor<16x16xf32>
}

// -----

// A 50x50 f32 dot_general does 2 * 2500 * 50 = 250000 flops at F = 1 per
// ns, against 3 * 10000 bytes at M = 1000 per ns, so it is flop-bound at
// flops / F.
// CHECK-LABEL: func.func @dot_flop_bound
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 2.500000e+05 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "optimistic", flops = 1.0e9, memory_bandwidth = 1.0e12}}
func.func @dot_flop_bound(%a: tensor<50x50xf32>, %b: tensor<50x50xf32>) -> tensor<50x50xf32> {
  %r = distributed.DistributedKernel (%a : tensor<50x50xf32>, %b : tensor<50x50xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<50x50xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<50x50xf32>, %y: tensor<50x50xf32>):
    %d = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<50x50xf32>, tensor<50x50xf32>) -> tensor<50x50xf32>
    distributed.DistributedYield (%d : tensor<50x50xf32>)
  }
  return %r : tensor<50x50xf32>
}

// -----

// A dot ceiling of 0.5 halves the rate the dot reaches.
// CHECK-LABEL: func.func @dot_ceiling_halves_rate
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 5.000000e+05 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "optimistic", flops = 1.0e9, memory_bandwidth = 1.0e12, ceiling = {dot = 5.0e-01}}}
func.func @dot_ceiling_halves_rate(%a: tensor<50x50xf32>, %b: tensor<50x50xf32>) -> tensor<50x50xf32> {
  %r = distributed.DistributedKernel (%a : tensor<50x50xf32>, %b : tensor<50x50xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<50x50xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<50x50xf32>, %y: tensor<50x50xf32>):
    %d = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<50x50xf32>, tensor<50x50xf32>) -> tensor<50x50xf32>
    distributed.DistributedYield (%d : tensor<50x50xf32>)
  }
  return %r : tensor<50x50xf32>
}

// -----

// A ceiling for a class and element type beats the class's own: dot.f32 =
// 0.25 applies to the f32 dot, and the bf16 dot keeps dot = 0.5.
// CHECK-LABEL: func.func @typed_ceiling_f32
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 1.000000e+06 : f64}
// CHECK-LABEL: func.func @typed_ceiling_not_bf16
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 5.000000e+05 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "optimistic", flops = 1.0e9, memory_bandwidth = 1.0e12, ceiling = {dot = 5.0e-01, dot.f32 = 2.5e-01}}}
func.func @typed_ceiling_f32(%a: tensor<50x50xf32>, %b: tensor<50x50xf32>) -> tensor<50x50xf32> {
  %r = distributed.DistributedKernel (%a : tensor<50x50xf32>, %b : tensor<50x50xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<50x50xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<50x50xf32>, %y: tensor<50x50xf32>):
    %d = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<50x50xf32>, tensor<50x50xf32>) -> tensor<50x50xf32>
    distributed.DistributedYield (%d : tensor<50x50xf32>)
  }
  return %r : tensor<50x50xf32>
}
func.func @typed_ceiling_not_bf16(%a: tensor<50x50xbf16>, %b: tensor<50x50xbf16>) -> tensor<50x50xbf16> {
  %r = distributed.DistributedKernel (%a : tensor<50x50xbf16>, %b : tensor<50x50xbf16>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<50x50xbf16>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<50x50xbf16>, %y: tensor<50x50xbf16>):
    %d = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<50x50xbf16>, tensor<50x50xbf16>) -> tensor<50x50xbf16>
    distributed.DistributedYield (%d : tensor<50x50xbf16>)
  }
  return %r : tensor<50x50xbf16>
}

// -----

// An fft between two relayouts of 8x16xcomplex<f32> (N = 1024 bytes) moves
// 6N = 6144 bytes (OptimisticEstimate.h: the boundary, and each relayout
// written and read), which at M = 1 per ns outweighs its 1920 flops.
// CHECK-LABEL: func.func @fft_memory_bound
// CHECK: stablehlo.transpose {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK-NEXT: stablehlo.fft {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK-NEXT: stablehlo.transpose {{.*}} {distributed.latency = 6.144000e+03 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "optimistic", flops = 1.0e12, memory_bandwidth = 1.0e9}}
func.func @fft_memory_bound(%a: tensor<8x16xcomplex<f32>>) -> tensor<8x16xcomplex<f32>> {
  %r = distributed.DistributedKernel (%a : tensor<8x16xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<8x16xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<8x16xcomplex<f32>>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x16xcomplex<f32>>) -> tensor<16x8xcomplex<f32>>
    %f = stablehlo.fft %t, type = FFT, length = [8] : (tensor<16x8xcomplex<f32>>) -> tensor<16x8xcomplex<f32>>
    %u = stablehlo.transpose %f, dims = [1, 0] : (tensor<16x8xcomplex<f32>>) -> tensor<8x16xcomplex<f32>>
    distributed.DistributedYield (%u : tensor<8x16xcomplex<f32>>)
  }
  return %r : tensor<8x16xcomplex<f32>>
}

// -----

// The same kernel at F = 0.001 per ns is flop-bound: 1920 flops (5 * 8 *
// log2(8) for each of 16 transforms) at half the rate under the fft ceiling.
// CHECK-LABEL: func.func @fft_flop_bound
// CHECK: stablehlo.transpose {{.*}} {distributed.latency = 3.840000e+06 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "optimistic", flops = 1.0e6, memory_bandwidth = 1.0e12, ceiling = {fft = 5.0e-01}}}
func.func @fft_flop_bound(%a: tensor<8x16xcomplex<f32>>) -> tensor<8x16xcomplex<f32>> {
  %r = distributed.DistributedKernel (%a : tensor<8x16xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<8x16xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<8x16xcomplex<f32>>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x16xcomplex<f32>>) -> tensor<16x8xcomplex<f32>>
    %f = stablehlo.fft %t, type = FFT, length = [8] : (tensor<16x8xcomplex<f32>>) -> tensor<16x8xcomplex<f32>>
    %u = stablehlo.transpose %f, dims = [1, 0] : (tensor<16x8xcomplex<f32>>) -> tensor<8x16xcomplex<f32>>
    distributed.DistributedYield (%u : tensor<8x16xcomplex<f32>>)
  }
  return %r : tensor<8x16xcomplex<f32>>
}

// -----

// A model other than per_op and optimistic is diagnosed.
// expected-error @below {{in-house cost backend argument 'model' must be "per_op" or "optimistic", got "fused"}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {model = "fused"}}
func.func @negative_unknown_model(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%a : tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<4xf32>):
    %s = stablehlo.add %x, %x : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A negative launch is diagnosed.
// expected-error @below {{in-house cost backend argument 'launch' must be a number of seconds at least 0, got -1.000000e+00 : f64}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {launch = -1.0}}
func.func @negative_launch_below_zero(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%a : tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<4xf32>):
    %s = stablehlo.add %x, %x : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A ceiling that isn't a table is diagnosed.
// expected-error @below {{in-house cost backend argument 'ceiling' must be a table of op classes, got 5.000000e-01 : f64}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {ceiling = 5.0e-01}}
func.func @negative_ceiling_not_a_table(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%a : tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<4xf32>):
    %s = stablehlo.add %x, %x : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A ceiling key naming no op class of the calibration harness is diagnosed.
// expected-error @below {{in-house cost backend argument 'ceiling' names an unknown op class in 'matmul' (known: dot, convolution, fft, sort, gather_scatter, reduce, elementwise, movement)}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {ceiling = {matmul = 5.0e-01}}}
func.func @negative_ceiling_unknown_class(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%a : tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<4xf32>):
    %s = stablehlo.add %x, %x : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A ceiling above 1 is diagnosed.
// expected-error @below {{in-house cost backend argument 'ceiling' entry 'dot' must be a number in (0, 1], got 1.500000e+00 : f64}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {ceiling = {dot = 1.5}}}
func.func @negative_ceiling_above_one(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%a : tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<4xf32>):
    %s = stablehlo.add %x, %x : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A ceiling of 0 is diagnosed, for a typed key too.
// expected-error @below {{in-house cost backend argument 'ceiling' entry 'dot.f32' must be a number in (0, 1], got 0.000000e+00 : f64}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {ceiling = {dot.f32 = 0.0}}}
func.func @negative_ceiling_zero(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%a : tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<4xf32>):
    %s = stablehlo.add %x, %x : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A ceiling key with a class and no element type is diagnosed.
// expected-error @below {{in-house cost backend argument 'ceiling' entry 'dot.' names no element type after its class}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {ceiling = {"dot." = 5.0e-01}}}
func.func @negative_ceiling_empty_element_type(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%a : tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%x: tensor<4xf32>):
    %s = stablehlo.add %x, %x : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}
