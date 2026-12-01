// RUN: enzymexlamlir-opt --split-input-file --distributed-annotate-kernel-latency %s | FileCheck %s --check-prefix=ANNOTATE
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-kernel-costs %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COST

// A kernel's body module holds copies of the functions its ops name, so a
// backend can price a kernel holding a composite, here also through the cost
// query's scratch module (COST).

// Splicing the annotated body back binds the copy of @decomposition to the
// program's function instead of adding it again.
// ANNOTATE-LABEL: func.func private @decomposition(
// ANNOTATE-NOT:   func.func private @decomposition
// ANNOTATE:       stablehlo.composite "test.op" {{.*}}decomposition = @decomposition, distributed.latency
// ANNOTATE-NOT:   func.func private @decomposition
// COST:           remark: kernel cost
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}

func.func private @decomposition(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %a = stablehlo.negate %x : tensor<2x4xf32>
  return %a : tensor<2x4xf32>
}

func.func @composite_decomposition(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<2x4xf32>):
    %c = stablehlo.composite "test.op" %a {decomposition = @decomposition} : (tensor<2x4xf32>) -> tensor<2x4xf32>
    distributed.DistributedYield (%c : tensor<2x4xf32>)
  }
  return %r : tensor<2x4xf32>
}

// -----

// A function named @kernel, the body module's own function: its copy is
// renamed, and splices back as a new function equal to the program's @kernel.
// ANNOTATE-LABEL: func.func private @kernel(
// ANNOTATE:       stablehlo.composite "test.op" {{.*}}decomposition = @[[COPY:kernel_[0-9]+]], distributed.latency
// ANNOTATE:       func.func private @[[COPY]](
// ANNOTATE-NEXT:    stablehlo.sine
// COST:           remark: kernel cost
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}

func.func private @kernel(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %a = stablehlo.sine %x : tensor<2x4xf32>
  return %a : tensor<2x4xf32>
}

func.func @composite_named_kernel(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<2x4xf32>):
    %c = stablehlo.composite "test.op" %a {decomposition = @kernel} : (tensor<2x4xf32>) -> tensor<2x4xf32>
    distributed.DistributedYield (%c : tensor<2x4xf32>)
  }
  return %r : tensor<2x4xf32>
}
