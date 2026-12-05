// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh16 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]"' --split-input-file --shardy-to-distributed-pipeline="dump-value-axes=true report-breaks=true whole-program=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=AXES
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh16 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-rollouts=20 search-seed=0" --distributed-search-lowering-pipeline %s 2>/dev/null | FileCheck %s --check-prefix=LOWER

// A stablehlo.optimization_barrier is a pass-through alias to the axis
// analysis: each result takes its operand's axes, so the barrier needs no
// collective, and the lowering keeps one barrier over the per-device values.
// The axis analysis has no pass of its own, so AXES reads its dump from the
// shardy-to-distributed pipeline.

// One operand between two dots: the barrier's result has the dot's axes.
// AXES-LABEL: ===== Logical Axes per Value =====
// AXES: %[[DOT:[0-9]+]] : {{\[}}%[[ROW:[0-9]+]]{{\]}} {{\[}}%[[COL:[0-9]+]]{{\]}}{{$}}
// AXES-NEXT: %{{[0-9]+}} : {{\[}}%[[ROW]]{{\]}} {{\[}}%[[COL]]{{\]}}{{$}}

// The search picks the layout, so the lowering is checked only for one
// barrier between the dots, whatever casts or collectives surround it.
// LOWER-LABEL: module @barrier_one_operand
// LOWER: stablehlo.dot_general
// LOWER: stablehlo.optimization_barrier {{.*}} : tensor<{{[^,]*}}>{{$}}
// LOWER-NOT: stablehlo.optimization_barrier
// LOWER: stablehlo.dot_general
// LOWER: distributed.DistributedYield
module @barrier_one_operand {
  func.func public @main(%x: tensor<64x64xf32>, %w: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %d = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %b = stablehlo.optimization_barrier %d : tensor<64x64xf32>
    %z = stablehlo.dot_general %b, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    return %z : tensor<64x64xf32>
  }
}

// -----

// Two operands on the same axes: both results keep them, with no break,
// although one operator could not hold either axis twice.
// AXES-LABEL: ===== Break report: @main =====
// AXES-NEXT: ===== End break report: 0 breaks =====
// AXES: %[[DOT:[0-9]+]] : {{\[}}%[[ROW:[0-9]+]]{{\]}} {{\[}}%[[COL:[0-9]+]]{{\]}}{{$}}
// AXES-NEXT: %{{[0-9]+}} : {{\[}}%[[ROW]]{{\]}} {{\[}}%[[COL]]{{\]}}{{$}}
// AXES-NEXT: %{{[0-9]+}}#0 : {{\[}}%[[ROW]]{{\]}} {{\[}}%[[COL]]{{\]}}{{$}}
// AXES-NEXT: %{{[0-9]+}}#1 : {{\[}}%[[ROW]]{{\]}} {{\[}}%[[COL]]{{\]}}{{$}}

// LOWER-LABEL: module @barrier_shared_axes
// LOWER: stablehlo.optimization_barrier {{.*}} : tensor<{{[^,]*}}>, tensor<{{[^,]*}}>{{$}}
// LOWER-NOT: stablehlo.optimization_barrier
// LOWER: distributed.DistributedYield
module @barrier_shared_axes {
  func.func public @main(%x: tensor<64x32xf32>, %w: tensor<32x64xf32>) -> (tensor<64x64xf32>, tensor<64x64xf32>) {
    %d = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x32xf32>, tensor<32x64xf32>) -> tensor<64x64xf32>
    %n = stablehlo.negate %d : tensor<64x64xf32>
    %b:2 = stablehlo.optimization_barrier %d, %n : tensor<64x64xf32>, tensor<64x64xf32>
    %e0 = stablehlo.exponential %b#0 : tensor<64x64xf32>
    %e1 = stablehlo.exponential %b#1 : tensor<64x64xf32>
    return %e0, %e1 : tensor<64x64xf32>, tensor<64x64xf32>
  }
}

// -----

// Operands laid out differently (a value, its transpose and an unrelated
// vector): each result keeps its own operand's axes.
// AXES-LABEL: ===== Break report: @main =====
// AXES-NEXT: ===== End break report: 0 breaks =====
// AXES: %arg2 : {{\[}}%[[VEC:[0-9]+]]{{\]}}{{$}}
// AXES: %[[DOT:[0-9]+]] : {{\[}}%[[ROW:[0-9]+]]{{\]}} {{\[}}%[[COL:[0-9]+]]{{\]}}{{$}}
// AXES-NEXT: %{{[0-9]+}} : {{\[}}%[[COL]]{{\]}} {{\[}}%[[ROW]]{{\]}}{{$}}
// AXES-NEXT: %{{[0-9]+}}#0 : {{\[}}%[[ROW]]{{\]}} {{\[}}%[[COL]]{{\]}}{{$}}
// AXES-NEXT: %{{[0-9]+}}#1 : {{\[}}%[[COL]]{{\]}} {{\[}}%[[ROW]]{{\]}}{{$}}
// AXES-NEXT: %{{[0-9]+}}#2 : {{\[}}%[[VEC]]{{\]}}{{$}}

// LOWER-LABEL: module @barrier_mixed_layouts
// LOWER: stablehlo.optimization_barrier {{.*}} : tensor<{{[^,]*}}>, tensor<{{[^,]*}}>, tensor<{{[^,]*}}>{{$}}
// LOWER-NOT: stablehlo.optimization_barrier
// LOWER: distributed.DistributedYield
module @barrier_mixed_layouts {
  func.func public @main(%x: tensor<64x32xf32>, %w: tensor<32x64xf32>, %v: tensor<64xf32>) -> (tensor<64x64xf32>, tensor<64x64xf32>, tensor<64xf32>) {
    %d = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x32xf32>, tensor<32x64xf32>) -> tensor<64x64xf32>
    %t = stablehlo.transpose %d, dims = [1, 0] : (tensor<64x64xf32>) -> tensor<64x64xf32>
    %b:3 = stablehlo.optimization_barrier %d, %t, %v : tensor<64x64xf32>, tensor<64x64xf32>, tensor<64xf32>
    %e0 = stablehlo.exponential %b#0 : tensor<64x64xf32>
    %e1 = stablehlo.exponential %b#1 : tensor<64x64xf32>
    %e2 = stablehlo.exponential %b#2 : tensor<64xf32>
    return %e0, %e1, %e2 : tensor<64x64xf32>, tensor<64x64xf32>, tensor<64xf32>
  }
}

// -----

// A recomputation behind a barrier, as jax.checkpoint emits it, is not merged
// with the original: both tanh ops remain, the second reading the barrier.
// LOWER-LABEL: module @negative_barrier_keeps_recomputation
// LOWER-DAG: stablehlo.tanh
// LOWER-DAG: stablehlo.tanh
// LOWER-DAG: stablehlo.optimization_barrier {{.*}} : tensor<{{[^,]*}}>, tensor<{{[^,]*}}>{{$}}
// LOWER: distributed.DistributedYield
module @negative_barrier_keeps_recomputation {
  func.func public @main(%x: tensor<64x64xf32>, %w: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64x64xf32>) {
    %t = stablehlo.tanh %x : tensor<64x64xf32>
    %d = stablehlo.dot_general %t, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %b:2 = stablehlo.optimization_barrier %x, %d : tensor<64x64xf32>, tensor<64x64xf32>
    %r = stablehlo.tanh %b#0 : tensor<64x64xf32>
    %g = stablehlo.multiply %r, %b#1 : tensor<64x64xf32>
    return %d, %g : tensor<64x64xf32>, tensor<64x64xf32>
  }
}
