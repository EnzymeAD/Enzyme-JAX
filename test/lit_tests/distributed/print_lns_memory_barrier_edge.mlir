// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NONE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ROWS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES

// A barrier whose value reaches it through an edge: the reduction r leaves
// partial sums, an all-reduce edge completes them, and the barrier's kernel
// passes r through as b, which only the add kernel (step 5) reads. When the
// edge moves no data it aliases r, so r is held until b's last reader, the
// add. There, a (32768 bytes), r, d and the add's result e (256 each) are
// held: 33536 bytes whole. memory-check compares tiles, not how long a tensor
// is held, so it can't see r released early.
// NONE: remark: memory: capacity none
// NONE: point 3 step 5: held 33536 copies []{{$}}
// NONE: remark: memory matches the parts

// The rows sharded (axis 0, not the reduced one) halve every tensor and keep
// the edge moving no data: 16768 bytes at the add.
// ROWS: remark: memory: capacity none
// ROWS: point 3 step 5: held 16768 copies []{{$}}
// ROWS: remark: memory matches the parts

// The reduced axis sharded (axis 1) halves a and makes both all-reduce edges,
// r's and d's, move data. r and d are then needed only until their edges
// run, so at the add only their copies (256 each) are held, with a (16384)
// and e (256): 17152 bytes.
// MOVES: remark: memory: capacity none
// MOVES: point 3 step 5: held 17152 copies [2:256 3:256]{{$}}
// MOVES: remark: memory matches the parts
module @barrier_after_edge {
  func.func public @main(%a: tensor<64x128xf32>) -> (tensor<64xf32>) {
    %c = stablehlo.constant dense<0.0> : tensor<f32>
    %r = stablehlo.reduce(%a init: %c) applies stablehlo.add across dimensions = [1] : (tensor<64x128xf32>, tensor<f32>) -> tensor<64xf32>
    %b = stablehlo.optimization_barrier %r : tensor<64xf32>
    %n = stablehlo.negate %a : tensor<64x128xf32>
    %t = stablehlo.transpose %n, dims = [1, 0] : (tensor<64x128xf32>) -> tensor<128x64xf32>
    %d = stablehlo.reduce(%t init: %c) applies stablehlo.add across dimensions = [0] : (tensor<128x64xf32>, tensor<f32>) -> tensor<64xf32>
    %e = stablehlo.add %b, %d : tensor<64xf32>
    return %e : tensor<64xf32>
  }
}
