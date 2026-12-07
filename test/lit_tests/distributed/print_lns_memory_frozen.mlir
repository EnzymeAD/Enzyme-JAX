// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BOUND_ONTO
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=1 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BOUND_ELSEWHERE
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=20 search-seed=1 memory-check=true log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEARCH

// The memory account's upper bound at frozen boundaries. Main's argument
// layouts are frozen to physical factors (no whole-program), so the edges from
// the arguments (steps 0 and 1) and into the result (step 4) each move between
// a fixed physical factor and logical axis 0. Whether one moves data depends
// on the binding: none when axis 0's group sits on that factor's mesh digit.
// The account holds every such copy under every binding, and memory-check
// accepts the over-count. Each check prefix is one case.

// memory_frozen_bound_onto: with axis 0 on mesh digit 0, edge 0's part moves
// nothing, yet the account holds its copy; memory-check agrees. Edge 1's copy,
// read by k1 at step 3, is held from point 0 (k0, step 2), the first point
// after edge 1's step. Edge 4 carries the value main returns, so its copy is
// held at every point.
// BOUND_ONTO: remark: memory: capacity none
// BOUND_ONTO-NEXT: point 0 step 2: held {{[0-9]+}} copies [0:64 1:128 4:128]{{$}}
// BOUND_ONTO: remark: memory matches the parts

// memory_frozen_bound_elsewhere: with axis 0 on mesh digit 1, edge 4 is the
// one whose part moves nothing; memory-check agrees.
// BOUND_ELSEWHERE: point 2 end: held {{[0-9]+}} copies [4:128]{{$}}
// BOUND_ELSEWHERE: remark: memory matches the parts

// memory_frozen_search: a search with memory-check meets both bindings and
// checks every plan without a difference.
// SEARCH: lns memory: capacity none, answer overflow 0 B, 0 overflowing rollouts, {{[1-9][0-9]*}} checks
module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {}]>}) {
    %e = stablehlo.exponential %x : tensor<8x4xf32>
    %d = stablehlo.dot_general %e, %w, contracting_dims = [1] x [0] : (tensor<8x4xf32>, tensor<4x8xf32>) -> tensor<8x8xf32>
    return %d : tensor<8x8xf32>
  }
}
