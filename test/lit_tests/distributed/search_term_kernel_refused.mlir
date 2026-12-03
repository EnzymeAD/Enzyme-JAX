// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --distributed-print-plan-digits="plan=0;0 binding=0,1 events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFUSED
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --distributed-search-strategies="search-rollouts=20 search-seed=0" %s 2>/dev/null | FileCheck %s --check-prefix=SEARCH

// A term kernel whose base case doesn't admit the layout a plan gives it makes
// that plan infeasible, and the search goes on to the others. The term's
// first dimension, of 8, is its transformed one, and the plan with both mesh
// digits on it (plan 0;0) leaves runs of 2, which the base case refuses. The
// search sees one logical axis of 3 digits on 2 mesh digits, so it meets
// every plan within its budget. The REFUSED run shows that plan's rejection;
// the SEARCH run checks that the search completes with some plan.

// A stencil of radius 1 over 4 steps needs a halo of 4 rows.
// REFUSED: remark: events infeasible: kernel at {{.*}} can't be priced: {{.*}}the base case of this operator doesn't admit its assignment
// SEARCH: distributed.DistributedFunction
// SEARCH: distributed.Term "stencil"
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func public @main(%x: tensor<8x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {}]>}, %k: tensor<3x3xf32>) -> (tensor<8x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {}]>}) {
  %0 = distributed.Term "stencil"(%x, %k) roles <([i, j], [k, l])->([i, j]) {i=8, j=32, k=3, l=3}> params {radius = 1, steps = 4} : (tensor<8x32xf32>, tensor<3x3xf32>) -> tensor<8x32xf32>
  return %0 : tensor<8x32xf32>
}

// -----

// A rotate by 5 moves a strip of min(5, 8 - 5) = 3 rows.
// REFUSED: remark: events infeasible: kernel at {{.*}} can't be priced: {{.*}}a rotate's base case moves one strip
// SEARCH: distributed.DistributedFunction
// SEARCH: distributed.Term "rotate"
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func public @main(%x: tensor<8x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {}]>}) -> (tensor<8x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {}]>}) {
  %0 = distributed.Term "rotate"(%x) roles <([i, j])->([i, j]) {i=8, j=32}> params {amount = 5, dimension = 0} : (tensor<8x32xf32>) -> tensor<8x32xf32>
  return %0 : tensor<8x32xf32>
}
