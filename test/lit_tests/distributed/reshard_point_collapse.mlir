// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --sdy-propagation-pipeline --shardy-to-distributed-pipeline --cse --canonicalize --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --distributed-search-strategies="search-strategy=beam beam-size=8 fail-on-bad-candidate dump-best" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SEARCH

// A reshard point whose two sides end up sharded alike: search binds both to
// the same physical factors, so the collective between them is dropped and
// the kernels on either side merge back into one.

module {
  sdy.mesh @mesh = <["data"=2, "model"=2]>
  func.func @main(%x: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"data", "model"}]>}) -> (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"data", "model"}]>}) {
    %e = stablehlo.exponential %x : tensor<16xf32>
    %b = stablehlo.custom_call @enzymexla_reshard_point(%e) {sdy.sharding_rule = #sdy.op_sharding_rule<([i])->([j]) {i=16, j=16}, custom>} : (tensor<16xf32>) -> tensor<16xf32>
    %n = stablehlo.negate %b : tensor<16xf32>
    return %n : tensor<16xf32>
  }
}

// Search keeps the whole chain split four ways with no collective.
// SEARCH: Best search candidate (ok
// SEARCH: distributed.CastGlobalToLocal %arg0 {{.*}} : tensor<16xf32> -> tensor<4xf32>
// SEARCH-NEXT: stablehlo.exponential %{{.*}} : tensor<4xf32>
// SEARCH-NEXT: stablehlo.negate %{{.*}} : tensor<4xf32>
// SEARCH-NEXT: distributed.CastLocalToGlobal
