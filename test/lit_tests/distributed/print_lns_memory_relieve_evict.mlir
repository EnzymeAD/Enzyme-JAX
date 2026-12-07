// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 memory=true memory-check=true relieve=true memory-capacity=160000 memory-margin=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EVICT
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2 memory=true memory-check=true relieve=true memory-capacity=140000 memory-margin=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_EVICT_LOSS
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2 memory=true memory-check=true relieve=true memory-capacity=1600 memory-margin=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EVICT_PAIR
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 memory=true memory-check=true relieve=true memory-capacity=20000 memory-margin=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FEWEST

// The plan search's relief of a given plan, where a placement evicts digits the
// plan has seated, on 2 devices (one mesh digit) or, for relieve_fewest, 2x2
// devices. Each case has its own RUN, with its own plan and capacity and a
// target of the capacity (memory-margin=0), and checks the remark of its own
// module; the other modules only have to relieve without error.

// relieve_evict: a (2x16, axes 0 and 1) times w (16x4096, axes 1 and 2) gives
// d (2x4096, axes 0 and 2); every two of the three axes conflict. Under the
// given [2:{0}] each of the two points holds 64 + 262144 + 16384 = 278592
// bytes, and no digit can be added: the one group holds axis 0, and the one
// mesh digit has no room for another. Seating axis 2 in its place, evicting axis 0,
// halves w and keeps d halved, 147584 bytes, which fits. Axis 1 in its place
// would leave a whole copy of d's partial sums at `end`, above the capacity.
// EVICT: :[[@LINE+3]]:1: remark: relief of [2:{0}] to 160000
// EVICT-NEXT: place 2:2 in 0 evicting [0] relief 237184
// EVICT-NEXT: fits [2:{2}]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<2x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %w: tensor<16x4096xf32>) -> (tensor<2x4096xf32>) {
    %d = stablehlo.dot_general %a, %w, contracting_dims = [1] x [0] : (tensor<2x16xf32>, tensor<16x4096xf32>) -> tensor<2x4096xf32>
    return %d : tensor<2x4096xf32>
  }
}

// -----

// relieve_no_evict_loss: the same program under the given [2:{2}], 147584
// bytes at each point, over a capacity of 140000. The only placements evict
// axis 2 for axis 0 (278592 bytes) or axis 1 (163904 and 196672): each raises
// the violation, so relief takes neither and stops unfit with no step.
// NO_EVICT_LOSS: :[[@LINE+2]]:1: remark: relief of [2:{2}] to 140000
// NO_EVICT_LOSS-NEXT: unfit [2:{2}]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<2x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %w: tensor<16x4096xf32>) -> (tensor<2x4096xf32>) {
    %d = stablehlo.dot_general %a, %w, contracting_dims = [1] x [0] : (tensor<2x16xf32>, tensor<16x4096xf32>) -> tensor<2x4096xf32>
    return %d : tensor<2x4096xf32>
  }
}

// -----

// relieve_evict_pair: main's 1 KiB argument w (axis 1) is read through an edge
// as axis 0 and broadcast along axis 2 (size 2) before a reduction over axis 0.
// Axes 0 and 2 conflict. The broadcast, doubled twice, is b (2048 bytes, axes
// 0 and 2; the broadcast and the first doubling are fused views), read by the
// reduction in its own kernel, so it is that kernel's buffer. Main returns
// the 8-byte result, so it is held at every point. Under the given [2:{2}],
// which halves b and the result, the points hold 1032, 2056 and 1028 bytes,
// against a capacity of 1600 (violation 456). As in relieve_pair, either of
// axes 0 and 1 alone holds a copy across the edge and raises the violation;
// the pair, seated in the one group in place of axis 2, moves nothing across
// that edge, halves w and b, and fits (532, 1556 and 528, with the result's
// partial sums and their 8-byte all-reduce copy, which main returns, at every
// point).
// EVICT_PAIR: :[[@LINE+3]]:1: remark: relief of [2:{2}] to 1600
// EVICT_PAIR-NEXT: place 0:2,1:2 in 0 evicting [2] relief 456
// EVICT_PAIR-NEXT: fits [2:{0,1}]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%w: tensor<256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<2xf32>) {
    %w2 = stablehlo.custom_call @enzymexla_reshard_point(%w) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i])->([j]) {i=256, j=256}, custom>} : (tensor<256xf32>) -> tensor<256xf32>
    %bv = stablehlo.broadcast_in_dim %w2, dims = [0] : (tensor<256xf32>) -> tensor<256x2xf32>
    %bd = stablehlo.add %bv, %bv : tensor<256x2xf32>
    %b = stablehlo.add %bd, %bd : tensor<256x2xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %r = stablehlo.reduce(%b init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<256x2xf32>, tensor<f32>) -> tensor<2xf32>
    return %r : tensor<2xf32>
  }
}

// -----

// relieve_fewest: a 2x4 tensor (axes 0 and 1) is moved across an edge (axis 0
// becomes axis 2) and summed to a 4-element s (axis 1), which is broadcast
// and doubled twice into a 16 KiB tensor b (axes 1 and 3), whose square e is
// moved (axis 3 becomes axis 4) before a sum. b is read only in its own
// kernel, so it is that kernel's buffer, and that point holds 32796 bytes
// against a capacity of 20000. The given [2:{0}] shards only the first
// tensor, held where nothing overflows. A digit of axis 1 halves b and e whether it joins group 0,
// evicting axis 0, or a new group, so the two relieve exactly the same. The
// one that evicts nothing is taken, though group 0 comes first.
// FEWEST: :[[@LINE+3]]:1: remark: relief of [2:{0}] to 20000
// FEWEST-NEXT: place 1:2 in new relief 12796
// FEWEST-NEXT: fits [2:{0} 2:{1}]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<f32>) -> (tensor<f32>) {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %t = stablehlo.broadcast_in_dim %x, dims = [] : (tensor<f32>) -> tensor<2x4xf32>
    %t2 = stablehlo.custom_call @enzymexla_reshard_point(%t) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=2, j=4, k=2}, custom>} : (tensor<2x4xf32>) -> tensor<2x4xf32>
    %s = stablehlo.reduce(%t2 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4xf32>
    %bv = stablehlo.broadcast_in_dim %s, dims = [0] : (tensor<4xf32>) -> tensor<4x1024xf32>
    %bd = stablehlo.add %bv, %bv : tensor<4x1024xf32>
    %b = stablehlo.add %bd, %bd : tensor<4x1024xf32>
    %e = stablehlo.multiply %b, %b : tensor<4x1024xf32>
    %e2 = stablehlo.custom_call @enzymexla_reshard_point(%e) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=4, j=1024, k=1024}, custom>} : (tensor<4x1024xf32>) -> tensor<4x1024xf32>
    %r = stablehlo.reduce(%e2 init: %zero) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x1024xf32>, tensor<f32>) -> tensor<f32>
    return %r : tensor<f32>
  }
}
