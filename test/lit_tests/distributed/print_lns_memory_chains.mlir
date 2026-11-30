// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=THREE

// A copy's last use through edges that read it. Each RUN line applies one plan
// to both splits, and each check prefix names the cases it checks. Every
// split compares the account with the plan's parts.

// Split 1. k0 (step 1) contracts main's arguments a (8x16 f32, 512 bytes)
// and b (16x8, 512 bytes) into partial sums p (8x8, 256 bytes) over logical
// axis 2, the contracted dimension of 16. Edge step 3 sums them, and edge
// step 6, a relayout, carries the sum to k3 (step 9). Main's third argument c
// (8x8, 256 bytes) feeds k1 (step 2) and k2 (step 7), whose sums reach k3
// through edges of their own. Points: k0, k1, k2, k3, end.

// memory_alias_through_identity: axis 2 sharded halves a and b and makes the
// sum edge move data, a whole 256-byte copy. The relayout keeps its axes, so
// it is an identity that aliases the copy, which stays held through k3, the
// relayout's reader. Every other tensor is 256 bytes: c, p (held to k3, which
// reads it through the edges), k1's product (to k2), k2's (to k3), and the
// result (to end).
//  - k0: a 256 + b 256 + c + p = 1024;
//  - k1: a + b + c + p + k1's product = 1280;
//  - k2: a + b + c + p + k1's product + copy + k2's product = 1792;
//  - k3: a + b + c + p + copy + k2's product + result = 1792;
//  - end: a + b + c + result = 1024.
// TWO: remark: memory: capacity none
// TWO-NEXT: point 0 step 1: held 1024 copies []{{$}}
// TWO-NEXT: point 1 step 2: held 1280 copies []{{$}}
// TWO-NEXT: point 2 step 7: held 1792 copies [3:256]{{$}}
// TWO-NEXT: point 3 step 9: held 1792 copies [3:256]{{$}}
// TWO-NEXT: point 4 end: held 1024 copies []{{$}}
// TWO: remark: memory matches the parts

// memory_moving_relayout: axis 3 sharded leaves the sum edge an identity, but
// the relayout moves data: its copy is held from the first point after it,
// k2, through its reader k3.
// THREE: remark: memory: capacity none
// THREE: point 1 step 2: held {{[0-9]+}} copies []{{$}}
// THREE-NEXT: point 2 step 7: held {{[0-9]+}} copies [6:256]{{$}}
// THREE-NEXT: point 3 step 9: held {{[0-9]+}} copies [6:256]{{$}}
// THREE-NEXT: point 4 end: held {{[0-9]+}} copies []{{$}}
// THREE: remark: memory matches the parts
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %b: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
      %c: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    %1 = stablehlo.custom_call @enzymexla_reshard_point(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=8, k=8}, custom>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %2 = stablehlo.dot_general %c, %c, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %3 = stablehlo.dot_general %2, %c, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %4 = stablehlo.add %1, %3 : tensor<8x8xf32>
    return %4 : tensor<8x8xf32>
  }
}

// -----

// Split 2. k0 (step 0) negates main's argument a (8x16 f32) into x; edge
// steps 1 and 2 relayout it for k1 (step 3) and k3 (step 9). k1 to k3 chain
// matmuls with main's argument w, each product reaching the next kernel
// through two edges in a row.

// memory_chain_of_moving_edges: axis 2 sharded makes both edges between k1
// and k2 (steps 4 and 5) move data. Edge step 4's copy is used by edge step 5
// and held through the first point after it, k2, beside edge step 5's own
// copy, as the transfer may still be in the network.
// TWO: remark: memory: capacity none
// TWO: point 1 step 3: held {{[0-9]+}} copies [1:256 2:256]{{$}}
// TWO-NEXT: point 2 step 6: held {{[0-9]+}} copies [2:256 4:512 5:256]{{$}}
// TWO: remark: memory matches the parts
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %w: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %x = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %x2 = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %x3 = stablehlo.custom_call @enzymexla_reshard_point(%x2) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=8, j=16, k=8}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %y = stablehlo.dot_general %x3, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %y2 = stablehlo.dot_general %y, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %z = stablehlo.add %y2, %x3 : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
