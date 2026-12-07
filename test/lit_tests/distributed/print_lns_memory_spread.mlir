// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s

// memory_copy_live_range: an edge's copy is held from the first point after
// the edge through its last reader, though no point between reads it. k0
// (step 0) negates main's argument a (8x16 f32, 512 bytes) into x. Two edges
// give x's columns a new logical axis: edge step 1 for k1 (step 3), edge
// step 2 for k4 (step 9). k1 to k3 (steps 3, 5, 7) chain three matmuls with
// main's argument w (16x16, 1024 bytes), each product reaching the next
// kernel through one edge that sums it and keeps its axes, and k4 adds the
// third product to edge step 2's output into the returned z. Every other
// tensor is 8x16 f32, 512 bytes. Logical axis 1 is the columns of a and x,
// so sharding it alone halves a and x, and both edges move data, each copy
// whole. z (512 bytes), which main returns, is held at every point.
//  - k0: a 256 + w 1024 + x 256 + z = 2048;
//  - k1: a + w + x (held through k1, the first point after both edges, which
//    move it) + copy 1 512 + copy 2 512 + y 512 + z = 3584;
//  - k2: a + w + copy 2 + y 512 + its product 512 + z = 3328, and k3 the
//    same with the next product;
//  - k4: a + w + copy 2 + the third product 512 + z = 2816;
//  - end: a + w + z = 1792.
// CHECK: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 2048 copies []{{$}}
// CHECK-NEXT: point 1 step 3: held 3584 copies [1:512 2:512]{{$}}
// CHECK-NEXT: point 2 step 5: held 3328 copies [2:512]{{$}}
// CHECK-NEXT: point 3 step 7: held 3328 copies [2:512]{{$}}
// CHECK-NEXT: point 4 step 9: held 2816 copies [2:512]{{$}}
// CHECK-NEXT: point 5 end: held 1792 copies []{{$}}
// CHECK: remark: memory matches the parts
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %w: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %x = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %x2 = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %y = stablehlo.dot_general %x2, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %y2 = stablehlo.dot_general %y, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %y3 = stablehlo.dot_general %y2, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %z = stablehlo.add %y3, %x2 : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
