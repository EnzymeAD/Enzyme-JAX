// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NONE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 1400}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BREAK
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1,2 memory=true memory-check=true memory-capacity=1100" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SAME_GROUP

// What one device holds at each point of a chain under a plan, and its
// overflow under a capacity. Each RUN line is one case, named by its check
// prefix, and each compares the account with the plan's parts.
//
// The program: k1 (step 0) negates main's argument a into x, an edge (step 1)
// gives x's second dimension a new logical axis, and k2 (step 2) takes y, the
// exponential of the edge's output, and adds main's argument w into z, which
// main returns. y never leaves k2, so it is k2's buffer. Every tensor is 8x16
// f32, 512 bytes. Logical axes: 0 is the first dimension of
// every tensor, 1 the second of a and x, 2 the second of the edge's output, w
// and z. The points are k1, k2 and end.

// memory_unsharded: every tile is whole. a and w are held at every point, and
// so is z, which main returns; x is held from k1 to k2, which reads it through
// the edge. Nothing sharded makes the edge an identity, so there is no copy:
// 512 * 4 at k1, 512 * 4 and the buffer y 512 at k2, 512 * 3 at end. No
// capacity, no overflow line.
// NONE: remark: memory: capacity none
// NONE-NEXT: point 0 step 0: held 2048 copies []{{$}}
// NONE-NEXT: point 1 step 2: held 2560 buffers 512 copies []{{$}}
// NONE-NEXT: point 2 end: held 1536 copies []{{$}}
// NONE-NOT: overflow
// NONE: remark: memory matches the parts

// memory_break_copy: axis 1 sharded alone halves a and x. The edge's input
// reads axis 1 in group 0 and its output reads axis 2 in none, so the edge
// moves data and k2 holds a copy of its output, whole: 512 bytes.
//  - k1: a 256 + w 512 + x 256 + z 512 = 1536;
//  - k2: a 256 + w 512 + x 256 + copy 512 + z 512 + buffer y 512 = 2560;
//  - end: a 256 + w 512 + z 512 = 1280.
// The mesh's capacity of 1400 lies between end and the others: the overflow
// is 2560 - 1400 = 1160, the violation 1160 + 136 = 1296.
// BREAK: remark: memory: capacity 1400
// BREAK-NEXT: point 0 step 0: held 1536 copies []{{$}}
// BREAK-NEXT: point 1 step 2: held 2560 buffers 512 copies [1:512]{{$}}
// BREAK-NEXT: point 2 end: held 1280 copies []{{$}}
// BREAK-NEXT: overflow 1160 violation 1296
// BREAK: remark: memory matches the parts

// memory_same_group: axes 1 and 2 in one group read the same mesh digit, so
// the edge is an identity and holds no copy, and every tensor is halved:
// 256 * 4 at k1, 256 * 4 and the buffer y 256 at k2, 256 * 3 at end. Only k2
// passes the capacity of 1100, by 180 bytes.
// SAME_GROUP: remark: memory: capacity 1100
// SAME_GROUP-NEXT: point 0 step 0: held 1024 copies []{{$}}
// SAME_GROUP-NEXT: point 1 step 2: held 1280 buffers 256 copies []{{$}}
// SAME_GROUP-NEXT: point 2 end: held 768 copies []{{$}}
// SAME_GROUP-NEXT: overflow 180 violation 180
// SAME_GROUP: remark: memory matches the parts
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %w: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %x = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %x2 = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %y = stablehlo.exponential %x2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %z = stablehlo.add %y, %w {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
