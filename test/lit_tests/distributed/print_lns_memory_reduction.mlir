// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REDUCED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNREDUCED

// A reduction edge in the memory account. k1 (step 0) contracts main's
// arguments a (8x16 f32, 512 bytes) and b (16x8, 512 bytes) into partial sums
// p (8x8, 256 bytes), an edge (step 1) sums them, and k2 (step 2) negates the
// sum into the returned r. Logical axes: 0 is the rows of a, p and r, 1 the
// contracted dimension, 2 the columns of b. Each RUN line is one case, named
// by its check prefix, and each compares the account with the plan's parts.
// r, which main returns, is held at every point.

// memory_reduced_copy: axis 1 sharded halves a and b. The partial sums are
// not divided by the axis they still owe, so p stays 256 bytes, and the edge
// reduces over a sharded axis, so k2 holds a copy of its 256-byte output.
//  - k1: a 256 + b 256 + p 256 + r 256 = 1024;
//  - k2: a 256 + b 256 + p 256 + copy 256 + r 256 = 1280;
//  - end: a 256 + b 256 + r 256 = 768.
// REDUCED: remark: memory: capacity none
// REDUCED-NEXT: point 0 step 0: held 1024 copies []{{$}}
// REDUCED-NEXT: point 1 step 2: held 1280 copies [1:256]{{$}}
// REDUCED-NEXT: point 2 end: held 768 copies []{{$}}
// REDUCED: remark: memory matches the parts

// memory_unreduced_identity: axis 0 sharded halves a, p and r; the edge
// reduces over the unsharded axis 1 and keeps axis 0, so it is an identity.
//  - k1: a 256 + b 512 + p 128 + r 128 = 1024;
//  - k2: a 256 + b 512 + p 128 + r 128 = 1024;
//  - end: a 256 + b 512 + r 128 = 896.
// UNREDUCED: remark: memory: capacity none
// UNREDUCED-NEXT: point 0 step 0: held 1024 copies []{{$}}
// UNREDUCED-NEXT: point 1 step 2: held 1024 copies []{{$}}
// UNREDUCED-NEXT: point 2 end: held 896 copies []{{$}}
// UNREDUCED: remark: memory matches the parts
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %b: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    %1 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
    return %1 : tensor<8x8xf32>
  }
}
