// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh6 device_target \"cpu\" axes [!distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3:0;0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s

// memory_mixed_primes: a tile divides by each prime to the power of the
// axis's sharded digits of it. One kernel negates main's argument a (12x8
// f32, 384 bytes) into the returned r. Logical axis 0, a's rows (12, primes
// 2, 2, 3), is sharded by one digit of 3 and one of 2, so each tensor is
// 384 / 6 = 64 bytes: a and r, 128 at the kernel and at end.
// CHECK: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 128 copies []{{$}}
// CHECK-NEXT: point 1 end: held 128 copies []{{$}}
// CHECK: remark: memory matches the parts
module {
  sdy.mesh @mesh = <["x"=3, "y"=2]>
  func.func @main(%a: tensor<12x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<12x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %0 = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<12x8xf32>
    return %0 : tensor<12x8xf32>
  }
}
