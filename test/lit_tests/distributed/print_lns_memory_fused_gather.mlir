// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;2 binding=0,1 memory=true memory-check=true memory-capacity=1400 events=true" %s -o /dev/null 2>&1 | FileCheck %s

// A partial sum read only through a reshard point that breaks its rows is
// reduced by one collective straight into the reader's layout. That collective
// sits right after the producer, so when the reader's layout is the larger one
// (a gather), the gathered tensor is held from there to the reader, across the
// kernels in between, and the memory account and the price both see it there.
//
// k0 (step 1) contracts main's arguments a (8x16 f32) and b (16x8) into p
// (8x8) over logical axis 2, the contracted dimension of 16. Edge step 3
// reduces p into the reshard point's layout, read by k3 (step 7). k1 (step 2)
// and k2 (step 5) chain matmuls on main's third argument c (8x8). The plan
// shards p's rows (logical axis 1) on mesh digit 0 and axis 2 on mesh digit 1,
// so the edge both reduces and gathers.

// The memory account: the gathered copy (256 bytes) is held from k2, the first
// point after the edge, through k3. Arguments: a 128, b 256, c 256. The
// result (256 bytes), which main returns, is held at every point.
//  - k0: arguments 640 + p 128 + result = 1024;
//  - k1: arguments + p (held through k2, the first point after the edge,
//    which moves it) + k1's product 256 + result = 1280;
//  - k2: arguments + p + k1's product + copy + k2's product 256 + result
//    = 1792;
//  - k3: arguments + copy + k2's product + result = 1408;
//  - end: arguments + result = 896.
// The two points holding the copy, and only they, exceed the capacity of
// 1400: k2 by 392 and k3 by 8.
// CHECK: remark: memory: capacity 1400
// CHECK-NEXT: point 0 step 1: held 1024 copies []{{$}}
// CHECK-NEXT: point 1 step 2: held 1280 copies []{{$}}
// CHECK-NEXT: point 2 step 5: held 1792 copies [3:256]{{$}}
// CHECK-NEXT: point 3 step 7: held 1408 copies [3:256]{{$}}
// CHECK-NEXT: point 4 end: held 896 copies []{{$}}
// CHECK-NEXT: overflow 392 violation 400
// CHECK: remark: memory matches the parts

// The price: edge step 3 is one collective, an all-reduce over mesh digit 1
// chained with an all-gather over mesh digit 0, and k3 reads the gather.
// CHECK: remark: events
// CHECK: event 2: all-reduce step 3 chain 0 {{.*}} digits [1] after 0
// CHECK-NEXT: event 3: all-gather step 3 chain 1 {{.*}} digits [0] after 2
// CHECK: event 5: kernel step 7 {{.*}} inputs [3 4]
// CHECK: remark: events match the sum of parts
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %b: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
      %c: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    %1 = stablehlo.custom_call @enzymexla_reshard_point(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=8, j=8, k=8}, custom>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %2 = stablehlo.dot_general %c, %c, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %3 = stablehlo.dot_general %2, %c, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %4 = stablehlo.add %1, %3 : tensor<8x8xf32>
    return %4 : tensor<8x8xf32>
  }
}
