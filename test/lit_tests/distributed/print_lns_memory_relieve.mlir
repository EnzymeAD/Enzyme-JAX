// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true relieve=true memory-capacity=1000 memory-margin=0" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh6 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true relieve=true memory-capacity=1000 memory-margin=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ZERO
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true relieve=true memory-capacity=1000 memory-margin=0.1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MARGIN

// The plan search's relief of nothing sharded toward a target of 1000 bytes
// (memory-margin=0 at a capacity of 1000, and for relieve_margin a margin of
// 0.1), on 2x2 devices (two mesh digits of prime 2, so at most two groups),
// and for the last case on 2x3 devices (one mesh digit each of 2 and 3). Each
// module is one case. Relief is the violation (the summed excess over the
// target at each point) before a placement less after it. Nothing sharded
// leaves nothing to evict, so each placement here is an add;
// print_lns_memory_relieve_evict.mlir has the evicting ones.

// relieve_singles: a 1 KiB argument doubled and returned is held whole at the
// kernel and at `end`, 2048 bytes each: violation 2 * 1048 = 2096. One digit
// halves both points to 1024 (violation 48, relief 2048), a second to 512
// (relief 48), which fits. The steps come in falling relief.
// CHECK-LABEL: remark: relief of [] to 1000
// CHECK-NEXT: place 0:2 in new relief 2048
// CHECK-NEXT: place 0:2 in new relief 48
// CHECK-NEXT: fits [2:{0} 2:{0}]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<256xf32>) {
    %n = stablehlo.add %a, %a : tensor<256xf32>
    return %n : tensor<256xf32>
  }
}

// -----

// relieve_pair: main's 1 KiB argument w (axis 1) is read through an edge as
// axis 0 and reduced to a scalar. Sharding axis 1 alone halves w but makes the
// edge move data, holding a whole copy where it is read; sharding axis 0 alone
// holds a copy of half size as well. Either single placement raises the
// violation (1032 + 1032 + 1028 bytes held, the returned scalar at every
// point: violation 92). The pair in one group makes the edge move nothing,
// halves w and fits.
// CHECK-LABEL: remark: relief of [] to 1000
// CHECK-NEXT: place 0:2,1:2 in new relief 92
// CHECK-NEXT: fits [2:{0,1}]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%w: tensor<256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<f32>) {
    %w2 = stablehlo.custom_call @enzymexla_reshard_point(%w) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i])->([j]) {i=256, j=256}, custom>} : (tensor<256xf32>) -> tensor<256xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %r = stablehlo.reduce(%w2 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<256xf32>, tensor<f32>) -> tensor<f32>
    return %r : tensor<f32>
  }
}

// -----

// relieve_tie: b (8388624 bytes, axis 0) is summed into s, and a (4194304
// bytes, axis 1) negated into n. Main returns s and n, so both are held at
// every point. Every point overflows.
//  - A digit of b halves b at all four points, less the 4 bytes of partial
//    sums its all-reduce holds: main returns s through it, so the copy is
//    held at every point: relief 4 * 4194312 - 4 * 4 = 16777232.
//  - A digit of a halves a and n at all four points: relief
//    4 * 2097152 + 4 * 2097152 = 16777216.
// The two lie within the 1e-6 share, a tie. The estimated gain breaks it: a's
// digit adds no communication, b's adds the all-reduce, so axis 1 is taken
// although axis 0 relieves more and comes first in the fallback order.
// CHECK-LABEL: remark: relief of [] to 1000
// CHECK-NEXT: place 1:2 in new relief 16777216
// CHECK-NEXT: place 0:2 in 0 relief 16777232
// CHECK: unfit
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%b: tensor<2097156xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, %a: tensor<1048576xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<f32>, tensor<1048576xf32>) {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %s = stablehlo.reduce(%b init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<2097156xf32>, tensor<f32>) -> tensor<f32>
    %n = stablehlo.negate %a : tensor<1048576xf32>
    return %s, %n : tensor<f32>, tensor<1048576xf32>
  }
}

// -----

// relieve_unfit: a 4 KiB argument doubled and returned is held twice over,
// 8192 bytes, and at most two digits fit the mesh: 2048 bytes, above the
// capacity: violation 2 * 7192, then 2 * 3096, then 2 * 1048. Relief takes
// the two placements that relieve and reports unfit.
// CHECK-LABEL: remark: relief of [] to 1000
// CHECK-NEXT: place 0:2 in new relief 8192
// CHECK-NEXT: place 0:2 in new relief 4096
// CHECK-NEXT: unfit [2:{0} 2:{0}]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<1024xf32>) {
    %n = stablehlo.add %a, %a : tensor<1024xf32>
    return %n : tensor<1024xf32>
  }
}

// -----

// relieve_two_peaks: two chains run one after the other (axis 0 for the
// first, axis 3 for the second). Each broadcasts a scalar and doubles it
// twice into a 1600-byte tensor b, then squares b into e in one kernel. The
// broadcast and the first doubling are fused views (FusionViews.h), b is that
// kernel's buffer, and e is held into the next kernel, which reduces it. With
// the 4-byte scalars, among them r2, which main returns and so is held at
// every point, each chain holds 3212 to 3216 bytes at its first point and
// 1612 to 1616 at its second.
//  - A digit of axis 0 halves the first chain: relief 1600 + 616, less the
//    4-byte copy of the all-reduce summing r1's partial sums, which the
//    second chain's first point holds: 2212.
//  - One of axis 3 then halves the second: 1600 + 612, less 4 bytes at each
//    point still overflowing, the first point of each chain, for the copy of
//    r2's all-reduce, which main returns and so is held at every point: 2204.
//  - A second digit of each brings its first point under the target: 624,
//    then 616.
// Each step leaves the other chain's points at least as full as before, so a
// rule scoring the fullest point would take none of them.
// CHECK-LABEL: remark: relief of [] to 1000
// CHECK-NEXT: place 0:2 in new relief 2212
// CHECK-NEXT: place 3:2 in 0 relief 2204
// CHECK-NEXT: place 3:2 in new relief 624
// CHECK-NEXT: place 0:2 in 1 relief 616
// CHECK-NEXT: fits [2:{0,3} 2:{0,3}]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<f32>) -> (tensor<f32>) {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %b1v = stablehlo.broadcast_in_dim %x, dims = [] : (tensor<f32>) -> tensor<4x100xf32>
    %b1d = stablehlo.add %b1v, %b1v : tensor<4x100xf32>
    %b1 = stablehlo.add %b1d, %b1d : tensor<4x100xf32>
    %e1 = stablehlo.multiply %b1, %b1 : tensor<4x100xf32>
    %m1 = stablehlo.custom_call @enzymexla_reshard_point(%e1) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=4, j=100, k=100}, custom>} : (tensor<4x100xf32>) -> tensor<4x100xf32>
    %r1 = stablehlo.reduce(%m1 init: %zero) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x100xf32>, tensor<f32>) -> tensor<f32>
    %b2v = stablehlo.broadcast_in_dim %r1, dims = [] : (tensor<f32>) -> tensor<4x100xf32>
    %b2d = stablehlo.add %b2v, %b2v : tensor<4x100xf32>
    %b2 = stablehlo.add %b2d, %b2d : tensor<4x100xf32>
    %e2 = stablehlo.multiply %b2, %b2 : tensor<4x100xf32>
    %m2 = stablehlo.custom_call @enzymexla_reshard_point(%e2) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=4, j=100, k=100}, custom>} : (tensor<4x100xf32>) -> tensor<4x100xf32>
    %r2 = stablehlo.reduce(%m2 init: %zero) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x100xf32>, tensor<f32>) -> tensor<f32>
    return %r2 : tensor<f32>
  }
}

// -----

// relieve_margin: a 928-byte argument doubled and returned is held twice,
// 1856 bytes at each of two points. One digit halves both to 928, which meets
// the target of 1000; at memory-margin=0.1 the target is 900, and relief places
// a second digit.
// CHECK-LABEL: remark: relief of [] to 1000
// CHECK-NEXT: place 0:2 in new relief 1712
// CHECK-NEXT: fits [2:{0}]
// MARGIN: :[[@LINE+4]]:1: remark: relief of [] to 900
// MARGIN-NEXT: place 0:2 in new relief 1856
// MARGIN-NEXT: place 0:2 in new relief 56
// MARGIN-NEXT: fits [2:{0} 2:{0}]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<232xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<232xf32>) {
    %n = stablehlo.add %a, %a : tensor<232xf32>
    return %n : tensor<232xf32>
  }
}

// -----

// relieve_no_relief: on 2x3 devices a digit of axis 4 (the broadcast
// tensors' first dimension) takes the one mesh digit of 2 and halves the
// 16 KiB tensors: b, the first kernel's buffer, and e, held into the
// reduction. Relief is 16392 at the first kernel and 8208 at the reduction,
// 24600, yet two points still overflow. What remains placeable relieves
// nothing, such as axis 3's digit of 3, which shards only u (12 bytes), held
// in the last kernel alone, where nothing overflows, as main returns its sum
// v rather than u itself. So relief stops unfit rather than take it.
// ZERO: :[[@LINE+3]]:1: remark: relief of [] to 1000
// ZERO-NEXT: place 4:2 in new relief 24600
// ZERO-NEXT: unfit [2:{4}]
module {
  sdy.mesh @mesh = <["x"=2, "y"=3]>
  func.func @main(%x: tensor<f32>, %s: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<f32>) {
    %bv = stablehlo.broadcast_in_dim %s, dims = [0] : (tensor<4xf32>) -> tensor<4x1024xf32>
    %bd = stablehlo.add %bv, %bv : tensor<4x1024xf32>
    %b = stablehlo.add %bd, %bd : tensor<4x1024xf32>
    %e = stablehlo.multiply %b, %b : tensor<4x1024xf32>
    %b2 = stablehlo.custom_call @enzymexla_reshard_point(%e) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=4, j=1024, k=1024}, custom>} : (tensor<4x1024xf32>) -> tensor<4x1024xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %r = stablehlo.reduce(%b2 init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x1024xf32>, tensor<f32>) -> tensor<4xf32>
    %r2 = stablehlo.custom_call @enzymexla_reshard_point(%r) {sdy.sharding_rule = #sdy.op_sharding_rule<([i])->([j]) {i=4, j=4}, custom>} : (tensor<4xf32>) -> tensor<4xf32>
    %t = stablehlo.reduce(%r2 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
    %tx = stablehlo.add %t, %x : tensor<f32>
    %u0v = stablehlo.broadcast_in_dim %tx, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %u0d = stablehlo.add %u0v, %u0v : tensor<3xf32>
    %u0 = stablehlo.add %u0d, %u0d : tensor<3xf32>
    %u = stablehlo.multiply %u0, %u0 : tensor<3xf32>
    %v = stablehlo.reduce(%u init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<f32>
    return %v : tensor<f32>
  }
}
