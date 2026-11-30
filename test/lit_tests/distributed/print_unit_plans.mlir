// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-unit-plans %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-unit-plans --distributed-manifest-units=unit-plans=fixed --distributed-print-kernel-costs=unit-plans=fixed %s 2>&1 >/dev/null | FileCheck %s --check-prefix=MANIFEST

// Each derivation unit's fixed plan: the contract its bound slots give its fft
// as a string on the refined key's axes, the base string if it dominates it
// and places, else the first frontier string dominating it, and the
// materialized terms with the contract's mesh digits placed on them, each
// priced. Each term's tensors are stored as their canonical local tile: one
// local dimension per dimension of the term's tensor, holding its unheld
// digits, printed after `local` as the local extents. A placement lists each
// dimension's digit extents, a held digit suffixed @<mesh digit>; a term's
// dimensions are its role dimensions, then one per batch digit it carries,
// then the unit's own batch dimensions.

// A 64-point fft whose input digit c0(16) is bound finer than the chosen
// string's piece, as 2*2*4 with the two major digits held: the key is refined
// to the contract's digits, so the contract holds two key axes. The held
// digits ride the first dft as batch, the first relayout top-aligns them on its
// output, and later relayouts gather everything onto the contract's local
// output.
// CHECK-LABEL: remark: unit plan: contract 0:[L=2], 1:[c0=2], 2:[c1=2], 3:[L=4], 4:[L=2], 5:[L=2], 6:[L=32] overlaps c0/c1 chose 0:{{.*}} cost 42023.244{{$}}
// CHECK-NEXT: term 0 dft: (2)(2@0)(2@1)(4)(2) -> (2)(2@0)(2@1)(4)(2) local 2x1x1x4x2 -> 2x1x1x4x2 cost 0.256{{$}}
// CHECK: term 2 relayout: (2)(2@0 2@1)(4)(2) -> (2@0)(2 2@1)(4)(2) local 2x1x4x2 -> 1x2x4x2 cost 6001.000{{$}}
// CHECK: term 13 twiddle: (2 2@1 8)(2@0) -> (2 2@1 8)(2@0) local 16x1 -> 16x1 cost 1.737{{$}}
// CHECK-NEXT: term 14 relayout: (2 2@1 8)(2@0) -> (32)(2) local 16x1 -> 32x2 cost 12008.000{{$}}
// The last dft is priced at its canonical tile, whatever local order the
// contract gives its output. Its price is its kernel's: the dft's 1.024 and a
// glue transpose of its 64 complex<f32> (1024 bytes moved, 0.341 ns), which
// puts the transformed dimension ahead of the batch the relayout hands it
// first.
// CHECK-NEXT: term 15 dft: (2)(32) -> (2)(32) local 2x32 -> 2x32 cost 1.365{{$}}

// Manifested, each term other than a relayout is a term kernel, one local
// run, that costs what its unit term does. The first dft's and the first
// twiddle's glue is reshapes alone. The second dft's kernel also transposes
// its 16 complex<f32>, 0.085 ns on top of the dft's own 0.256.
// MANIFEST: term 0 dft: {{.*}} cost [[DFT:[0-9.]+]]{{$}}
// MANIFEST-NEXT: term 1 twiddle: {{.*}} cost [[TWIDDLE:[0-9.]+]]{{$}}
// MANIFEST: term 3 dft: {{.*}} cost 0.341{{$}}
// MANIFEST-NOT: remark: kernel cost
// MANIFEST: remark: kernel cost [[DFT]] slots
// MANIFEST-NOT: remark: kernel cost
// MANIFEST: remark: kernel cost [[TWIDDLE]] slots
// MANIFEST-NOT: remark: kernel cost
// MANIFEST: remark: kernel cost 0.341 slots
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft64_finer_contract(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p0, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p1, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<4><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 32 : <32>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<32><32, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<32>, 32, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<4>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<32>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}

// -----

// A 4x8 fft, length [8], with its batch dimension held by mesh digit 1 and an
// input digit by mesh digit 0. The batch is peeled from the key, so it isn't in
// the contract string, and every term carries it as its last dimension. The
// unit costs the sum of its terms (0.171 + 0.617 + 6001 + 0.171 + 0.873 + 6001
// + 0.427), dominated by the two relayouts that move mesh digit 0.
// - A dft's price includes its kernel's glue transposes, which move the batch
//   dimension from the contract's first place to the term's last and back: one
//   of its 8 complex<f32> (0.043 ns) on the operand of each of the first two,
//   and one each way of the last one's 16 (0.171 ns).
// - Each relayout is one all-to-all over the size-2 axis of that digit: the
//   launch latency (5000 ns) plus one round (1000 ns), plus the transfer of the
//   half of the 16 local complex<f32> elements (128 B) that moves, 64 B at the
//   mesh's 50 B/ns port bandwidth (1.28 ns, rounded to 1 ns): 6001 ns.
// CHECK-LABEL: remark: unit plan: contract 0:[L=2], 1:[c0=2], 2:[L=2], 3:[L=2], 4:[L=4] chose 0: {{.*}} cost 12004.259{{$}}
// CHECK-NEXT: term 0 dft: (2)(2@0)(2)(2@1 2) -> (2)(2@0)(2)(2@1 2) local 2x1x2x2 -> 2x1x2x2 cost 0.171{{$}}
// CHECK-NEXT: term 1 twiddle: {{.*}} local 2x1x2x2 -> 2x1x2x2 cost 0.617{{$}}
// CHECK-NEXT: term 2 relayout: {{.*}} local 2x1x2x2 -> 1x2x2x2 cost 6001.000{{$}}
// CHECK-NEXT: term 3 dft: {{.*}} cost 0.171{{$}}
// CHECK-NEXT: term 4 twiddle: {{.*}} local 2x2x2 -> 2x2x2 cost 0.873{{$}}
// CHECK-NEXT: term 5 relayout: {{.*}} local 2x2x2 -> 4x2x2 cost 6001.000{{$}}
// CHECK-NEXT: term 6 dft: (2)(4)(2@1 2) -> (2)(4)(2@1 2) local 2x4x2 -> 2x4x2 cost 0.427{{$}}
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_batch_and_input(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// The same fft with its output held and its input local: the last relayout's
// output takes the contract output's holding, which the last dft carries.
// CHECK-LABEL: remark: unit plan: contract 0:[L=2], 1:[L=2], 2:[L=2], 3:[L=2], 4:[c0=2], 5:[c1=2] overlaps c0/c1 chose 0:
// CHECK: term 5 relayout: (2)(2)(2)(4) -> (2@0)(2)(2@1)(4) local 2x2x2x4 -> 1x2x1x4
// CHECK-NEXT: term 6 dft: (2)(2@0)(2@1)(4) -> (2)(2@0)(2@1)(4) local 2x1x1x4 -> 2x1x1x4
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_output(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// A 64-point fft on the 16-device mesh, whose axes are extent 4: the input
// holds two 4-digits (mesh axes 0 and 1) and the output holds mesh axis 1. The
// contract line shows the contract as read, with the held digits of extent 4.
// The plan is placed on the prime mesh, so each axis is two mesh digits (0, 1
// and 2, 3), each held digit is two radix-2 digits, and the first relayout
// keeps all four held digits on its radix-2 output (priced, not gathered).
// The module's logging attribute makes a gathered digit report itself.
// CHECK-NOT: gathers
// CHECK-LABEL: remark: unit plan: contract 0:[L=4], 1:[c0=4], 2:[c1=4], 3:[L=4], 4:[L=4], 5:[c1=4]
// CHECK: term 0 dft: (2)(2)(2@0)(2@1)(2@2)(2@3) ->
// CHECK: term 2 relayout: {{.*}} -> {{.*}}(2@0){{.*}}(2@1){{.*}}(2@2){{.*}}(2@3){{.*}}
// The last dft's output holds the two digits of mesh axis 1.
// CHECK: term 15 dft: {{.*}} -> (2)(2)(2)(2)(2@2)(2@3)
!p0 = !distributed.physical_comm_axis<4, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
module attributes {distributed.logging_root = "/dev/null"} {
distributed.PhysicalMesh @mesh16 device_target "cpu" axes [!p0, !p1]
func.func @fft64_extent4_digits(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh16 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p0, 4, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p1, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<4><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l4 = distributed.DeviceLocalAxis 4 : <4>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<4><4, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[3, 4, 2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<4>, %s4 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4, 2]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// A 16x16 fft whose input holds mesh axis 0 (two prime digits) in its first
// dimension. At term 10 the relayout's output has no free atom of extent 2 for
// the held digits, only free composite atoms (an 8 and a 16). Both digits land
// on pieces of the 8, which is cut twice, and the 16 stays whole; no digit is
// gathered. The module's logging attribute makes a gathered digit report
// itself.
// CHECK-NOT: gathers
// CHECK-LABEL: remark: unit plan: contract 0:[c0=4], 1:[L=4], 2:[L=16], 3:[L=16], 4:[L=16]
// CHECK: term 10 relayout: (2@0 2 4)(2 4 2@1) -> (2 2@1 2@0 2)(16)
!p0 = !distributed.physical_comm_axis<4, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
module attributes {distributed.logging_root = "/dev/null"} {
distributed.PhysicalMesh @mesh16 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_composite_free_atoms(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh16 : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l2 = distributed.DeviceLocalAxis 16 : <16>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<16><16, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %l3 = distributed.DeviceLocalAxis 16 : <16>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<16><16, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %l4 = distributed.DeviceLocalAxis 16 : <16>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<16><16, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<16>, %s3 : !axis.factor_group<16>, %s4 : !axis.factor_group<16>) {
  ^bb0(%arg: tensor<16x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16, 16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>]>} : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}

// -----

// A fully local 4x8 fft, length [4, 8]: the base string admits the contract,
// so the plan is the operator itself: one dft term.
// CHECK-LABEL: remark: unit plan: contract {{.*}} chose base: {{.*}} by base cost {{[0-9.]+}}{{$}}
// CHECK-NEXT: term 0 dft: (4)(8) -> (4)(8) local 4x8 -> 4x8 cost {{[0-9.]+}}{{$}}
// CHECK-NOT: term 1
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_local_base_string(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<8><8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [4, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// A 4x8 fft, length [8], whose batch dimension is held by mesh digit 1 and
// whose transformed dimension is local: the batch is peeled, so the base
// string admits the contract and the held batch rides the one dft term.
// CHECK-LABEL: remark: unit plan: {{.*}} chose base: {{.*}}
// CHECK-NEXT: term 0 dft: (8)(2@1 2) -> (8)(2@1 2) local 8x2 -> 8x2 cost {{[0-9.]+}}{{$}}
// CHECK-NOT: term 1
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft_held_batch_base_string(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// A 4x8 fft, length [8], whose batch dimension is held by mesh digit 1 in the
// input and by mesh digit 0 in the output, with the transformed dimension
// local. Dominance ignores peeled batch axes, so the base string dominates, but
// its one dft term can't move a held digit. The plan is fixed and cost-blind,
// so the batch regather takes a derived string instead of the base string.
// CHECK-LABEL: remark: unit plan: contract
// CHECK-NOT: chose base
// CHECK-SAME: chose {{[0-9]+}}:
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft_batch_gather_derived_string(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %fm0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%fm0 : !axis.axis_factor<!p0, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 8 : <8>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<8><8, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}

