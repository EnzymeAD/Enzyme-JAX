// RUN: enzymexlamlir-opt --split-input-file --verify-each --mlir-print-op-on-diagnostic=false --distributed-print-guide-store="stage=charges rounds=1 samples=0 widen-rounds=1" %s 2> %t >/dev/null
// RUN: FileCheck --check-prefix=EXACT %s < %t
// RUN: FileCheck --check-prefix=BASE %s < %t
// RUN: FileCheck --check-prefix=DEGREE1 %s < %t
// RUN: FileCheck --check-prefix=SLICE %s < %t
// RUN: FileCheck --check-prefix=TILE %s < %t
// RUN: FileCheck --check-prefix=EMPTY %s < %t
// RUN: FileCheck --check-prefix=SEEDS %s < %t
// RUN: FileCheck --check-prefix=LINKS-MEDIAN %s < %t
// RUN: enzymexlamlir-opt --split-input-file --verify-each --mlir-print-op-on-diagnostic=false --distributed-print-guide-store="stage=family samples=0" %s 2>&1 >/dev/null | FileCheck --check-prefix=FAMILY %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --mlir-print-op-on-diagnostic=false --distributed-print-guide-store="stage=charges rounds=1 samples=0 widen-rounds=1 own-links=true" %s 2> %t.own >/dev/null
// RUN: FileCheck --check-prefix=LINKS-OWN %s < %t.own
// RUN: enzymexlamlir-opt --split-input-file --verify-each --mlir-print-op-on-diagnostic=false --distributed-print-guide-store="stage=charges rounds=1 samples=0 widen-rounds=1 order=reverse" %s 2> %t.reverse >/dev/null
// RUN: grep -E "^ +(cell|estimate) " %t > %t.forward.cells
// RUN: grep -E "^ +(cell|estimate) " %t.reverse > %t.reverse.cells
// RUN: diff %t.forward.cells %t.reverse.cells

// The charge store read through `stage=charges`: 16-point ffts whose
// witnesses are the guide store's level-1 plans of the seed family's masks.
// Its remarks for one input end with a `totals` line, which the checks below
// use to find each input's units.
//
// The first three inputs set every link to 10 bytes/ns and 2000 ns per round,
// the launch to 1000 ns and memory to 100 bytes/ns, so a charge of l launches,
// r rounds and b bytes takes 1000 l + 2000 r + 0.1 b ns (memory, 0.02 b, never
// binds). A relayout term rounds each step's transfer to whole nanoseconds;
// the estimate doesn't.

// A unit whose mask is a seed's ([2 3] -> [1 0]) on a mesh of one physical
// axis reads exactly its witness. Its relayout launches once, and cells 2->1
// and 3->0 each carry half that launch, one of its two rounds and 16 of its 32
// bytes: 1000 + 2 * 2000 + 32 * 0.1 = 5003.2, the witness's 5003 before
// rounding. The other seed with the same input entries ([2 3] -> [2 3]) has
// other cells, so cells keyed by their input entry alone would mix the two.
// EXACT: remark: guide store: charges shape 0 degree 2 tile 32 witnesses 4
// EXACT: witness [2 3] -> [1 0] tile 32 kernel {{[0-9.]+}} relayouts 5003.000 unshared-launches 0
// EXACT-NEXT: digit 0 cell 2->1 launches 0.5 rounds 1 bytes-per-tile-byte 0.5
// EXACT-NEXT: digit 1 cell 3->0 launches 0.5 rounds 1 bytes-per-tile-byte 0.5
// EXACT: witness [2 3] -> [2 3]
// EXACT-NEXT: digit 0 cell 2->2 launches 1 rounds 2 bytes-per-tile-byte 1
// EXACT: cell 0 2->1 seen launches 0.5 rounds 1 bytes 16 link class 0
// EXACT-NEXT: cell 1 3->0 seen launches 0.5 rounds 1 bytes 16 link class 0
// EXACT-NEXT: estimate kernel {{[0-9.]+}} exposed 5003.200

// The same shape with cells no witness has (2->0, 3->1), the input's second
// unit: each is F times its base case, a degree-1 solve of (launches 1,
// rounds 1, 0.5 bytes per tile byte). F is the witnessed communication over
// its cells' base cases, both at the witnesses' tile of 32 bytes:
// - witnessed: 2 * (1000 + 4000 + 3.2) for [0 1] -> [0 1] and again for
//   [2 3] -> [2 3], (2500 + 6000 + 4.8) + (1500 + 4000 + 3.2) for
//   [0 1] -> [3 2], 2 * (500 + 2000 + 1.6) for [2 3] -> [1 0]: 39024;
// - base cases: 0->0, 1->1, 1->2, 2->2 and 3->3 at 2000 + 4000 + 3.2,
//   0->3 at 3000 + 6000 + 4.8, 2->1 and 3->0 at 1000 + 2000 + 1.6: 45024;
// so F = 39024 / 45024 = 0.866738, and the estimate is
// F * 2 * (1000 + 2000 + 16 * 0.1) = 5203.2.
// BASE: remark: guide store: charges shape 0 degree 2 tile 32 witnesses 4 factor 0.866738
// BASE: remark: guide store: charges shape 0 degree 2 tile 32 witnesses 4 factor 0.866738
// BASE-NEXT: base 2->0 tile 64 relayouts 3003.000 launches 1 rounds 1 bytes-per-tile-byte 0.5
// BASE-NEXT: base 3->1 tile 64 relayouts 3003.000 launches 1 rounds 1 bytes-per-tile-byte 0.5
// BASE-NEXT: cell 0 2->0 base launches 0.866738 rounds 0.866738 bytes 13.8678 link class 0
// BASE-NEXT: cell 1 3->1 base launches 0.866738 rounds 0.866738 bytes 13.8678 link class 0
// BASE-NEXT: estimate kernel {{[0-9.]+}} exposed 5203.200

// On one mesh digit, a cell no degree-1 seed has (3->-, a gather) reads its
// own degree-1 solve: F is 1, as every witnessed cell is its own base case,
// and the estimate 2 * 1000 + 2 * 2000 + 96 * 0.1 = 6009.6 is the base case's
// 6009 before rounding. The input's totals count each degree-1 stand-in solved
// once: the four seeds, which are their own cells' base cases, and the two
// cells no seed has (this one and SLICE's).
// DEGREE1: remark: guide store: charges totals
// DEGREE1: remark: guide store: charges shape 0 degree 1 tile 64 witnesses 4 factor 1 kernel-per-tile-byte
// DEGREE1: base 3->- tile 64 relayouts 6009.000 launches 2 rounds 2 bytes-per-tile-byte 1.5
// DEGREE1-NEXT: cell 0 3->- base launches 2 rounds 2 bytes 96 link class 0
// DEGREE1-NEXT: estimate kernel {{[0-9.]+}} exposed 6009.600
// DEGREE1: remark: guide store: charges totals readings 1 witnesses 6 base-cases 6 solves 6 reads 2

// On the same mesh digit, a unit holding nothing at its input and a position
// at its output (-->0): its plan's relayout launches once, one round and 32
// bytes, 1000 + 2000 + 32 * 0.1 = 3003.2, the base case's 3003 before
// rounding. A step that moves nothing pays no launch.
// SLICE: remark: guide store: charges totals
// SLICE: remark: guide store: charges shape 0 degree 1 tile 64
// SLICE: remark: guide store: charges shape 0 degree 1 tile 64
// SLICE-NEXT: base -->0 tile 64 relayouts 3003.000 launches 1 rounds 1 bytes-per-tile-byte 0.5
// SLICE-NEXT: cell 0 -->0 base launches 1 rounds 1 bytes 32 link class 0
// SLICE-NEXT: estimate kernel {{[0-9.]+}} exposed 3003.200

// A 4x16 fft whose batch holds one mesh digit has degree 1 and half the tile
// of its degree's witnesses (128 bytes against 256): its kernel is half
// theirs, 0.634844 * 128 = 81.26 against 162.52, and its cell's bytes are
// 0.5 * 128 = 64.
// TILE: remark: guide store: charges totals
// TILE: remark: guide store: charges totals
// TILE: remark: guide store: charges shape 0 degree 1 tile 128 witnesses 4 factor 1 kernel-per-tile-byte 0.634844
// TILE-NEXT: witness [0] -> [0] tile 256 kernel 162.520
// TILE: cell 0 3->0 seen launches 1 rounds 1 bytes 64 link class 1
// TILE-NEXT: estimate kernel 81.260 exposed 3006.400

// Its batch on every mesh digit leaves no mask: one witness, the degree-0
// stand-in holding the whole tensor (512 bytes), no charge, and the kernel at
// the unit's tile: 30.72 * 128 / 512 = 7.68.
// EMPTY: remark: guide store: charges totals
// EMPTY: remark: guide store: charges totals
// EMPTY: remark: guide store: charges shape 0 degree 0 tile 128 witnesses 1 factor 1 kernel-per-tile-byte 0.06
// EMPTY-NEXT: witness [] -> [] tile 512 kernel 30.720 relayouts 0.000 unshared-launches 0
// EMPTY-NEXT: estimate kernel 7.680 exposed 0.000

// The witnesses of degree 2 are the seed family's masks, as `stage=family`
// lists them for the same unit, the last of its seven remarks.
// SEEDS: remark: guide store: charges totals
// SEEDS: remark: guide store: charges totals
// SEEDS: remark: guide store: charges totals
// SEEDS: remark: guide store: charges shape 0 degree 2 tile 32 witnesses 4
// SEEDS-NEXT: witness [0 1] -> [0 1]
// SEEDS: witness [0 1] -> [3 2]
// SEEDS: witness [2 3] -> [1 0]
// SEEDS: witness [2 3] -> [2 3]
// SEEDS-NOT: witness
// SEEDS: remark: guide store: charges totals readings 1 witnesses 12 base-cases 8 solves 12 reads 1
// FAMILY-COUNT-6: remark: guide store: shape
// FAMILY: remark: guide store: shape 0 degree 2 positions 4
// FAMILY: family 2 in [0 1] out [0 1]
// FAMILY-NEXT: family 2 in [0 1] out [3 2]
// FAMILY-NEXT: family 2 in [2 3] out [1 0]
// FAMILY-NEXT: family 2 in [2 3] out [2 3]
// FAMILY-NOT: family

// Two links (axis 0: 10 bytes/ns, 1000 ns per round; axis 1: 30 bytes/ns,
// 2000 ns) and the default launch of 5000 ns. Each cell carries one launch,
// one round and 16 bytes. At the median link (20 bytes/ns, 1500 ns) the
// estimate is 2 * 5000 + 2 * 1500 + 32 / 20 = 13001.6; on each mesh digit's
// own link it is 2 * 5000 + 1000 + 16 / 10 + 2000 + 16 / 30 = 13002.133. The
// kernel is the same.
// LINKS-MEDIAN: remark: guide store: charges totals
// LINKS-MEDIAN: remark: guide store: charges totals
// LINKS-MEDIAN: remark: guide store: charges totals
// LINKS-MEDIAN: cell 0 2->1 seen launches 1 rounds 1 bytes 16 link class 0
// LINKS-MEDIAN-NEXT: cell 1 3->0 seen launches 1 rounds 1 bytes 16 link class 1
// LINKS-MEDIAN-NEXT: estimate kernel 0.641 exposed 13001.600
// LINKS-OWN: remark: guide store: charges totals
// LINKS-OWN: remark: guide store: charges totals
// LINKS-OWN: remark: guide store: charges totals
// LINKS-OWN: cell 0 2->1 seen launches 1 rounds 1 bytes 16 link class 0
// LINKS-OWN-NEXT: cell 1 3->0 seen launches 1 rounds 1 bytes 16 link class 1
// LINKS-OWN-NEXT: estimate kernel 0.641 exposed 13002.133

// `order=reverse` reads @base before @exact, so the witness lines move to
// @base's remark; the cells and estimates print the same.

!p0 = !distributed.physical_comm_axis<4, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0] {axis_bandwidths = [1.0e10], axis_latencies = [2.0e-6], launch_latency = 1.0e-6, device_mem_bandwidth = 1.0e11}
// A seed mask on one physical axis of extent 4 (EXACT, ORDER).
func.func @exact(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh : !p0
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// Two cells no witness has, on the same axis (BASE, ORDER).
func.func @base(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh : !p0
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 3, 2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 3, 2]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

!p0 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0] {axis_bandwidths = [1.0e10], axis_latencies = [2.0e-6], launch_latency = 1.0e-6, device_mem_bandwidth = 1.0e11}
// A gather on a mesh of one mesh digit (DEGREE1).
func.func @degree_one(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh : !p0
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 6, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 6, 7]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// A slice into a position on the same mesh digit (SLICE).
func.func @slice(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh : !p0
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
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
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f7 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 6, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 6, 7]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1] {axis_bandwidths = [1.0e10, 1.0e10], axis_latencies = [2.0e-6, 2.0e-6], launch_latency = 1.0e-6, device_mem_bandwidth = 1.0e11}
// A 4x16 fft with its batch on mesh axis 0 (TILE).
func.func @tile(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 1], [7, 8, 9, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<4x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 1], [7, 8, 9, 5]] : unreduced_axes = []>]>} : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
// Its batch on both mesh axes (EMPTY).
func.func @empty(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f1 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [6, 7, 8, 9]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<4x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [6, 7, 8, 9]] : unreduced_axes = []>]>} : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
// print_guide_store_pool_links.mlir's two-link mesh (SEEDS, LINKS).
func.func @links(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
