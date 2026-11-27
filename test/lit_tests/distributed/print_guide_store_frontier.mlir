// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 order=forward links=true" %s 2> %t.forward >/dev/null
// RUN: FileCheck %s < %t.forward
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 order=forward links=true prune=check" %s 2> %t.check >/dev/null
// RUN: diff %t.forward %t.check
// RUN: awk '/ guide store: frontier / { units++; for (i = 1; i <= NF; i++) { if ($i == "frontier") key = $(i + 1); if ($i == "built") built = $(i + 1); if ($i == "budget") budget = $(i + 1); if ($i == "cap") cap = $(i + 1); if ($i == "solves") solves = $(i + 1) } if (built == 1) { builds++; if (solves < 2 || solves > 4) outside++ } else if (solves != 0) again++ } $1 == "member" { members++; for (i = 1; i <= NF; i++) { if ($i == "replication") replication = $(i + 1); if ($i == "bytes") bytes = $(i + 1); if ($i == "plan") plan = $(i + 1) } if (bytes + 0 > budget + 0 || replication + 0 > cap + 0) over++; if ((key, plan) in seen) repeated++; seen[key, plan] = 1 } END { print "units", units, "builds", builds, "members", members + 0, "solves outside 2 to 4", outside + 0, "solved again", again + 0, "over budget", over + 0, "repeated", repeated + 0 }' %t.forward | FileCheck --check-prefix=PROPERTIES %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 order=reverse links=true" %s 2> %t.reverse >/dev/null
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 order=reverse links=true relayout-key=check" %s 2> %t.relayout >/dev/null
// RUN: diff %t.reverse %t.relayout
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 order=reverse links=true tables=check" %s 2> %t.tables >/dev/null
// RUN: diff %t.reverse %t.tables
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 order=reverse links=true term-key=check" %s 2> %t.term >/dev/null
// RUN: diff %t.reverse %t.term
// RUN: awk '$1 == "totals" { for (i = 1; i <= NF; i++) { if ($i == "run-keys") keys = $(i + 1); if ($i == "columns-reused") reused = $(i + 1) } if (!first) first = keys } END { print "run keys after the first frontier", keys - first, "columns reused", (reused > 0 ? "some" : "none") }' %t.forward | FileCheck --check-prefix=RUN-KEYS %s
// RUN: awk '/ guide store: frontier / { for (i = 1; i <= NF; i++) if ($i == "frontier") key = $(i + 1); if ($0 ~ / built 1 /) { sub(/.* cap /, "cap "); print key, $0 } } $1 == "key" || $1 == "setting" || $1 == "member" { print key, $0 }' %t.forward | sort > %t.forward.members
// RUN: awk '/ guide store: frontier / { for (i = 1; i <= NF; i++) if ($i == "frontier") key = $(i + 1); if ($0 ~ / built 1 /) { sub(/.* cap /, "cap "); print key, $0 } } $1 == "key" || $1 == "setting" || $1 == "member" { print key, $0 }' %t.reverse | sort > %t.reverse.members
// RUN: diff %t.forward.members %t.reverse.members
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=price level=1 rounds=1 samples=0 widen-rounds=1 tile-doublings=1" %s 2> %t.price >/dev/null
// RUN: awk 'FNR == NR { if (/ guide store: shape /) unit++; if ($1 == "level" && $2 == 1 && $3 == "cost") level1[unit] = $4; next } / guide store: frontier / { frontierUnit++ } $1 == "member" && $4 == 0 { compared++; expected = level1[frontierUnit]; difference = $6 - expected; if (difference < 0) difference = -difference; if (difference > 1e-6 * (expected > 1 ? expected : 1)) differ++ } END { print "compared", compared + 0, "differ", differ + 0 }' %t.price %t.forward | FileCheck --check-prefix=MEDIAN %s

// Mask frontiers of three 16-point ffts on a 2x2x2 mesh whose three axes
// have different links, within twice each unit's tile (one replicated mask
// digit). @renamed_axes is @own_axes with its first and last mesh axes
// swapped, so the two share a key; @other_ends has other ends. The checks
// are properties, independent of the plans: every member's summary price
// equals its plan's price term by term (the pass fails otherwise).

// Under prune=check every solve fails unless the pruned and unpruned DPs
// agree at every state, and the print is the default's to the byte. Under
// relayout-key=check every solve fails unless each relayout prices and plans
// alike by pattern and by its own tensors, and the print is the default's
// too. It runs in reverse order: there @other_ends solves first and
// @renamed_axes, not @own_axes, builds key 0's frontier, and those two share
// relayout contexts but order their mask digits differently, so a pattern
// indexed by mask-digit order instead of by mesh digit fails it. Under
// tables=check every table and ranking fails unless its run prices from the
// shared run columns are those the unit prices on its own probes, and the
// print is the default's too; there @renamed_axes, solving on its canonical
// slots, orders its mask digits unlike the run columns' mesh-digit order.
// Under term-key=check every term priced from another assignment with its
// canonical key is priced at its own assignment too, the solve failing on
// any difference, and the print is the default's.

// The three units share one run key, since they differ only in their ends
// and in which mesh digits hold which positions; the guide store's stand-ins
// add their own. So the second frontier's build, of @other_ends, adds no run
// key, and some tables and rankings read runs that earlier ones priced.
// RUN-KEYS: run keys after the first frontier 0 columns reused some

// The first unit of a key builds its frontier; the second, on other axes,
// finds it and solves nothing.
// CHECK-LABEL: remark: guide store: frontier 0 built 1 budget {{[0-9]+}} cap 1 solves
// CHECK: key cap 1
// CHECK-LABEL: remark: guide store: frontier 0 built 0 budget {{[0-9]+}} cap 1 solves 0
// CHECK-LABEL: remark: guide store: frontier 1 built 1 budget {{[0-9]+}} cap 1 solves

// A build solves the median link and up to two distinct draws, keeps every
// member within the budget and the cap, and no plan twice.
// PROPERTIES: units 3 builds 2 members {{[1-9][0-9]*}} solves outside 2 to 4 0 solved again 0 over budget 0 repeated 0

// Reversed, @renamed_axes builds the first key's frontier on its own axes.
// The two orders print the same frontiers (key, settings on the key's
// anonymous axes, members), so a frontier is a function of its key alone,
// whichever unit solved it.

// The median link's member is the store's level-1 price of the solving unit
// at the median link within the same budget.
// MEDIAN: compared 2 differ 0

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2] {axis_bandwidths = [1.0e10, 2.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 3.0e-6]}
func.func @own_axes(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
func.func @renamed_axes(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 3, 2, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 3, 2, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3, 2, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 3, 2, 1]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
func.func @other_ends(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 3, 2, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 3, 2, 1]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
