// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=alphabet widen-rounds=2" %s 2> %t >/dev/null
// RUN: FileCheck --check-prefix=GATHERED %s < %t
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=alphabet widen-rounds=2 tables=check" %s 2> %t.check >/dev/null
// RUN: diff %t %t.check
// RUN: awk '/ guide store: shape / { for (i = 1; i <= NF; i++) { if ($i == "degree") p = $(i + 1); if ($i == "cap") cap = $(i + 1); if ($i == "layouts") total = $(i + 1); if ($i == "own") own = $(i + 1); if ($i == "gathered") gathered = $(i + 1) } match($0, / in \[[^]]*\]/); split(substr($0, RSTART + 5, RLENGTH - 6), lin, " "); match($0, / out \[[^]]*\]/); split(substr($0, RSTART + 6, RLENGTH - 7), lout, " ") } / embedded [0-9]+: layouts / { q = $2; sub(":", "", q); degrees = degrees " " q; parts += $NF } / embedded [0-9]+ member / { if (++members[$2] > most) most = members[$2]; key = NR; maps[key] = 1; for (i = p - $2 + 1; i <= p; i++) maps[key] *= i; reprice = $NF + 0 } / placement \[/ { placed[key]++; if ($NF + 0 < reprice) cheaper++ } / layout \[/ { listed++; match($0, /\[[^]]*\]/); split(substr($0, RSTART + 1, RLENGTH - 2), entry, " "); dashes = 0; for (d = 1; d <= p; d++) if (entry[d] == "-") dashes++; if ($(NF - 1) == "embedded") { if (dashes != p - $NF) badEmbedded++ } else if ($NF == "gathered") { onIn = 1; onOut = 1; for (d = 1; d <= p; d++) if (entry[d] != "-") { if (entry[d] != lin[d]) onIn = 0; if (entry[d] != lout[d]) onOut = 0 } if (dashes > cap || (!onIn && !onOut)) badGathered++ } else if (dashes) replicatedOwn++ } END { for (k in maps) if (placed[k] != maps[k]) badPlacements++; print "degree", p, "cap", cap, "layouts", total, "listed", listed, "embedded" degrees, "most", most + 0, "bad placements", badPlacements + 0, "cheaper", cheaper + 0, "covered", (own + parts + gathered >= total), "bad embedded", badEmbedded + 0, "bad gathered", badGathered + 0, "replicated own", replicatedOwn + 0 }' %t | FileCheck %s

// A 16-point fft on a 2x2x2 mesh holding positions on all three mesh digits
// at both ends: degree 3, so by default (cap 3) its guide alphabet embeds
// degrees 1 and 2. The checks are properties of the alphabet, independent of
// its exact layouts:
// - every layout is listed once with the part that gave it, and the parts
//   together are at least the alphabet;
// - each embedded degree q gives at most `embedded` (4) members, each
//   re-pricing equal term by term (the pass fails otherwise) and ranked no
//   dearer than any of its 3!/(3 - q)! placements, and its layouts replicate
//   exactly 3 - q mask digits;
// - every gathered layout replicates at most `cap` mask digits and equals
//   one of the unit's ends elsewhere;
// - the own layouts replicate nothing, as neither end does.
// Both ends hold a position on every mask digit, so the gathered ends are
// every nonempty subset of the 3 mask digits replicated, 7 per end, less the
// fully replicated layout the ends share: 13.
// Under tables=check every ranked run and every run table is priced from the
// shared run columns and on the unit's own probes, failing on any
// difference, and the print is the default's to the byte.
// GATHERED: guide store: shape 0 degree 3 cap 3 layouts {{[1-9][0-9]*}} own {{[1-9][0-9]*}} gathered 13
// CHECK: degree 3 cap 3 layouts [[LAYOUTS:[1-9][0-9]*]] listed [[LAYOUTS]] embedded 1 2 most {{[1-4]}} bad placements 0 cheaper 0 covered 1 bad embedded 0 bad gathered 0 replicated own 0

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @c16(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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
}
