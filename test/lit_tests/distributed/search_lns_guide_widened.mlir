// A batched 8-point fft on a 2x2x2 mesh with two link classes, whose unit's
// guide budget (twice its unreplicated tile) is smaller than what some of its
// contracts hand it, and whose mask frontiers at some budgets have no member.
// Under unit-plans=guide the budget is floored at the contract's ends and
// widened while the frontier is empty, so every unit is priced.

// unsharded: the nothing-sharded plan hands the unit its whole tensor, above
// twice its tile. The floor lets the unit hold it, so its frontier has a plan
// without widening, and its events are printed.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none binding=none events=true unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNSHARDED
// UNSHARDED: remark: guide units: prices 1 widened 0
// UNSHARDED: remark: events{{$}}
// UNSHARDED-NEXT: event 0: kernel step 1 term 0
// UNSHARDED: remark: events match the sum of parts

// widened: with logical axes 2 and 4 on mesh digits 0 and 1, the unit's
// frontier within its budget has no member; doubling the budget finds one,
// and its events are printed.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;4 binding=0,1 events=true unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WIDENED
// WIDENED: remark: guide units: prices {{[0-9]+}} widened {{[1-9][0-9]*}}
// WIDENED: remark: events{{$}}
// WIDENED: kernel step 1 term
// WIDENED: remark: events match the sum of parts

// search: the search widens where it must and calls no plan infeasible.
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=widened" --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide frontier-check=true part-cache=check search-rollouts=20" %s -o /dev/null
// RUN: sed -n 's/.*"infeasible":\([0-9]*\),.*"units":{[^}]*"widened":\([0-9]*\)}.*/\1 \2/p' %t.dir/widened-*/Main/info.json | awk '{ print "infeasible", $1, "widened", ($2 > 0 ? "some" : "none") }' | FileCheck %s --check-prefix=SEARCH
// SEARCH: infeasible 0 widened some

func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
