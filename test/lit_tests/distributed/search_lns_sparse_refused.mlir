// A mask the fixed plan refuses is priced under unit-plans=sparse. The input
// is an affine scan of 16 rows (print_sparse_derivation_first.mlir's), written
// as a distributed.Term since no StableHLO op derives to a scan. No fixed
// plan holds the scanned axis's digits, while the sparse deriver finds a
// derivation that does (a tree of scans and their totals).

// solve: sharding the scanned axis on the first mesh digit, the fixed plan
// refuses the unit and the sparse deriver prices it.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIXED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE
// FIXED: remark: events infeasible: kernel at {{.*}} can't be priced: {{.*}}no derivation of scan places this contract
// SPARSE-NOT: events infeasible
// SPARSE: remark: events match the sum of parts

// search: under the search's archive no plan the search met is infeasible or
// fails to price, whichever plans it met. The solve case above drives the
// plan that shards the scanned axis.
// RUN: rm -rf %t.search && mkdir -p %t.search
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.search module-name=scan" --verify-each --distributed-search-strategies="unit-plans=sparse part-cache=check check-unit-prices=true search-rollouts=20" %s -o /dev/null
// RUN: cat %t.search/scan-*/Main/info.json | FileCheck %s --check-prefix=SEARCH
// SEARCH: "infeasible":0,
// RUN: cat %t.search/scan-*/Candidates/*/info.json | FileCheck %s --check-prefix=PRICED --implicit-check-not='"priced_ok":false'
// PRICED: "priced_ok":true

// check-parts: a plan whose scan tree isn't a chain can't be manifested yet,
// which check-parts warns about rather than calling a mismatch; the search
// still finishes.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="unit-plans=sparse check-parts=all search-rollouts=10 search-seed=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNCHECKED --implicit-check-not=mismatch --implicit-check-not=error:
// UNCHECKED: warning: distributed-search-strategies: check-parts can't check lns candidate {{[0-9]+}} (plan {{.*}}): its units can't be manifested: {{.*}}not yet implemented

func.func @main(%a: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}
