// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-samples=4 unit-plans=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BOGUS
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-samples=4 unit-plans=explored" --distributed-search-lowering-pipeline="unit-plans=explored" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOWER
// RUN: not enzymexlamlir-opt --distributed-manifest-units="unit-plans=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MANIFEST
// RUN: not enzymexlamlir-opt --distributed-print-kernel-costs="unit-plans=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COSTS

// An unknown unit-plans value is rejected by the search, the manifest pass and
// distributed-print-kernel-costs.
// BOGUS: distributed-search-strategies: unknown unit-plans 'bogus' (known: fixed, explored)
// MANIFEST: distributed-manifest-units: unknown unit-plans 'bogus' (known: fixed, explored, guide)
// COSTS: unknown unit-plans 'bogus' (known: fixed, explored, guide)
//
// distributed-print-kernel-costs can't price guide units outside the plan
// search.
// RUN: not enzymexlamlir-opt --distributed-print-kernel-costs="unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COSTS_GUIDE
// COSTS_GUIDE: error: not yet implemented: unit-plans=guide outside the plan search
//
// The search can score under explored, but lowering cannot lower an explored
// plan, so the pipeline stops at the unit with an error.
// LOWER: distributed-manifest-units: the units were priced from explored plans, which this pass cannot lower yet
func.func @main(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
