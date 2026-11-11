// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=40 unit-plans=explored check-unit-prices=true" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=40" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIXED --implicit-check-not="explored units" --implicit-check-not=error

// The search prices each derivation unit by explore under unit-plans=explored:
// the cheapest plan of the unit's key at the leaf's binding. check-unit-prices
// compares every such price with the plan priced part by part, and no candidate
// fails. The counters report how many explore keys the search created, how many
// units a lookup priced, and how many the unit cache answered; they depend on
// the search, so only their form is checked. The default, fixed, prints none.

// An fft, a pointwise product and an inverse fft.
// CHECK: distributed-search-strategies: explored units: {{[1-9][0-9]*}} explore keys created, {{[1-9][0-9]*}} lookups served, {{[0-9]+}} answered from the unit cache
// FIXED-NOT: explored units
func.func @main(%a: tensor<8xcomplex<f32>>, %w: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  %1 = stablehlo.multiply %0, %w : tensor<8xcomplex<f32>>
  %2 = stablehlo.fft %1, type = IFFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %2 : tensor<8xcomplex<f32>>
}

// -----

// A two-dimensional dft.
// CHECK: distributed-search-strategies: explored units: {{[1-9][0-9]*}} explore keys created, {{[1-9][0-9]*}} lookups served, {{[0-9]+}} answered from the unit cache
func.func @main(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}
