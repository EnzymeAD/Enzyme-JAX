// A plan search under unit-plans=sparse over a 12-point fft on a 3-axis. Its
// nested Cooley-Tukey derivations relay a dimension of 6 factored 3*2 into
// 2*3. The atom ledger keys only relayouts with one factoring on both sides,
// so it estimates this one by its closed form and prices it from its own form.
// The search completes and its winner lowers. No plan, price or winner is
// pinned.

// lower: the winner lowers with no unit, term, kernel or abstract collective
// left, and check-lowered-units compares its terms with the priced plan.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<3, 1>] {axis_bandwidths = [1.0e10], axis_latencies = [1.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="unit-plans=sparse check-unit-prices=true search-rollouts=40" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline="unit-plans=sparse check-lowered-units=true" %s 2>%t.lower.stderr | FileCheck %s --check-prefix=LOWER --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=LOWER_STDERR --implicit-check-not=error < %t.lower.stderr
// LOWER: sym_name = "main"
// LOWER: stablehlo.fft
// LOWER_STDERR: remark: check-lowered-units: unit {{[0-9]+}}: {{[1-9][0-9]*}} terms compared with their priced plan

// check: under atom-key=check, the ledger's keyed atoms are compared with
// their positional prices while the unkeyed relayouts are priced alone.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<3, 1>] {axis_bandwidths = [1.0e10], axis_latencies = [1.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="unit-plans=sparse atom-key=check search-rollouts=40" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK_KEYS --allow-empty --implicit-check-not=error --implicit-check-not=mismatch
// CHECK_KEYS-NOT: atom key check

// A whole 12-point fft; the whole-program pipeline lowers @main.
func.func @main(%a: tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [12] : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
  return %0 : tensor<12xcomplex<f32>>
}
