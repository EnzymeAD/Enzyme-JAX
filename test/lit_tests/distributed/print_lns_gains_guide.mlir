// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 gains=true unit-plans=guide unit-estimates=none" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GUIDE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 gains=true unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHARGES
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 gains=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIXED

// A batched 8-point fft, a derivation unit. Logical axis 4 is read by the
// unit alone (it conflicts only with axis 0, the unit's other slot).

// guide: under unit-plans=guide without unit estimates a unit contributes
// nothing to a gain, so a digit only the unit carries saves and adds nothing
// (print_lns_gains_charges.mlir has the charge store's estimates).
// GUIDE: remark: gains draft [2:{0}] hints [0] model
// GUIDE: 4:2 into new: gain 0 saved 0 added 0 model

// charges: under the charge store, the unit (batch on mesh digit 0) holds
// nothing on mesh digits 1 and 2, cells whose base case has a plan only
// widened, at one doubling. That plan replicates and moves nothing
// (print_guide_store_charges_no_plan.mlir), so the digit only the unit reads
// saves and adds nothing here either. The store reads the unit at 4
// placements, the draft's and one per candidate reading the unit's axes, and
// each of those candidates' regret line reads it again from the memo.
// CHARGES: remark: gains draft [2:{0}] hints [0] model
// CHARGES: 4:2 into new: gain 0 saved 0 added 0 model
// CHARGES: remark: unit charges: reads 4 unreadable 0 memo hits 3

// fixed: under its fixed plan the same unit is read, its terms' times
// changing with the digit.
// FIXED: remark: gains draft [2:{0}] hints [0] model
// FIXED: 4:2 into new: gain {{-?[1-9][0-9.]*}} saved {{-?[1-9][0-9.]*}} added
func.func @main(%a: tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
  return %0 : tensor<2x8xcomplex<f32>>
}
