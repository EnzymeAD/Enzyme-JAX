// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 gains=true unit-plans=guide unit-estimates=none" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NONE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 gains=true unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GUIDE_CHARGES
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;1 binding=0,1 gains=true unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LINKS_CHARGES
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;1 binding=1,0 gains=true unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LINKS_SWAPPED
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-print-plan-digits="plan=0 binding=0 gains=true unit-plans=guide unit-estimates=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN

// Under unit-plans=guide the gain estimate reads a derivation unit from the
// charge store at the plan's first-fit binding, each mask digit on the link
// assumed for the group bound to its mesh digit. The program is a batched
// 8-point fft on a 2x2 mesh of two link classes: mesh digit 0 on link 0
// (10 B/ns, 1000 ns per round), mesh digit 1 on link 1 (30 B/ns, 2000 ns per
// round); the median link is 20 B/ns, 1500 ns, and a launch 5000 ns. Logical
// axis 4 is read by the unit alone.
//
// The cells below are the unit's charges (launches, rounds, bytes), read by
// distributed-print-guide-store stage=charges on hand-bound units with the
// contracts the print reads at each placement: in each case only the digit
// listed changes the unit's contract. A digit's time is launches x 5000 +
// rounds x its link's round latency + bytes / its link's bandwidth.

// none: without unit estimates the digit only the unit carries saves and adds
// nothing.
// NONE: remark: gains draft [2:{0}] hints [0] model
// NONE: 4:2 into new: gain 0 saved 0 added 0 model

// guide_charges: the same plan and digit under charges. The unit's batch holds
// mesh digit 0, so its one mask digit is mesh digit 1, cell `- -> -`
// (2, 2, 48 bytes) before. No group is bound to mesh digit 1, so it is timed
// on its own link 1: 10000 + 4000 + 1.6 = 14001.6. Axis 4 into a new group,
// first-fit bound to mesh digit 1, makes its cell `- -> 1` (1, 1, 16 bytes),
// timed on the median link as a group with no hint: 5000 + 1500 + 0.8 =
// 6500.8. The kernel is unchanged (same degree and tile), so saved is 0 and
// added is 6500.8 - 14001.6.
// GUIDE_CHARGES: remark: gains draft [2:{0}] hints [0] model
// GUIDE_CHARGES: 4:2 into new: gain 7500.8 saved 0 added -7500.8 model

// links_charges: the draft [2:{2} 2:{1}] is hinted [0 1], but first-fit binds
// group 1 to mesh digit 0 and group 0 to mesh digit 1, so a mask digit's link
// is found through its mesh digit's group, not the group with its index.
// Before, mesh digit 0 (group 1, link 1) holds `- -> -` (2.25, 2.25, 52) and
// mesh digit 1 (group 0, link 0) holds `1 -> -` (2.125, 2.125, 51):
// 21875 + 4501.73 + 2130.1 = 28506.83.
// - into 0 changes mesh digit 1's cell to `1 -> 1` (2.125, 2.125, 34) on
//   link 0: 3.4 ns where 5.1 were, so added -1.7.
// - into 1 changes mesh digit 0's cell to `- -> 1` (1.0625, 1.0625, 17) on
//   link 1: -1.1875 x 5000 - 1.1875 x 2000 - 35 / 30 = -8313.67 (the print's
//   -8313.68 carries F = 1.0625 unrounded).
// LINKS_CHARGES: remark: gains draft [2:{2} 2:{1}] hints [0 1] model
// LINKS_CHARGES: 4:2 into 0: gain 1.7 saved 0 added -1.7 model
// LINKS_CHARGES: 4:2 into 1: gain 8313.68 saved 0 added -8313.68 model

// links_swapped: the same plans with the hints swapped put group 1 on link 0,
// so into 1 changes the same cell on link 0:
// -1.1875 x 5000 - 1.1875 x 1000 - 35 / 10 = -7128.5. The digit removes
// communication, so it gains more on link 1 (8313.68 above), where these few
// bytes cost more: its 2000 ns rounds outweigh its higher bandwidth.
// LINKS_SWAPPED: remark: gains draft [2:{2} 2:{1}] hints [1 0] model
// LINKS_SWAPPED: 4:2 into 1: gain 7128.51 saved 0 added -7128.51 model

// unknown: the print rejects an unknown unit-estimates mode.
// UNKNOWN: error: unknown unit-estimates 'bogus' (known: charges, none)
func.func @main(%a: tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
  return %0 : tensor<2x8xcomplex<f32>>
}
