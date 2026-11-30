// Two batched 16-point ffts, @main's two units, on a 2x2x2 mesh, priced by
// unit-plans=sparse in solve mode: each unit by the first answer of a sparse
// deriver of its own, its price checked afresh from its plan text. No price,
// plan or count of events is pinned.

// events: each unit's events are its sparse plan's terms, and the times alone
// match the sum of parts, which is the units' prices.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;4 binding=0,2 events=true unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EVENTS
// EVENTS:      remark: events{{$}}
// EVENTS:      event {{[0-9]+}}: kernel step 2 term {{[0-9]+}} seconds
// EVENTS:      event {{[0-9]+}}: kernel step 3 term {{[0-9]+}} seconds
// EVENTS:      remark: events match the sum of parts

// leaf and gains: priced from the default plan source (sparse), so they run
// on the units:
// - the leaf's parts, read with sparse unit prices, match the IR with the plan
//   applied and its units manifested from their sparse plans;
// - the gain estimates read the units through a sparse query at the median
//   link.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-print-plan-digits="plan=0 binding=0 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-print-plan-digits="plan=0 binding=0 gains=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GAINS
// LEAF:       remark: leaf parts match the applied IR
// GAINS:      remark: gains draft [2:{0}]
// GAINS-NEXT: {{.*}} into new: gain

func.func @main(%a: tensor<4x16xcomplex<f32>>, %b: tensor<4x16xcomplex<f32>>) -> (tensor<4x16xcomplex<f32>>, tensor<4x16xcomplex<f32>>) {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  %1 = stablehlo.fft %b, type = FFT, length = [16] : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0, %1 : tensor<4x16xcomplex<f32>>, tensor<4x16xcomplex<f32>>
}
