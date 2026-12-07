// The plan search under unit-plans=sparse is reproducible from its command
// line: two runs with the same seed give the same output module and the same
// counters, the derivers' work included. The derivers' answers depend on what
// their ledgers met before, so this guards against any order the search or
// the archives take from pointers or hashes. The input has two units (two
// ffts with transposes between them), so each ledger meets the second unit
// after the first.

// RUN: rm -rf %t.first %t.second && mkdir -p %t.first %t.second
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.first module-name=repro" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 unit-plans=sparse search-rollouts=40 search-seed=7" %s -o %t.first.mlir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.second module-name=repro" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 unit-plans=sparse search-rollouts=40 search-seed=7" %s -o %t.second.mlir

// The modules differ only in their logging roots.
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.first.mlir > %t.first.module
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.second.mlir > %t.second.module
// RUN: diff %t.first.module %t.second.module

// Main/info.json, its CPU and wall-clock seconds aside, and the convergence
// trace's CPU and elapsed seconds and peak memory.
// RUN: sed -E 's/"cpu_seconds":\{[^{}]*(\{[^{}]*\}[^{}]*)*\}//; s/"wall_seconds":[0-9.e+-]+//; s/"(cpu_seconds|elapsed_seconds|peak_resident_bytes)":([0-9.e+-]+|null)//g' %t.first/repro-*/Main/info.json > %t.first.counters
// RUN: sed -E 's/"cpu_seconds":\{[^{}]*(\{[^{}]*\}[^{}]*)*\}//; s/"wall_seconds":[0-9.e+-]+//; s/"(cpu_seconds|elapsed_seconds|peak_resident_bytes)":([0-9.e+-]+|null)//g' %t.second/repro-*/Main/info.json > %t.second.counters
// RUN: diff %t.first.counters %t.second.counters

// The counters compared hold the derivers' work and the winner's units.
// RUN: FileCheck %s --input-file=%t.first.counters
// CHECK: "units":{"answers":{{[1-9][0-9]*}},
// CHECK-SAME: "winner_units":[{

func.func @main(%a: tensor<8x16xcomplex<f32>>) -> tensor<8x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<8x16xcomplex<f32>>) -> tensor<8x16xcomplex<f32>>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<8x16xcomplex<f32>>) -> tensor<16x8xcomplex<f32>>
  %2 = stablehlo.fft %1, type = FFT, length = [8] : (tensor<16x8xcomplex<f32>>) -> tensor<16x8xcomplex<f32>>
  %3 = stablehlo.transpose %2, dims = [1, 0] : (tensor<16x8xcomplex<f32>>) -> tensor<8x16xcomplex<f32>>
  return %3 : tensor<8x16xcomplex<f32>>
}
