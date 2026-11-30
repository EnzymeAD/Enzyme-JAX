// RUN: enzymexlamlir-opt --split-input-file --distributed-print-exported-regions %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-exported-regions=normalize-offsets=false %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TEXT

// distributed-print-exported-regions cuts a per-device program into
// communication-depth regions (ExportedRegions.h) and prices each through the
// roofline backend. The mesh runs 1 FLOP/ns and 1 byte/ns, so a memory-bound
// op costs its operand and result bytes in ns: a unary op on tensor<4xf32>
// costs 16 + 16 = 32.

// A diamond is one region: four ops of depth 0, joined by their edges.
// add: 48, the others 32 each.
// CHECK-LABEL: remark: region 0 depth 0 ops 4 inputs 1 outputs 1 latency 144 representative 0 multiplicity 1
// CHECK: remark: regions 1 unique text 1 normalized 1 invocations 1 cache hits 0
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %b = stablehlo.exponential %a : tensor<4xf32>
  %c = stablehlo.abs %a : tensor<4xf32>
  %d = stablehlo.add %b, %c : tensor<4xf32>
  return %d : tensor<4xf32>
}

// -----

// Two chains that share no value are two regions at depth 0, in program
// order of their first ops. They differ in their ops, so both are priced.
// CHECK-LABEL: remark: region 0 depth 0 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 1
// CHECK: remark: region 1 depth 0 ops 2 inputs 1 outputs 1 latency 64 representative 1 multiplicity 1
// CHECK: remark: regions 2 unique text 2 normalized 2 invocations 2 cache hits 0
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %a = stablehlo.negate %x : tensor<4xf32>
  %b = stablehlo.abs %y : tensor<4xf32>
  %c = stablehlo.exponential %a : tensor<4xf32>
  %d = stablehlo.sqrt %b : tensor<4xf32>
  return %c, %d : tensor<4xf32>, tensor<4xf32>
}

// -----

// A collective inside a chain cuts it: the ops before it are depth 0 and the
// ones after depth 1. The region after the collective reads the collective's
// result, so it is ordered after every depth-0 region, here the later one in
// program order.
// CHECK-LABEL: remark: region 0 depth 0 ops 1 inputs 1 outputs 1 latency 32 representative 0 multiplicity 1
// CHECK: remark: region 1 depth 0 ops 1 inputs 1 outputs 1 latency 32 representative 1 multiplicity 1
// CHECK: remark: region 2 depth 1 ops 2 inputs 2 outputs 1 latency 80 representative 2 multiplicity 1
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.abs %y : tensor<4xf32>
  %c = stablehlo.exponential %r : tensor<4xf32>
  %d = stablehlo.add %c, %b : tensor<4xf32>
  return %d : tensor<4xf32>
}

// -----

// Identical layers on different inputs have the same text: the second takes
// the first's price, and the backend is called once.
// CHECK-LABEL: remark: region 0 depth 0 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 2
// CHECK: remark: region 1 depth 0 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 2
// CHECK: remark: regions 2 unique text 1 normalized 1 invocations 1 cache hits 1
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %a = stablehlo.negate %x : tensor<4xf32>
  %b = stablehlo.exponential %a : tensor<4xf32>
  %c = stablehlo.negate %y : tensor<4xf32>
  %d = stablehlo.exponential %c : tensor<4xf32>
  return %b, %d : tensor<4xf32>, tensor<4xf32>
}

// -----

// Two layers slicing different offsets of one stacked weight differ in text
// but not under the normalized key, so by default the second takes the
// first's price. Without normalization each is priced. Each costs the slice
// (2 * 16 = 32) and the negate (32).
// CHECK-LABEL: remark: region 0 depth 0 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 2
// CHECK: remark: region 1 depth 0 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 2
// CHECK: remark: regions 2 unique text 2 normalized 1 invocations 1 cache hits 1
// TEXT-LABEL: remark: regions 2 unique text 2 normalized 1 invocations 2 cache hits 0
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%w: tensor<2x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xf32>) {
  %s0 = stablehlo.slice %w [0:1, 0:4] : (tensor<2x4xf32>) -> tensor<1x4xf32>
  %a = stablehlo.negate %s0 : tensor<1x4xf32>
  %s1 = stablehlo.slice %w [1:2, 0:4] : (tensor<2x4xf32>) -> tensor<1x4xf32>
  %b = stablehlo.negate %s1 : tensor<1x4xf32>
  return %a, %b : tensor<1x4xf32>, tensor<1x4xf32>
}
