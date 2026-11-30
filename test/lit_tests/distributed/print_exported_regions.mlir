// RUN: enzymexlamlir-opt --split-input-file --distributed-print-exported-regions %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-exported-regions=normalize-offsets=false %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TEXT

// distributed-print-exported-regions cuts a per-device program, in program
// order, into regions between collectives and their first receives
// (ExportedRegions.h) and prices each through the roofline backend. The mesh
// runs 1 FLOP/ns and 1 byte/ns, so a memory-bound op costs its operand and
// result bytes in ns: a unary op on tensor<4xf32> costs 16 + 16 = 32.

// Without collectives the program is one region.
// add: 48, the others 32 each.
// CHECK-LABEL: remark: region 0 ops 4 inputs 1 outputs 1 latency 144 representative 0 multiplicity 1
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

// Two chains that share no value are one region: a run of compute is
// cut only at collectives and their first receives, not by dataflow.
// CHECK-LABEL: remark: region 0 ops 4 inputs 2 outputs 2 latency 128 representative 0 multiplicity 1
// CHECK: remark: regions 1 unique text 1 normalized 1 invocations 1 cache hits 0
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %a = stablehlo.negate %x : tensor<4xf32>
  %b = stablehlo.abs %y : tensor<4xf32>
  %c = stablehlo.exponential %a : tensor<4xf32>
  %d = stablehlo.sqrt %b : tensor<4xf32>
  return %c, %d : tensor<4xf32>, tensor<4xf32>
}

// -----

// A collective cuts the run before it, and its first receive (the exponential)
// starts another. The abs between them is a region of its own, which may run
// while the all-reduce is in flight.
// CHECK-LABEL: remark: region 0 ops 1 inputs 1 outputs 1 latency 32 representative 0 multiplicity 1
// CHECK: remark: region 1 ops 1 inputs 1 outputs 1 latency 32 representative 1 multiplicity 1
// CHECK: remark: region 2 ops 2 inputs 2 outputs 1 latency 80 representative 2 multiplicity 1
// CHECK: remark: regions 3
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

// A weight slice that depends on no collective stays where the program puts
// it, in the region of its reader after the all-reduce. Region 1 is the
// exponential (32), the slice (32) and the add (48).
// CHECK-LABEL: remark: region 0 ops 1 inputs 1 outputs 1 latency 32 representative 0 multiplicity 1
// CHECK: remark: region 1 ops 3 inputs 2 outputs 1 latency 112 representative 1 multiplicity 1
// CHECK: remark: regions 2
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<1x4xf32>, %w: tensor<2x4xf32>) -> tensor<1x4xf32> {
  %a = stablehlo.negate %x : tensor<1x4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1x4xf32>) -> tensor<1x4xf32>
  %e = stablehlo.exponential %r : tensor<1x4xf32>
  %w1 = stablehlo.slice %w [1:2, 0:4] : (tensor<2x4xf32>) -> tensor<1x4xf32>
  %f = stablehlo.add %e, %w1 : tensor<1x4xf32>
  return %f : tensor<1x4xf32>
}

// -----

// Each collective's first receive cuts, in whichever order they come: the
// exponential receives the second all-reduce and starts region 0, and the abs
// receives the first and starts region 1, which the add joins.
// CHECK-LABEL: remark: region 0 ops 1 inputs 1 outputs 1 latency 32 representative 0 multiplicity 1
// CHECK: remark: region 1 ops 2 inputs 2 outputs 1 latency 80 representative 1 multiplicity 1
// CHECK: remark: regions 2
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %q = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %q : tensor<4xf32>
  %c = stablehlo.abs %r : tensor<4xf32>
  %d = stablehlo.add %b, %c : tensor<4xf32>
  return %d : tensor<4xf32>
}

// -----

// A collective reading another's result is its first receive: the second
// all-reduce receives the first, so the abs reading the first all-reduce
// later starts no region and joins the negate's. The negate, the abs (32
// each) and the add (48) are one region.
// CHECK-LABEL: remark: region 0 ops 3 inputs 2 outputs 1 latency 112 representative 0 multiplicity 1
// CHECK: remark: regions 1
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %q = "stablehlo.all_reduce"(%r) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %a = stablehlo.negate %y : tensor<4xf32>
  %b = stablehlo.abs %r : tensor<4xf32>
  %c = stablehlo.add %a, %b : tensor<4xf32>
  return %c, %q : tensor<4xf32>, tensor<4xf32>
}

// -----

// Identical layers on either side of an all-reduce have the same text: the
// second takes the first's price, and the backend is called once.
// CHECK-LABEL: remark: region 0 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 2
// CHECK: remark: region 1 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 2
// CHECK: remark: regions 2 unique text 1 normalized 1 invocations 1 cache hits 1
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %b = stablehlo.exponential %a : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %c = stablehlo.negate %r : tensor<4xf32>
  %d = stablehlo.exponential %c : tensor<4xf32>
  return %d : tensor<4xf32>
}

// -----

// Two layers slicing different offsets of one stacked weight, on either side
// of an all-reduce, differ in text but not under the normalized key, so by
// default the second takes the first's price. Without normalization each is
// priced. Each costs the slice (2 * 16 = 32) and the negate (32).
// CHECK-LABEL: remark: region 0 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 2
// CHECK: remark: region 1 ops 2 inputs 1 outputs 1 latency 64 representative 0 multiplicity 2
// CHECK: remark: regions 2 unique text 2 normalized 1 invocations 1 cache hits 1
// TEXT-LABEL: remark: regions 2 unique text 2 normalized 1 invocations 2 cache hits 0
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%w: tensor<2x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xf32>) {
  %s0 = stablehlo.slice %w [0:1, 0:4] : (tensor<2x4xf32>) -> tensor<1x4xf32>
  %a = stablehlo.negate %s0 : tensor<1x4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1x4xf32>) -> tensor<1x4xf32>
  %s1 = stablehlo.slice %w [1:2, 0:4] : (tensor<2x4xf32>) -> tensor<1x4xf32>
  %b = stablehlo.negate %s1 : tensor<1x4xf32>
  return %r, %b : tensor<1x4xf32>, tensor<1x4xf32>
}
