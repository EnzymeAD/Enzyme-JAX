// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program="report=/dev/null graph=-" %s -o /dev/null | FileCheck %s
// RUN: not enzymexlamlir-opt --split-input-file --distributed-score-exported-program="report=/dev/null graph=%t.missing/graph.json" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PATH
// RUN: not enzymexlamlir-opt --split-input-file --distributed-score-exported-program="graph=-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=STDOUT
// RUN: not enzymexlamlir-opt --split-input-file --distributed-score-exported-program="reference-only graph=-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFERENCE
// RUN: not enzymexlamlir-opt --split-input-file --distributed-score-exported-program="report=%t.same graph=%t.same" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SAME

// distributed-score-exported-program's graph option writes the program it
// priced as a dependency graph, one array element per line with its keys
// sorted. The checks match node lines by id and the keys that matter to the
// case.

// A graph path that can't be written is an error.
// PATH: error: can't write the graph to {{.*}}missing/graph.json

// A graph on stdout needs the report written elsewhere, the graph and report
// can't share a file, and a reference-only run has no graph.
// STDOUT: error: graph=- prints the graph to stdout, so report needs a path
// SAME: error: graph and report are both written to '{{.*}}.same'
// REFERENCE: error: graph and modules need a full score, not reference-only

// One region and no collective: a single compute node of its own module,
// reading nothing, with the mesh as MeshCostParams reads it and the default
// of two collectives in flight per axis.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "mesh": {"axes":[{"bandwidth_bytes_per_ns":1,"collectives_in_flight":2,"extent":2,"id_stride":1,"round_latency_ns":1000}],"device_target":"cpu","devices":2,"launch_latency_ns":5000,"symbol":"mesh"},
// CHECK-NEXT:  "group_sets": [
// CHECK-NEXT:  ],
// CHECK-NEXT:  "modules": [
// CHECK-NEXT:  {"id":"[[$ONLY:[0-9a-f]{16}]]","key":"pricing","price_ns":[[PRICE:[0-9]+]],"regions":1,"representative":0,"text_hash":"{{[0-9a-f]+}}"}
// CHECK-NEXT:  ],
// CHECK-NEXT:  "nodes": [
// CHECK-NEXT:  {"bytes":32,"bytes_in":16,"bytes_out":16,"duration_ns":[[PRICE]],"flops":4,"id":0,"kind":"compute",{{.*}}"module":"[[$ONLY]]","reads":[],"region":0}
// CHECK-NEXT:  ]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  return %a : tensor<4xf32>
}

// -----

// An all-reduce issued after region 0 and first read in region 2: the
// collective reads region 0 and is issued after it, region 1 reads only
// region 0, and region 2 reads both. Its chain is the planner's one step,
// whose isolated duration is the op's scorer price and whose time alone is
// the op's.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "nodes": [
// CHECK-NEXT:  {{{.*}}"id":0,"kind":"compute",{{.*}}"reads":[],"region":0}
// CHECK-NEXT:  {"alone_ns":[[ALONE:[0-9]+]],"bytes_in":16,"bytes_out":16,"chain":[{"algorithm":"recursive-doubling","alone_ns":[[ALONE]],"axes":[0],"bytes_in":16,"bytes_out":16,"digits":{{\[\[}}0,1,2]],"duration_ns":[[DURATION:[0-9]+]],"group_set":0,"kind":"all-reduce","step":0}],{{.*}}"id":1,{{.*}}"issued_after":0,"kind":"collective",{{.*}}"mixed":false,"op":"all_reduce","reads":[0],"scorer_ns":[[DURATION]]}
// CHECK-NEXT:  {{{.*}}"id":2,"kind":"compute",{{.*}}"reads":[0],"region":1}
// CHECK-NEXT:  {{{.*}}"id":3,"kind":"compute",{{.*}}"reads":[1,2],"region":2}
// CHECK-NEXT:  ]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %a : tensor<4xf32>
  %c = stablehlo.add %r, %b : tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----

// A collective read by another collective: the second all-reduce reads the
// first, and the first is received there. The region after them waits for
// both, though it reads only the second's result.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "nodes": [
// CHECK-NEXT:  {{{.*}}"id":0,"kind":"compute",{{.*}}"region":0}
// CHECK-NEXT:  {{{.*}}"id":1,{{.*}}"issued_after":0,"kind":"collective",{{.*}}"reads":[0],
// CHECK-NEXT:  {{{.*}}"id":2,{{.*}}"issued_after":0,"kind":"collective",{{.*}}"reads":[1],
// CHECK-NEXT:  {{{.*}}"id":3,"kind":"compute",{{.*}}"reads":[1,2],"region":1}
// CHECK-NEXT:  ]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %q = "stablehlo.all_reduce"(%r) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %q : tensor<4xf32>
  return %b : tensor<4xf32>
}

// -----

// An all-reduce over groups of one device moves nothing and is no node: the
// region reading it reads the region producing its operand.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "group_sets": [
// CHECK-NEXT:  ],
// CHECK:       "nodes": [
// CHECK-NEXT:  {{{.*}}"id":0,"kind":"compute",{{.*}}"region":0}
// CHECK-NEXT:  {{{.*}}"id":1,"kind":"compute",{{.*}}"reads":[0],"region":1}
// CHECK-NEXT:  ]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0], [1]]> : tensor<2x1xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %r : tensor<4xf32>
  return %b : tensor<4xf32>
}

// -----

// A collective_permute is a permute node with its pairs and no group set.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "group_sets": [
// CHECK-NEXT:  ],
// CHECK:       {{{.*}}"bytes_in":16,"bytes_out":16,{{.*}}"id":1,"issued_after":0,"kind":"permute",{{.*}}"pairs":{{\[\[}}0,1],[1,0]],"reads":[0],
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %p = "stablehlo.collective_permute"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %p : tensor<4xf32>
  return %b : tensor<4xf32>
}

// -----

// Group sets on a 2 x 4 mesh (ids row-major, axis 0 major): each distinct
// group list once, shared by the collectives that use it.
// - 0: the minor axis whole, used twice: whole axes;
// - 1: the major axis whole: whole axes;
// - 2: a sub-axis digit (stride 2 on the minor axis): regular, not whole axes;
// - 3: pairs varying on both axes but not their product: irregular. The
//   irregular op's one step stands for it on one axis, so it takes the op's
//   group set.
// Each regular op here is one step over the op's own digits, whose groups
// are the op's: the step's group set is the op's.
// The all-gather moves its 8-byte shard in and 32 bytes out.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "group_sets": [
// CHECK-NEXT:  {"axes":[1],"groups":[{"axes":[1],"devices":[0,1,2,3],"digits":{{\[\[}}1,1,4]],"regular":true},{"axes":[1],"devices":[4,5,6,7],"digits":{{\[\[}}1,1,4]],"regular":true}],"whole_axes":true}
// CHECK-NEXT:  {"axes":[0],"groups":[{"axes":[0],"devices":[0,4],"digits":{{\[\[}}0,1,2]],"regular":true},{{.*}}],"whole_axes":true}
// CHECK-NEXT:  {"axes":[1],"groups":[{"axes":[1],"devices":[0,2],"digits":{{\[\[}}1,2,2]],"regular":true},{{.*}}],"whole_axes":false}
// CHECK-NEXT:  {"axes":[0,1],"groups":[{"axes":[0,1],"devices":[0,5],"digits":[],"regular":false},{{.*}}],"whole_axes":false}
// CHECK-NEXT:  ],
// CHECK:       "nodes": [
// CHECK-NEXT:  "kind":"compute"
// CHECK-NEXT:  "digits":{{\[\[}}1,1,4]],"duration_ns":{{[0-9]+}},"group_set":0,"kind":"all-reduce","step":0}],{{.*}}"group_set":0,"id":1,"irregular":false,{{.*}}"mixed":false,"op":"all_reduce"
// CHECK-NEXT:  "digits":{{\[\[}}0,1,2]],"duration_ns":{{[0-9]+}},"group_set":1,"kind":"all-reduce","step":0}],{{.*}}"group_set":1,"id":2,"irregular":false,{{.*}}"mixed":false,"op":"all_reduce"
// CHECK-NEXT:  "digits":{{\[\[}}1,2,2]],"duration_ns":{{[0-9]+}},"group_set":2,"kind":"all-reduce","step":0}],{{.*}}"group_set":2,"id":3,"irregular":false,{{.*}}"mixed":false,"op":"all_reduce"
// CHECK-NEXT:  "group_set":3,"kind":"all-reduce","step":0}],"digits":[],"group_set":3,"id":4,"irregular":true,{{.*}}"op":"all_reduce"
// CHECK-NEXT:  {{{.*}}"bytes_in":8,"bytes_out":32,{{.*}}"group_set":0,"id":5,{{.*}}"op":"all_gather"
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e9, 1.0e9], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>, %y: tensor<2xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<8xf32>) {
  %a = stablehlo.negate %x : tensor<4xf32>
  %minor = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1, 2, 3], [4, 5, 6, 7]]> : tensor<2x4xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %major = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 4], [1, 5], [2, 6], [3, 7]]> : tensor<4x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %digit = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, replica_groups = dense<[[0, 2], [1, 3], [4, 6], [5, 7]]> : tensor<4x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %irregular = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 4, type = 0>, replica_groups = dense<[[0, 5], [1, 4], [2, 7], [3, 6]]> : tensor<4x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %gathered = "stablehlo.all_gather"(%y) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 5, type = 0>, replica_groups = dense<[[0, 1, 2, 3], [4, 5, 6, 7]]> : tensor<2x4xi64>, use_global_device_ids}> : (tensor<2xf32>) -> tensor<8xf32>
  return %minor, %major, %digit, %irregular, %gathered : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<8xf32>
}

// -----

// An all-reduce over the whole 2 x 4 mesh, which the planner splits into
// steps on single axes: the op has the whole mesh's set, and every step has
// a regular set of its own rather than the op's.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "group_sets": [
// CHECK-NEXT:  {"axes":[0,1],"groups":[{"axes":[0,1],"devices":[0,1,2,3,4,5,6,7],{{.*}}"whole_axes":true}
// CHECK-NOT:   "regular":false
// CHECK:       "chain":[
// CHECK-NOT:   "group_set":{{0|null}},"kind"
// CHECK-SAME:  }],"digits":{{.*}}"group_set":0,"id":1,"irregular":false,{{.*}}"mixed":false,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e9, 1.0e9], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %all = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  return %all : tensor<4096xf32>
}

// -----

// Two regions that differ only in what they read share one module: both
// compute nodes name it, and it counts two regions.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "modules": [
// CHECK-NEXT:  {"id":"[[SHARED:[0-9a-f]{16}]]",{{.*}}"regions":2,"representative":0,
// CHECK-NEXT:  ],
// CHECK:       {{{.*}}"id":0,"kind":"compute",{{.*}}"module":"[[SHARED]]",
// CHECK:       {{{.*}}"id":2,"kind":"compute",{{.*}}"module":"[[SHARED]]",
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.negate %r : tensor<4xf32>
  return %b : tensor<4xf32>
}

// -----

// The same region in another program has the same module id: the id hashes
// only the mesh and the module, not where the module comes from.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "modules": [
// CHECK-NEXT:  {"id":"[[$ONLY]]",
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @other(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %b = stablehlo.add %a, %a : tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func @main(%y: tensor<4xf32>) -> tensor<4xf32> {
  %c = stablehlo.negate %y : tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----

// Groups of two digit sets in one op (stride 1 and stride 2 on the minor
// axis) are no one digit set over the mesh, so the op is mixed and every
// step takes the op's group set: the op's set is the only one. The mesh
// states its collectives in flight, one on the major axis and no limit on
// the minor one.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "mesh": {"axes":[{{{.*}}"collectives_in_flight":1,{{.*}}},{{{.*}}"collectives_in_flight":null,{{.*}}}],
// CHECK-NEXT:  "group_sets": [
// CHECK-NEXT:  {"axes":[1],"groups":[{"axes":[1],"devices":[0,1],"digits":{{\[\[}}1,1,2]],"regular":true},{{.*}},{"axes":[1],"devices":[4,6],"digits":{{\[\[}}1,2,2]],"regular":true},{{.*}}],"whole_axes":false}
// CHECK-NEXT:  ],
// CHECK:       "chain":[{{.*}}"group_set":0,"kind"{{.*}}],{{.*}}"group_set":0,"id":1,"irregular":false,{{.*}}"mixed":true,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e9, 1.0e9], axis_latencies = [1.0e-6, 1.0e-6], axis_collectives_in_flight = [1, 0], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %mixed = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1], [2, 3], [4, 6], [5, 7]]> : tensor<4x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %mixed : tensor<4xf32>
  return %b : tensor<4xf32>
}

// -----

// A pair padded out with -1 next to devices left alone: the steps take the
// op's groups, so devices 2 and 3, each in a group of its own, communicate
// with no one.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "group_sets": [
// CHECK-NEXT:  {"axes":[0],"groups":[{"axes":[0],"devices":[0,1],{{.*}}},{"axes":[],"devices":[2],"digits":[],"regular":true},{"axes":[],"devices":[3],"digits":[],"regular":true}],"whole_axes":false}
// CHECK-NEXT:  ],
// CHECK:       "chain":[{{.*}}"group_set":0,"kind"{{.*}}],{{.*}}"group_set":0,"id":1,"irregular":false,{{.*}}"mixed":true,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %padded = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1], [2, -1], [3, -1]]> : tensor<3x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %padded : tensor<4xf32>
  return %b : tensor<4xf32>
}
