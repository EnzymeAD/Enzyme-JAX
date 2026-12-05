// RUN: enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program=report=%t.json %s -o /dev/null
// RUN: FileCheck %s --check-prefix=REPORT --input-file=%t.json
// RUN: enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program=schedule=sync %s | FileCheck %s --check-prefix=SYNC

// A program that branches on partition_id through stablehlo.case, as a merged
// pipeline program does, is scheduled branch by branch: each branch is an
// entry of its own under the latency-hiding scheduler, and the ops around the
// cases keep their order. The mesh is that of
// schedule_exported_program_latency_hiding.mlir, where one all-reduce can
// hide an exponential.

// A case inside a branch is scheduled the same way, one level down.
// CHECK-LABEL: func.func @main
// CHECK:         "stablehlo.case"
// CHECK:           "stablehlo.case"
// CHECK:           %[[R:.*]] = "stablehlo.all_reduce"
// CHECK:           }) :
// CHECK-NEXT:      stablehlo.exponential
// CHECK-NEXT:      stablehlo.add %[[R]], %[[R]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %table = stablehlo.constant dense<[[0], [1]]> : tensor<2x1xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %row = stablehlo.dynamic_slice %table, %pi, %zero, sizes = [1, 1] : (tensor<2x1xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
  %i = stablehlo.reshape %row : (tensor<1x1xi32>) -> tensor<i32>
  %a = "stablehlo.case"(%i) ({
    %b = "stablehlo.case"(%i) ({
      %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
      ^bb0(%l: tensor<f32>, %m: tensor<f32>):
        %s = stablehlo.add %l, %m : tensor<f32>
        stablehlo.return %s : tensor<f32>
      }) : (tensor<4096xf32>) -> tensor<4096xf32>
      %c = stablehlo.add %r, %r : tensor<4096xf32>
      %e = stablehlo.exponential %y : tensor<4096xf32>
      %d = stablehlo.add %c, %e : tensor<4096xf32>
      stablehlo.return %d : tensor<4096xf32>
    }, {
      stablehlo.return %x : tensor<4096xf32>
    }) : (tensor<i32>) -> tensor<4096xf32>
    stablehlo.return %b : tensor<4096xf32>
  }, {
    stablehlo.return %x : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  return %a : tensor<4096xf32>
}

// -----

// The ops around a case keep their order under schedule=sync too, but their
// collectives are waited for where issued, as are those in the branches.
// CHECK-LABEL: func.func @main
// CHECK:         %[[T:.*]] = "stablehlo.all_reduce"
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         stablehlo.exponential
// SYNC:          %[[T:.*]] = "stablehlo.all_reduce"{{.*}}handle = 3,
// SYNC:          }) :
// SYNC-NEXT:     stablehlo.optimization_barrier {distributed.schedule_wait} %[[T]]
// SYNC-NEXT:     stablehlo.exponential
// SYNC-NEXT:     "stablehlo.case"
// SYNC:            %[[R:.*]] = "stablehlo.all_reduce"
// SYNC:            }) :
// SYNC-NEXT:       stablehlo.optimization_barrier {distributed.schedule_wait} %[[R]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %table = stablehlo.constant dense<[[0], [1]]> : tensor<2x1xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %row = stablehlo.dynamic_slice %table, %pi, %zero, sizes = [1, 1] : (tensor<2x1xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
  %i = stablehlo.reshape %row : (tensor<1x1xi32>) -> tensor<i32>
  %t = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %v = stablehlo.exponential %y : tensor<4096xf32>
  %a = "stablehlo.case"(%i) ({
    %r = "stablehlo.all_reduce"(%v) <{channel_handle = #stablehlo.channel_handle<handle = 4, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%l: tensor<f32>, %m: tensor<f32>):
      %s = stablehlo.add %l, %m : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4096xf32>) -> tensor<4096xf32>
    %n = stablehlo.negate %y : tensor<4096xf32>
    %c = stablehlo.add %r, %n : tensor<4096xf32>
    stablehlo.return %c : tensor<4096xf32>
  }, {
    stablehlo.return %v : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  %w = stablehlo.add %a, %t : tensor<4096xf32>
  return %w : tensor<4096xf32>
}

// -----

// An outside collective a branch reads is waited for right before the case,
// once for all cases; one read before the case is not.
// CHECK-LABEL: func.func @main
// CHECK:         %[[T:.*]] = "stablehlo.all_reduce"{{.*}}handle = 5,
// CHECK:         %[[U:.*]] = "stablehlo.all_reduce"{{.*}}handle = 6,
// CHECK:         stablehlo.negate %[[U]]
// CHECK-NOT:     stablehlo.optimization_barrier {{.*}} %[[U]]
// CHECK:         %[[W:.*]] = stablehlo.optimization_barrier {distributed.schedule_wait} %[[T]]
// CHECK-NEXT:    "stablehlo.case"
// CHECK:           stablehlo.add %[[W]], %[[U]]
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         "stablehlo.case"
// CHECK:           stablehlo.negate %[[W]]
// Under sync, the collective right before the case that reads it is waited
// for before the case as well.
// SYNC:          %[[T:.*]] = "stablehlo.all_reduce"{{.*}}handle = 7,
// SYNC:          }) :
// SYNC-NEXT:     %[[W:.*]] = stablehlo.optimization_barrier {distributed.schedule_wait} %[[T]]
// SYNC-NEXT:     "stablehlo.case"
// SYNC:            stablehlo.add %[[W]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<4096xf32>, tensor<4096xf32>) {
  %table = stablehlo.constant dense<[[0], [1]]> : tensor<2x1xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %row = stablehlo.dynamic_slice %table, %pi, %zero, sizes = [1, 1] : (tensor<2x1xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
  %i = stablehlo.reshape %row : (tensor<1x1xi32>) -> tensor<i32>
  %t = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 5, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %u = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 6, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %n = stablehlo.negate %u : tensor<4096xf32>
  %a = "stablehlo.case"(%i) ({
    %e = stablehlo.exponential %y : tensor<4096xf32>
    %c = stablehlo.add %t, %u : tensor<4096xf32>
    %d = stablehlo.add %c, %e : tensor<4096xf32>
    stablehlo.return %d : tensor<4096xf32>
  }, {
    stablehlo.return %x : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  %b = "stablehlo.case"(%i) ({
    stablehlo.return %x : tensor<4096xf32>
  }, {
    %g = stablehlo.negate %t : tensor<4096xf32>
    stablehlo.return %g : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  %v = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 7, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %f = "stablehlo.case"(%i) ({
    %e = stablehlo.exponential %y : tensor<4096xf32>
    %h = stablehlo.add %v, %e : tensor<4096xf32>
    stablehlo.return %h : tensor<4096xf32>
  }, {
    stablehlo.return %x : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  return %a, %n, %f : tensor<4096xf32>, tensor<4096xf32>, tensor<4096xf32>
}

// -----

// Inside the branch, the all-reduce is issued right after its operand's
// producer, ahead of the exponential written before it. Outside, an
// exponential written after the all-reduce's reader keeps its place. The
// branch reads the outside constant rather than a copy of its own.
// CHECK-LABEL: func.func @main(
// CHECK-SAME:      %[[X:[^:]*]]: tensor<4096xf32>, %[[Y:[^:]*]]: tensor<4096xf32>
// CHECK:         %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00>
// CHECK:         "stablehlo.case"
// CHECK-NOT:     stablehlo.constant
// CHECK:         %[[N:.*]] = stablehlo.negate %[[X]]
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.all_reduce"(%[[N]])
// CHECK:         stablehlo.exponential %[[Y]]
// CHECK:         stablehlo.add %[[R]], %[[ONE]]
// CHECK:         stablehlo.return
// CHECK:         stablehlo.return
// CHECK-NEXT:  })
// CHECK:         %[[S:.*]] = "stablehlo.all_reduce"
// CHECK:         }) :
// CHECK-NEXT:    stablehlo.add %[[S]], %[[S]]
// CHECK-NEXT:    stablehlo.exponential

// The report lists each branch's own report (the report written is the
// last split's), and sums the moved collectives over the branches. A branch
// donates none of its parameters, which are its case's operands: branch 0
// counts %x, %y and its result (3 x 16 KiB) though the result has their type.
// REPORT:      "branches": [
// REPORT-NEXT:   {
// REPORT-NEXT:     "barriers": 0,
// REPORT-NEXT:     "branch": 0,
// REPORT-NEXT:     "case": 0,
// REPORT-NEXT:     "moved_collectives": 1,
// REPORT-NEXT:     "rounds": [
// REPORT:            "memory_input_output": 49152,
// REPORT:          "branch": 1,
// REPORT-NEXT:     "case": 0,
// REPORT-NEXT:     "moved_collectives": 0,
// REPORT:      ],
// REPORT:      "moved_collectives": 1,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<4096xf32>) {
  %table = stablehlo.constant dense<[[0], [1]]> : tensor<2x1xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %one = stablehlo.constant dense<1.0> : tensor<4096xf32>
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %row = stablehlo.dynamic_slice %table, %pi, %zero, sizes = [1, 1] : (tensor<2x1xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
  %i = stablehlo.reshape %row : (tensor<1x1xi32>) -> tensor<i32>
  %a = "stablehlo.case"(%i) ({
    %n = stablehlo.negate %x : tensor<4096xf32>
    %e = stablehlo.exponential %y : tensor<4096xf32>
    %r = "stablehlo.all_reduce"(%n) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%l: tensor<f32>, %m: tensor<f32>):
      %s = stablehlo.add %l, %m : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4096xf32>) -> tensor<4096xf32>
    %c = stablehlo.add %r, %one : tensor<4096xf32>
    %d = stablehlo.add %c, %e : tensor<4096xf32>
    stablehlo.return %d : tensor<4096xf32>
  }, {
    %n = stablehlo.abs %x : tensor<4096xf32>
    stablehlo.return %n : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  %t = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %u = stablehlo.add %t, %t : tensor<4096xf32>
  %v = stablehlo.exponential %y : tensor<4096xf32>
  %w = stablehlo.add %u, %v : tensor<4096xf32>
  return %a, %w : tensor<4096xf32>, tensor<4096xf32>
}
