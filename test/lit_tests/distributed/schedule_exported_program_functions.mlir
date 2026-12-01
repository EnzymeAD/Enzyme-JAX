// RUN: enzymexlamlir-opt --distributed-schedule-exported-program="schedule=identity entry=custom_call_callee" %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-schedule-exported-program="schedule=identity entry=callee_with_composite" %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-schedule-exported-program="schedule=identity entry=callee_naming_mesh" %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-schedule-exported-program="schedule=identity entry=callee_named_main" %s -o /dev/null

// The module the HLO round trip exports holds the symbols the entry names, and
// those they name in turn, so the exporter can convert the ops that name them.
// Each RUN line schedules one entry, which fails to export or crashes the
// exporter when the module lacks a symbol or binds a name to the wrong one.

distributed.PhysicalMesh @physical device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}
sdy.mesh @mesh = <["t"=2]>

func.func private @callee(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.abs %x : tensor<4096xf32>
  return %a : tensor<4096xf32>
}

// A custom_call naming a function through called_computations.
func.func @custom_call_callee(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.custom_call @target(%x) {called_computations = [@callee]} : (tensor<4096xf32>) -> tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  return %r : tensor<4096xf32>
}

func.func private @decomposition(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  return %a : tensor<4096xf32>
}

func.func private @composite_callee(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.composite "test.op" %x {decomposition = @decomposition} : (tensor<4096xf32>) -> tensor<4096xf32>
  return %a : tensor<4096xf32>
}

// A called computation holding a composite, whose decomposition the module
// needs as well.
func.func @callee_with_composite(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.custom_call @target(%x) {called_computations = [@composite_callee]} : (tensor<4096xf32>) -> tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  return %r : tensor<4096xf32>
}

func.func private @mesh_callee(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "t">]>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  return %r : tensor<4096xf32>
}

// A called computation naming an sdy.mesh the entry doesn't name: the mesh
// comes with the function.
func.func @callee_naming_mesh(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.custom_call @target(%x) {called_computations = [@mesh_callee]} : (tensor<4096xf32>) -> tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  return %r : tensor<4096xf32>
}

func.func private @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.abs %x : tensor<4096xf32>
  return %a : tensor<4096xf32>
}

// A called computation named @main, the name the exported entry takes: the
// copy is renamed. Were @main bound to the entry instead, the entry would call
// itself and the exporter would recurse without end.
func.func @callee_named_main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.custom_call @target(%x) {called_computations = [@main]} : (tensor<4096xf32>) -> tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  return %r : tensor<4096xf32>
}
