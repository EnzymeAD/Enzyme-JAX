// RUN: rm -rf %t && mkdir -p %t
// RUN: enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null modules=%t/closure entry=closure" %s -o /dev/null
// RUN: cat %t/closure/*.mlir | FileCheck %s --check-prefix=CLOSURE
// RUN: cat %t/closure/*.mlir | FileCheck %s --check-prefix=UNUSED
// RUN: enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null modules=%t/cycle entry=cycle" %s -o /dev/null
// RUN: cat %t/cycle/*.mlir | FileCheck %s --check-prefix=CYCLE
// RUN: enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null modules=%t/shared entry=shared" %s -o /dev/null
// RUN: cat %t/shared/*.mlir | FileCheck %s --check-prefix=SHARED
// RUN: enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null modules=%t/clash entry=clash_with_kernel" %s -o /dev/null
// RUN: cat %t/clash/*.mlir | FileCheck %s --check-prefix=CLASH

// A region module written by distributed-score-exported-program's modules
// option holds the symbols its ops name, and those they name in turn, so it
// can be compiled on its own. Each RUN line writes the one region of one
// entry.

distributed.PhysicalMesh @physical device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}
sdy.mesh @smesh = <["t"=2]>

func.func private @unused(%x: tensor<4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}

func.func private @helper(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x {sdy.sharding = #sdy.sharding_per_value<[<@smesh, [{}]>]>} : tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func private @decomposition(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.custom_call @inner(%x) {called_computations = [@helper]} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func private @callee(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.abs %x : tensor<4xf32>
  return %a : tensor<4xf32>
}

// A composite whose decomposition names @helper, which names a mesh, and a
// custom_call naming @callee; @unused, which nothing names, stays out.
// CLOSURE-LABEL: func.func @kernel
// CLOSURE-DAG:   stablehlo.composite "test.op" {{.*}}decomposition = @decomposition
// CLOSURE-DAG:   stablehlo.custom_call @target({{.*}}called_computations = [@callee]
// CLOSURE-DAG:   func.func private @decomposition
// CLOSURE-DAG:   func.func private @helper
// CLOSURE-DAG:   func.func private @callee
// CLOSURE-DAG:   sdy.mesh @smesh
// UNUSED-NOT:    @unused
func.func @closure(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.composite "test.op" %x {decomposition = @decomposition} : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.custom_call @target(%a) {called_computations = [@callee]} : (tensor<4xf32>) -> tensor<4xf32>
  return %b : tensor<4xf32>
}

func.func private @ping(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.custom_call @inner(%x) {called_computations = [@pong]} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func private @pong(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.custom_call @inner(%x) {called_computations = [@ping]} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

// Functions naming each other are each copied once.
// CYCLE-LABEL: func.func @kernel
// CYCLE:       called_computations = [@ping]
// CYCLE-DAG:   func.func private @ping
// CYCLE-DAG:   func.func private @pong
// CYCLE-NOT:   func.func private @p{{.*}}_
func.func @cycle(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.custom_call @target(%x) {called_computations = [@ping]} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func private @left(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.custom_call @inner(%x) {called_computations = [@callee]} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func private @right(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.custom_call @inner(%x) {called_computations = [@callee]} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

// A function two copies name, already in the module when the second names
// it, is copied once.
// SHARED-LABEL: func.func @kernel
// SHARED:       func.func private @callee
// SHARED-NOT:   func.func private @callee
func.func @shared(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.custom_call @target(%x) {called_computations = [@left, @right]} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func private @kernel(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.custom_call @inner(%x) {called_computations = [@kernel_0]} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func private @kernel_0(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.sine %x : tensor<4xf32>
  return %a : tensor<4xf32>
}

// A function named @kernel, the region module's own function: its copy is
// renamed, and so is the copy of @kernel_0, whose name the first copy takes.
// Each reference follows its function's copy.
// CLASH:       func.func @kernel(
// CLASH:         stablehlo.composite "test.op" {{.*}}decomposition = @[[OUTER:[a-z_0-9]+]]
// CLASH:       func.func private @[[OUTER]](
// CLASH-NEXT:    called_computations = [@[[INNER:[a-z_0-9]+]]]
// CLASH:       func.func private @[[INNER]](
// CLASH-NEXT:    stablehlo.sine
func.func @clash_with_kernel(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.composite "test.op" %x {decomposition = @kernel} : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}
