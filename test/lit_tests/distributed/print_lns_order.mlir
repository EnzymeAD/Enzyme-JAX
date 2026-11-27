// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="order=true" %s -o /dev/null 2>&1 | FileCheck %s

// The order one device runs a program in, call sites unrolled, with each
// step's producers. The pipeline converts only `main`, so each case is a split
// with its own `main`, named in its comment.

// order_two_matmuls: two kernels, then each kernel's edge reading it, and
// `end` reading both edges.
// CHECK: remark: order
// CHECK-NEXT: step 0: kernel 0 call 0 inputs [input]
// CHECK-NEXT: step 1: kernel 1 call 0 inputs [input]
// CHECK-NEXT: step 2: edge 0 call 0 inputs [0]
// CHECK-NEXT: step 3: edge 1 call 0 inputs [1]
// CHECK-NEXT: step 4: end call 0 inputs [2 3]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %0, %1 : tensor<1x1xf32>, tensor<1x1xf32>
  }
}

// -----

// order_shared_callee: a layer called twice. Its steps appear once per call,
// as calls 1 and 2. The second call's input is the first call's result
// (step 4), where the first call's input is main's argument. The residual
// into each call's last kernel is that call's own input.
// CHECK: remark: order
// CHECK-NEXT: step 0: kernel 0 call 1 inputs [input]
// CHECK-NEXT: step 1: edge 0 call 1 inputs [0]
// CHECK-NEXT: step 2: kernel 1 call 1 inputs [1 input]
// CHECK-NEXT: step 3: edge 1 call 1 inputs [2]
// CHECK-NEXT: step 4: kernel 2 call 1 inputs [input 3]
// CHECK-NEXT: step 5: kernel 0 call 2 inputs [4 input]
// CHECK-NEXT: step 6: edge 0 call 2 inputs [5]
// CHECK-NEXT: step 7: kernel 1 call 2 inputs [6 input]
// CHECK-NEXT: step 8: edge 1 call 2 inputs [7]
// CHECK-NEXT: step 9: kernel 2 call 2 inputs [4 8]
// CHECK-NEXT: step 10: end call 0 inputs [9]
module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func private @layer(%h: tensor<8x16xf32>, %w: tensor<16x16xf32>, %cos: tensor<8x4x4xf32>) -> tensor<8x16xf32> {
    %0 = stablehlo.dot_general %h, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %1 = stablehlo.reshape %0 : (tensor<8x16xf32>) -> tensor<8x4x4xf32>
    %2 = stablehlo.multiply %1, %cos : tensor<8x4x4xf32>
    %3 = stablehlo.reshape %2 : (tensor<8x4x4xf32>) -> tensor<8x16xf32>
    %4 = stablehlo.add %h, %3 : tensor<8x16xf32>
    return %4 : tensor<8x16xf32>
  }
  func.func @main(%x: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w0: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}, %w1: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}, %cos: tensor<8x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}) -> tensor<8x16xf32> {
    %0 = func.call @layer(%x, %w0, %cos) : (tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x4x4xf32>) -> tensor<8x16xf32>
    %1 = func.call @layer(%0, %w1, %cos) : (tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x4x4xf32>) -> tensor<8x16xf32>
    return %1 : tensor<8x16xf32>
  }
}

// -----

// order_argument_edge: edges reading main's arguments have the input `input`.
// CHECK: remark: order
// CHECK-NEXT: step 0: edge 0 call 0 inputs [input]
// CHECK-NEXT: step 1: edge 1 call 0 inputs [input]
// CHECK-NEXT: step 2: kernel 0 call 0 inputs [0 1]
// CHECK-NEXT: step 3: edge 2 call 0 inputs [2]
// CHECK-NEXT: step 4: end call 0 inputs [3]
module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func @main(%q: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {}]>}, %k: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model", "tile"}, {}]>}) {
    %0 = stablehlo.custom_call @enzymexla_reshard_point(%q) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=4, j=8, k=4}, custom>} : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.custom_call @enzymexla_reshard_point(%k) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=16, j=8, k=16}, custom>} : (tensor<16x8xf32>) -> tensor<16x8xf32>
    %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}]>]>} : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    return %2 : tensor<4x16xf32>
  }
}

// -----

// order_return_edge: `end` reads the edge into main's result.
// CHECK: remark: order
// CHECK-NEXT: step 0: kernel 0 call 0 inputs [input]
// CHECK-NEXT: step 1: edge 0 call 0 inputs [0]
// CHECK-NEXT: step 2: end call 0 inputs [1]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
    %0 = stablehlo.negate %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
    %1 = stablehlo.custom_call @enzymexla_reshard_point(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, l]) {i=8, j=8, k=8, l=8}, custom>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
    return %1 : tensor<8x8xf32>
  }
}

// -----

// order_nested_call: main calls @outer twice, @outer calls @inner, and main
// then calls @inner. Instances number in visiting order: 1 and 3 for @outer,
// 2 and 4 for the @inner it calls, 5 for main's @inner. The second @outer's
// kernel reads the edge inside the first @outer's @inner (step 3), and main's
// @inner reads the second @outer's @inner (step 7), each two calls out.
// CHECK: remark: order
// CHECK-NEXT: step 0: kernel 1 call 1 inputs [input]
// CHECK-NEXT: step 1: edge 0 call 2 inputs [0]
// CHECK-NEXT: step 2: kernel 0 call 2 inputs [1 input]
// CHECK-NEXT: step 3: edge 1 call 2 inputs [2]
// CHECK-NEXT: step 4: kernel 1 call 3 inputs [3]
// CHECK-NEXT: step 5: edge 0 call 4 inputs [4]
// CHECK-NEXT: step 6: kernel 0 call 4 inputs [5 input]
// CHECK-NEXT: step 7: edge 1 call 4 inputs [6]
// CHECK-NEXT: step 8: edge 0 call 5 inputs [7]
// CHECK-NEXT: step 9: kernel 0 call 5 inputs [8 input]
// CHECK-NEXT: step 10: edge 1 call 5 inputs [9]
// CHECK-NEXT: step 11: end call 0 inputs [10]
module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func private @inner(%h: tensor<8x16xf32>, %w: tensor<16x16xf32>) -> tensor<8x16xf32> {
    %0 = stablehlo.dot_general %h, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    return %0 : tensor<8x16xf32>
  }
  func.func private @outer(%h: tensor<8x16xf32>, %w: tensor<16x16xf32>) -> tensor<8x16xf32> {
    %0 = stablehlo.negate %h : tensor<8x16xf32>
    %1 = func.call @inner(%0, %w) : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    return %1 : tensor<8x16xf32>
  }
  func.func @main(%x: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}) -> tensor<8x16xf32> {
    %0 = func.call @outer(%x, %w) : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %1 = func.call @outer(%0, %w) : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %2 = func.call @inner(%1, %w) : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    return %2 : tensor<8x16xf32>
  }
}

// -----

// order_two_results: a kernel with two results (a two-operand sort), which
// main returns. `end` reads each result apart, the second as `2#1`.
// CHECK: remark: order
// CHECK: step 2: kernel 0 call 0 inputs
// CHECK-NEXT: step 3: end call 0 inputs [2 2#1]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%a: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %b: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}, tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0:2 = "stablehlo.sort"(%a, %b) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>, %u: tensor<i32>, %v: tensor<i32>):
      %c = stablehlo.compare GT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) {dimension = 1 : i64, is_stable = true} : (tensor<8x4xf32>, tensor<8x4xi32>) -> (tensor<8x4xf32>, tensor<8x4xi32>)
    return %0#0, %0#1 : tensor<8x4xf32>, tensor<8x4xi32>
  }
}
