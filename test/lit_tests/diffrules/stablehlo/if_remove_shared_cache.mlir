// RUN: enzymexlamlir-opt %s --remove-unnecessary-enzyme-ops --allow-unregistered-dialect | FileCheck %s

// Caches of the same type pushed in both branches share a single push.
func.func @same_type(%pred: tensor<i1>, %x: tensor<10xf32>) -> tensor<10xf32> {
  %c0 = "enzyme.init"() : () -> !enzyme.Cache<tensor<10xf32>>
  %c1 = "enzyme.init"() : () -> !enzyme.Cache<tensor<10xf32>>
  "stablehlo.if"(%pred) ({
    %a = "test.foo"(%x) : (tensor<10xf32>) -> tensor<10xf32>
    "enzyme.push"(%c0, %a) : (!enzyme.Cache<tensor<10xf32>>, tensor<10xf32>) -> ()
    stablehlo.return
  }, {
    %b = "test.bar"(%x) : (tensor<10xf32>) -> tensor<10xf32>
    "enzyme.push"(%c1, %b) : (!enzyme.Cache<tensor<10xf32>>, tensor<10xf32>) -> ()
    stablehlo.return
  }) : (tensor<i1>) -> ()
  %r = "stablehlo.if"(%pred) ({
    %a = "enzyme.pop"(%c0) : (!enzyme.Cache<tensor<10xf32>>) -> tensor<10xf32>
    %u = "test.use_foo"(%a) : (tensor<10xf32>) -> tensor<10xf32>
    stablehlo.return %u : tensor<10xf32>
  }, {
    %b = "enzyme.pop"(%c1) : (!enzyme.Cache<tensor<10xf32>>) -> tensor<10xf32>
    %u = "test.use_bar"(%b) : (tensor<10xf32>) -> tensor<10xf32>
    stablehlo.return %u : tensor<10xf32>
  }) : (tensor<i1>) -> tensor<10xf32>
  return %r : tensor<10xf32>
}

// CHECK-LABEL: func.func @same_type
// CHECK:         %[[FWD:.+]] = "stablehlo.if"(%{{.+}}) ({
// CHECK-NEXT:      %[[A:.+]] = "test.foo"
// CHECK-NEXT:      stablehlo.return %[[A]] : tensor<10xf32>
// CHECK-NEXT:    }, {
// CHECK-NEXT:      %[[B:.+]] = "test.bar"
// CHECK-NEXT:      stablehlo.return %[[B]] : tensor<10xf32>
// CHECK-NEXT:    }) : (tensor<i1>) -> tensor<10xf32>
// CHECK:         "stablehlo.if"(%{{.+}}) ({
// CHECK-NEXT:      "test.use_foo"(%[[FWD]])
// CHECK:         }, {
// CHECK-NEXT:      "test.use_bar"(%[[FWD]])

// Caches of different shapes share a push of the smaller value padded to the
// larger shape, which is sliced back in the reverse branch.
func.func @different_shapes(%pred: tensor<i1>, %x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c0 = "enzyme.init"() : () -> !enzyme.Cache<tensor<4x8xf32>>
  %c1 = "enzyme.init"() : () -> !enzyme.Cache<tensor<4x6xf32>>
  "stablehlo.if"(%pred) ({
    %a = "test.foo"(%x) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    "enzyme.push"(%c0, %a) : (!enzyme.Cache<tensor<4x8xf32>>, tensor<4x8xf32>) -> ()
    stablehlo.return
  }, {
    %b = "test.bar"(%x) : (tensor<4x8xf32>) -> tensor<4x6xf32>
    "enzyme.push"(%c1, %b) : (!enzyme.Cache<tensor<4x6xf32>>, tensor<4x6xf32>) -> ()
    stablehlo.return
  }) : (tensor<i1>) -> ()
  %r = "stablehlo.if"(%pred) ({
    %a = "enzyme.pop"(%c0) : (!enzyme.Cache<tensor<4x8xf32>>) -> tensor<4x8xf32>
    %u = "test.use_foo"(%a) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    stablehlo.return %u : tensor<4x8xf32>
  }, {
    %b = "enzyme.pop"(%c1) : (!enzyme.Cache<tensor<4x6xf32>>) -> tensor<4x6xf32>
    %u = "test.use_bar"(%b) : (tensor<4x6xf32>) -> tensor<4x8xf32>
    stablehlo.return %u : tensor<4x8xf32>
  }) : (tensor<i1>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @different_shapes
// CHECK:         %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[FWD:.+]] = "stablehlo.if"(%{{.+}}) ({
// CHECK-NEXT:      %[[A:.+]] = "test.foo"
// CHECK-NEXT:      stablehlo.return %[[A]] : tensor<4x8xf32>
// CHECK-NEXT:    }, {
// CHECK-NEXT:      %[[B:.+]] = "test.bar"
// CHECK-NEXT:      %[[PAD:.+]] = stablehlo.pad %[[B]], %[[ZERO]], low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<4x6xf32>, tensor<f32>) -> tensor<4x8xf32>
// CHECK-NEXT:      stablehlo.return %[[PAD]] : tensor<4x8xf32>
// CHECK-NEXT:    }) : (tensor<i1>) -> tensor<4x8xf32>
// CHECK:         "stablehlo.if"(%{{.+}}) ({
// CHECK-NEXT:      "test.use_foo"(%[[FWD]])
// CHECK:         }, {
// CHECK-NEXT:      %[[SLICE:.+]] = stablehlo.slice %[[FWD]] [0:4, 0:6] : (tensor<4x8xf32>) -> tensor<4x6xf32>
// CHECK-NEXT:      "test.use_bar"(%[[SLICE]])

// Caches whose shared shape would take more storage than both are kept apart.
func.func @no_saving(%pred: tensor<i1>, %x: tensor<1x100xf32>) -> tensor<1x100xf32> {
  %c0 = "enzyme.init"() : () -> !enzyme.Cache<tensor<1x100xf32>>
  %c1 = "enzyme.init"() : () -> !enzyme.Cache<tensor<100x1xf32>>
  "stablehlo.if"(%pred) ({
    %a = "test.foo"(%x) : (tensor<1x100xf32>) -> tensor<1x100xf32>
    "enzyme.push"(%c0, %a) : (!enzyme.Cache<tensor<1x100xf32>>, tensor<1x100xf32>) -> ()
    stablehlo.return
  }, {
    %b = "test.bar"(%x) : (tensor<1x100xf32>) -> tensor<100x1xf32>
    "enzyme.push"(%c1, %b) : (!enzyme.Cache<tensor<100x1xf32>>, tensor<100x1xf32>) -> ()
    stablehlo.return
  }) : (tensor<i1>) -> ()
  %r = "stablehlo.if"(%pred) ({
    %a = "enzyme.pop"(%c0) : (!enzyme.Cache<tensor<1x100xf32>>) -> tensor<1x100xf32>
    %u = "test.use_foo"(%a) : (tensor<1x100xf32>) -> tensor<1x100xf32>
    stablehlo.return %u : tensor<1x100xf32>
  }, {
    %b = "enzyme.pop"(%c1) : (!enzyme.Cache<tensor<100x1xf32>>) -> tensor<100x1xf32>
    %u = "test.use_bar"(%b) : (tensor<100x1xf32>) -> tensor<1x100xf32>
    stablehlo.return %u : tensor<1x100xf32>
  }) : (tensor<i1>) -> tensor<1x100xf32>
  return %r : tensor<1x100xf32>
}

// CHECK-LABEL: func.func @no_saving
// CHECK:         %[[FWD:.+]]:2 = "stablehlo.if"(%{{.+}}) ({
// CHECK:         }) : (tensor<i1>) -> (tensor<1x100xf32>, tensor<100x1xf32>)
// CHECK:         "stablehlo.if"(%{{.+}}) ({
// CHECK-NEXT:      "test.use_foo"(%[[FWD]]#0)
// CHECK:         }, {
// CHECK-NEXT:      "test.use_bar"(%[[FWD]]#1)

// Case branches share pushes the same way.
func.func @case(%index: tensor<i32>, %x: tensor<10xf32>) -> tensor<10xf32> {
  %c0 = "enzyme.init"() : () -> !enzyme.Cache<tensor<10xf32>>
  %c1 = "enzyme.init"() : () -> !enzyme.Cache<tensor<10xf32>>
  %c2 = "enzyme.init"() : () -> !enzyme.Cache<tensor<8xf32>>
  "stablehlo.case"(%index) ({
    %a = "test.foo"(%x) : (tensor<10xf32>) -> tensor<10xf32>
    "enzyme.push"(%c0, %a) : (!enzyme.Cache<tensor<10xf32>>, tensor<10xf32>) -> ()
    stablehlo.return
  }, {
    %b = "test.bar"(%x) : (tensor<10xf32>) -> tensor<10xf32>
    "enzyme.push"(%c1, %b) : (!enzyme.Cache<tensor<10xf32>>, tensor<10xf32>) -> ()
    stablehlo.return
  }, {
    %c = "test.baz"(%x) : (tensor<10xf32>) -> tensor<8xf32>
    "enzyme.push"(%c2, %c) : (!enzyme.Cache<tensor<8xf32>>, tensor<8xf32>) -> ()
    stablehlo.return
  }) : (tensor<i32>) -> ()
  %r = "stablehlo.case"(%index) ({
    %a = "enzyme.pop"(%c0) : (!enzyme.Cache<tensor<10xf32>>) -> tensor<10xf32>
    %u = "test.use_foo"(%a) : (tensor<10xf32>) -> tensor<10xf32>
    stablehlo.return %u : tensor<10xf32>
  }, {
    %b = "enzyme.pop"(%c1) : (!enzyme.Cache<tensor<10xf32>>) -> tensor<10xf32>
    %u = "test.use_bar"(%b) : (tensor<10xf32>) -> tensor<10xf32>
    stablehlo.return %u : tensor<10xf32>
  }, {
    %c = "enzyme.pop"(%c2) : (!enzyme.Cache<tensor<8xf32>>) -> tensor<8xf32>
    %u = "test.use_baz"(%c) : (tensor<8xf32>) -> tensor<10xf32>
    stablehlo.return %u : tensor<10xf32>
  }) : (tensor<i32>) -> tensor<10xf32>
  return %r : tensor<10xf32>
}

// CHECK-LABEL: func.func @case
// CHECK:         %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[FWD:.+]] = "stablehlo.case"(%{{.+}}) ({
// CHECK-NEXT:      %[[A:.+]] = "test.foo"
// CHECK-NEXT:      stablehlo.return %[[A]] : tensor<10xf32>
// CHECK-NEXT:    }, {
// CHECK-NEXT:      %[[B:.+]] = "test.bar"
// CHECK-NEXT:      stablehlo.return %[[B]] : tensor<10xf32>
// CHECK-NEXT:    }, {
// CHECK-NEXT:      %[[C:.+]] = "test.baz"
// CHECK-NEXT:      %[[PAD:.+]] = stablehlo.pad %[[C]], %[[ZERO]], low = [0], high = [2], interior = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<10xf32>
// CHECK-NEXT:      stablehlo.return %[[PAD]] : tensor<10xf32>
// CHECK-NEXT:    }) : (tensor<i32>) -> tensor<10xf32>
// CHECK:         "stablehlo.case"(%{{.+}}) ({
// CHECK-NEXT:      "test.use_foo"(%[[FWD]])
// CHECK:         }, {
// CHECK-NEXT:      "test.use_bar"(%[[FWD]])
// CHECK:         }, {
// CHECK-NEXT:      %[[SLICE:.+]] = stablehlo.slice %[[FWD]] [0:8] : (tensor<10xf32>) -> tensor<8xf32>
// CHECK-NEXT:      "test.use_baz"(%[[SLICE]])
