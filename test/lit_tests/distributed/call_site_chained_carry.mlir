// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function %s | FileCheck %s --check-prefixes=CHECK,CONVERT
// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function --materialize-distributed-collectives %s | FileCheck %s --check-prefixes=CHECK,MATERIALIZE

// A callee shared by two call sites, in the shape of a scan body: stacked
// weights, one layer sliced from them and contracted with a carry that is
// chained from one call to the next. The carry's loop through the contraction
// asks the contracted and the output dimension to share one axis, but both come
// from one weights tensor, so the loop must break somewhere. ConvertMain anchors
// each callee result to the output contract it writes, so that Materialize's
// rebuild of the analysis keeps the result there wherever it puts the break.

// The weights pass through and the carry is chained. Both call sites share the
// body's axes, and the body yields its results through their anchors. After
// materialization the carry's forced break is a collective before its anchor.
// CHECK-LABEL: module @chained_carry_slice_dot
// CHECK: distributed.DistributedCall @body
// CHECK: axes (%[[B0:[0-9]+]] : {{.*}}, %[[B1:[0-9]+]] : {{.*}}, %[[B2:[0-9]+]] : {{.*}}, %[[B3:[0-9]+]] : {{.*}})
// CHECK: distributed.DistributedCall @body
// CHECK: axes (%[[B0]] : {{.*}}, %[[B1]] : {{.*}}, %[[B2]] : {{.*}}, %[[B3]] : {{.*}})
// CHECK: "distributed.DistributedFunction"(%[[B0]], %[[B1]], %[[B2]], %[[B3]])
// CHECK-SAME: sym_name = "body"
// CHECK-NEXT: ^bb0(%[[WS:[^:]*]]: tensor<4x64x64xf32>
// CHECK: %[[T:.*]] = stablehlo.tanh
// CONVERT: %[[WA:.*]] = distributed.AnchorPartitioning %[[WS]]
// CONVERT: %[[XA:.*]] = distributed.AnchorPartitioning %[[T]]
// CONVERT: distributed.DistributedYield (%[[WA]] : tensor<4x64x64xf32>, %[[XA]] : tensor<64x64xf32>)
// MATERIALIZE: %[[L:.*]] = distributed.CastGlobalToLocal %[[T]]
// MATERIALIZE: %[[C:.*]] = distributed.Collective %[[L]]
// MATERIALIZE: %[[W:.*]] = distributed.Await %[[C]]
// MATERIALIZE: %[[G:.*]] = distributed.CastLocalToGlobal %[[W]]
// MATERIALIZE: %[[XA:.*]] = distributed.AnchorPartitioning %[[G]]
// MATERIALIZE: distributed.DistributedYield (%{{.*}} : tensor<4x64x64xf32>, %[[XA]] : tensor<64x64xf32>)
module @chained_carry_slice_dot {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func public @main(%x: tensor<64x64xf32>, %ws: tensor<4x64x64xf32>) -> tensor<64x64xf32> {
    %r0:2 = func.call @body(%ws, %x) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>)
    %r1:2 = func.call @body(%r0#0, %r0#1) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>)
    return %r1#1 : tensor<64x64xf32>
  }
  func.func private @body(%ws: tensor<4x64x64xf32>, %x: tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>) {
    %sl = stablehlo.slice %ws [0:1, 0:64, 0:64] : (tensor<4x64x64xf32>) -> tensor<1x64x64xf32>
    %w = stablehlo.reshape %sl : (tensor<1x64x64xf32>) -> tensor<64x64xf32>
    %d = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %t = stablehlo.tanh %d : tensor<64x64xf32>
    return %ws, %t : tensor<4x64x64xf32>, tensor<64x64xf32>
  }
}

// -----

// One call site: nothing closes the carry's loop, so its anchor adds no break.
// CHECK-LABEL: module @negative_single_call_slice_dot
// CHECK: sym_name = "body"
// CHECK: %[[T:.*]] = stablehlo.tanh
// CHECK-NOT: distributed.Collective
// CHECK: distributed.AnchorPartitioning %[[T]]
module @negative_single_call_slice_dot {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func public @main(%x: tensor<64x64xf32>, %ws: tensor<4x64x64xf32>) -> tensor<64x64xf32> {
    %r0:2 = func.call @body(%ws, %x) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>)
    return %r0#1 : tensor<64x64xf32>
  }
  func.func private @body(%ws: tensor<4x64x64xf32>, %x: tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>) {
    %sl = stablehlo.slice %ws [0:1, 0:64, 0:64] : (tensor<4x64x64xf32>) -> tensor<1x64x64xf32>
    %w = stablehlo.reshape %sl : (tensor<1x64x64xf32>) -> tensor<64x64xf32>
    %d = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %t = stablehlo.tanh %d : tensor<64x64xf32>
    return %ws, %t : tensor<4x64x64xf32>, tensor<64x64xf32>
  }
}

// -----

// The weights are not returned and the second call reads them from the
// program's input. The chained carry alone closes the loop, so it still breaks.
// CHECK-LABEL: module @weights_not_returned
// CHECK: sym_name = "body"
// CHECK: %[[T:.*]] = stablehlo.tanh
// CONVERT: %[[XA:.*]] = distributed.AnchorPartitioning %[[T]]
// MATERIALIZE: %[[XA:.*]] = distributed.AnchorPartitioning
// CHECK: distributed.DistributedYield (%[[XA]] : tensor<64x64xf32>)
module @weights_not_returned {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func public @main(%x: tensor<64x64xf32>, %ws: tensor<4x64x64xf32>) -> tensor<64x64xf32> {
    %r0 = func.call @body(%ws, %x) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %r1 = func.call @body(%ws, %r0) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    return %r1 : tensor<64x64xf32>
  }
  func.func private @body(%ws: tensor<4x64x64xf32>, %x: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %sl = stablehlo.slice %ws [0:1, 0:64, 0:64] : (tensor<4x64x64xf32>) -> tensor<1x64x64xf32>
    %w = stablehlo.reshape %sl : (tensor<1x64x64xf32>) -> tensor<64x64xf32>
    %d = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %t = stablehlo.tanh %d : tensor<64x64xf32>
    return %t : tensor<64x64xf32>
  }
}

// -----

// The carry is not chained: both calls read the program's input, so nothing
// closes a loop through the body and its anchor adds no break.
// CHECK-LABEL: module @negative_carry_not_chained
// CHECK: sym_name = "body"
// CHECK: %[[T:.*]] = stablehlo.tanh
// CHECK-NOT: distributed.Collective
// CHECK: distributed.AnchorPartitioning %[[T]]
module @negative_carry_not_chained {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func public @main(%x: tensor<64x64xf32>, %ws: tensor<4x64x64xf32>) -> (tensor<64x64xf32>, tensor<64x64xf32>) {
    %r0:2 = func.call @body(%ws, %x) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>)
    %r1:2 = func.call @body(%r0#0, %x) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>)
    return %r0#1, %r1#1 : tensor<64x64xf32>, tensor<64x64xf32>
  }
  func.func private @body(%ws: tensor<4x64x64xf32>, %x: tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>) {
    %sl = stablehlo.slice %ws [0:1, 0:64, 0:64] : (tensor<4x64x64xf32>) -> tensor<1x64x64xf32>
    %w = stablehlo.reshape %sl : (tensor<1x64x64xf32>) -> tensor<64x64xf32>
    %d = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %t = stablehlo.tanh %d : tensor<64x64xf32>
    return %ws, %t : tensor<4x64x64xf32>, tensor<64x64xf32>
  }
}

// -----

// An add in place of the contraction lays the carry's columns on the weights'
// last dimension both going in and coming out, so the loop closes without a
// break and the anchor adds none.
// CHECK-LABEL: module @negative_chained_carry_slice_add
// CHECK: sym_name = "body"
// CHECK: %[[T:.*]] = stablehlo.tanh
// CHECK-NOT: distributed.Collective
// CHECK: distributed.AnchorPartitioning %[[T]]
module @negative_chained_carry_slice_add {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func public @main(%x: tensor<64x64xf32>, %ws: tensor<4x64x64xf32>) -> tensor<64x64xf32> {
    %r0:2 = func.call @body(%ws, %x) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>)
    %r1:2 = func.call @body(%r0#0, %r0#1) : (tensor<4x64x64xf32>, tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>)
    return %r1#1 : tensor<64x64xf32>
  }
  func.func private @body(%ws: tensor<4x64x64xf32>, %x: tensor<64x64xf32>) -> (tensor<4x64x64xf32>, tensor<64x64xf32>) {
    %sl = stablehlo.slice %ws [0:1, 0:64, 0:64] : (tensor<4x64x64xf32>) -> tensor<1x64x64xf32>
    %w = stablehlo.reshape %sl : (tensor<1x64x64xf32>) -> tensor<64x64xf32>
    %a = stablehlo.add %x, %w : tensor<64x64xf32>
    %t = stablehlo.tanh %a : tensor<64x64xf32>
    return %ws, %t : tensor<4x64x64xf32>, tensor<64x64xf32>
  }
}
