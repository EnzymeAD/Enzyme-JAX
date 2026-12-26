// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{multirotate_custom_call=1 dus_to_pad_comm=0 dus_of_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// A call on a window of the operand of another call. Rows 0..110 of 112 on
// two devices are 56 and 55 rows of the 56 each device holds, so the slice
// moves no data and the narrow call reads the results of the wide one.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_window(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>) {
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  return %wide#1, %narrow#0, %narrow#1 : tensor<4x112x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @reuse_window
// CHECK-NEXT: %[[WIDE:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0"
// CHECK-NEXT: %[[N0:.+]] = stablehlo.slice %[[WIDE]]#0 [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-NEXT: %[[N1:.+]] = stablehlo.slice %[[WIDE]]#1 [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-NEXT: return %[[WIDE]]#1, %[[N0]], %[[N1]]

// -----

// The windows are found through chains of slices (rows 7..117 inside rows
// 7..118 of %root), and the wide call moves up to the narrow one that comes
// before it. Results nobody uses get no slice.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_later_call_through_slices(
    %root: tensor<4x126x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x112x112xf32>) {
  %s6 = stablehlo.slice %root [0:4, 6:118, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x126x112xf32>) -> tensor<4x112x112xf32>
  %s7 = stablehlo.slice %root [0:4, 7:119, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x126x112xf32>) -> tensor<4x112x112xf32>
  %s = stablehlo.slice %s6 [0:4, 1:112, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %narrow:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %wide:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s7) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  return %narrow#1, %narrow#6, %wide#4 : tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x112x112xf32>
}

// CHECK-LABEL: func.func @reuse_later_call_through_slices
// CHECK-NEXT: %[[S7:.+]] = stablehlo.slice %arg0 [0:4, 7:119, 0:112]
// CHECK-NEXT: %[[WIDE:.+]]:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S7]]) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0"
// CHECK-NEXT: %[[N1:.+]] = stablehlo.slice %[[WIDE]]#1 [0:4, 0:111, 0:112]
// CHECK-NEXT: %[[N6:.+]] = stablehlo.slice %[[WIDE]]#6 [0:4, 0:111, 0:112]
// CHECK-NEXT: return %[[N1]], %[[N6]], %[[WIDE]]#4

// -----

// A window that starts inside the operand: rows 8..119 of 128 on two devices
// are rows 8..63 and 64..119, each on the device that holds them. The wide
// call only has to compute the rotations the narrow one is used for.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_centered_window(
    %a: tensor<4x128x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x128x112xf32>) {
  %s = stablehlo.slice %a [0:4, 8:120, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> tensor<4x112x112xf32>
  %narrow:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=2,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %wide:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> (tensor<4x128x112xf32>, tensor<4x128x112xf32>, tensor<4x128x112xf32>)
  return %narrow#1, %wide#2 : tensor<4x112x112xf32>, tensor<4x128x112xf32>
}

// CHECK-LABEL: func.func @reuse_centered_window
// CHECK-NEXT: %[[WIDE:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0"
// CHECK-NEXT: %[[N1:.+]] = stablehlo.slice %[[WIDE]]#0 [0:4, 8:120, 0:112]
// CHECK-NEXT: return %[[N1]], %[[WIDE]]#2

// -----

// Calls on the same operand. The one that rotates right by up to 2 rows is
// read from the one that rotates right by up to 3, which is defined after
// it. The range of a call is not extended, so the call that rotates left
// stays.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_same_operand(
    %a: tensor<4x128x128xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>) {
  %r2:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=0,right_amount=2,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x128xf32>) -> (tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>)
  %r3:4 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=0,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x128xf32>) -> (tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>)
  %l2:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=2,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x128xf32>) -> (tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>)
  return %r2#1, %r3#3, %l2#0 : tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>
}

// CHECK-LABEL: func.func @reuse_same_operand
// CHECK-NEXT: %[[R3:.+]]:4 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=1,left_amount=0,right_amount=3,bufferize=0"
// CHECK-NEXT: %[[L2:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=1,left_amount=2,right_amount=0,bufferize=0"
// CHECK-NEXT: return %[[R3]]#1, %[[R3]]#3, %[[L2]]#0

// -----

// The neutral result of a call is its operand: a call on it along the same
// dimension reads the other results of that call.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_through_neutral_result(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<16xf32>, tensor<16xf32>) {
  %wide:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%wide#3) {backend_config = "dimension=0,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>)
  return %wide#2, %narrow#1 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_through_neutral_result
// CHECK-NEXT: %[[WIDE:.+]]:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=0,left_amount=3,right_amount=3,bufferize=0"
// CHECK-NEXT: return %[[WIDE]]#2, %[[WIDE]]#4

// -----

// %other is only used through its neutral result, by %narrow. Once %narrow
// reads the results of %wide, %other has no user left and goes as well.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_drops_call_without_users(
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<16x16xf32>, tensor<16x16xf32>) {
  %other:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, [{"x"}, {}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>)
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%other#1) {backend_config = "dimension=0,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, [{"x"}, {}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>)
  %wide:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=0,right_amount=2,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, [{"x"}, {}]>, <@mesh, [{"x"}, {}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>)
  return %narrow#1, %wide#2 : tensor<16x16xf32>, tensor<16x16xf32>
}

// CHECK-LABEL: func.func @reuse_drops_call_without_users
// CHECK-NEXT: %[[WIDE:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=0,left_amount=0,right_amount=2,bufferize=0"
// CHECK-NEXT: return %[[WIDE]]#1, %[[WIDE]]#2

// -----

// Replacing %narrow1 puts %narrow2 on a window of %wide1#1, which %wide2
// rotates, so %narrow2 is replaced next.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_repeats(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>) {
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %wide1:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow1:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %wide2:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%wide1#1) {backend_config = "dimension=2,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow2:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%narrow1#1) {backend_config = "dimension=2,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  return %wide2#0, %narrow2#0 : tensor<4x112x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @reuse_repeats
// CHECK-NEXT: %[[WIDE1:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0"
// CHECK-NEXT: %[[WIDE2:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[WIDE1]]#1) {backend_config = "dimension=2,left_amount=1,right_amount=0,bufferize=0"
// CHECK-NEXT: %[[N:.+]] = stablehlo.slice %[[WIDE2]]#0 [0:4, 0:111, 0:112]
// CHECK-NEXT: return %[[WIDE2]]#0, %[[N]]

// -----

// Three nested windows, the narrowest call first. Each narrower call reads
// the widest one directly, not a slice of a call that is replaced itself.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_widest_call(
    %a: tensor<4x128x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>, tensor<4x128x112xf32>) {
  %s1 = stablehlo.slice %a [0:4, 8:120, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> tensor<4x112x112xf32>
  %s2 = stablehlo.slice %s1 [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s2) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %middle:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s1) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> (tensor<4x128x112xf32>, tensor<4x128x112xf32>)
  return %middle#1, %narrow#1, %wide#1 : tensor<4x112x112xf32>, tensor<4x111x112xf32>, tensor<4x128x112xf32>
}

// CHECK-LABEL: func.func @reuse_widest_call
// CHECK-NEXT: %[[WIDE:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: %[[N:.+]] = stablehlo.slice %[[WIDE]]#1 [0:4, 8:119, 0:112]
// CHECK-NEXT: %[[M:.+]] = stablehlo.slice %[[WIDE]]#1 [0:4, 8:120, 0:112]
// CHECK-NEXT: return %[[M]], %[[N]], %[[WIDE]]#1

// -----

// One result with a user that communicates (a pad at the low end of the
// sharded dimension) may go behind a slice of that dimension.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_one_communicating_result(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x111x112xf32>) {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %wide:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %p0 = stablehlo.pad %narrow#0, %cst, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>, tensor<f32>) -> tensor<4x112x112xf32>
  return %wide#0, %p0, %narrow#2 : tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @reuse_one_communicating_result
// CHECK: %[[WIDE:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: %[[N0:.+]] = stablehlo.slice %[[WIDE]]#0 [0:4, 0:111, 0:112]
// CHECK-NEXT: %[[N2:.+]] = stablehlo.slice %[[WIDE]]#2 [0:4, 0:111, 0:112]
// CHECK-NEXT: %[[P0:.+]] = stablehlo.pad %[[N0]],
// CHECK-NEXT: return %[[WIDE]]#0, %[[P0]], %[[N2]]

// -----

// The limit is on slices of a sharded dimension. Behind a slice of another
// dimension XLA still sees what the users of the results read, so two
// results with users that communicate go to the wide call as well.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_two_communicating_results_unsharded_slice(
    %a: tensor<4x111x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x111x112xf32>, tensor<2x112x112xf32>, tensor<2x112x112xf32>) {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %s = stablehlo.slice %a [0:2, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> tensor<2x111x112xf32>
  %wide:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %narrow:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<2x111x112xf32>) -> (tensor<2x111x112xf32>, tensor<2x111x112xf32>, tensor<2x111x112xf32>)
  %p0 = stablehlo.pad %narrow#0, %cst, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<2x111x112xf32>, tensor<f32>) -> tensor<2x112x112xf32>
  %p2 = stablehlo.pad %narrow#2, %cst, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<2x111x112xf32>, tensor<f32>) -> tensor<2x112x112xf32>
  return %wide#0, %p0, %p2 : tensor<4x111x112xf32>, tensor<2x112x112xf32>, tensor<2x112x112xf32>
}

// CHECK-LABEL: func.func @reuse_two_communicating_results_unsharded_slice
// CHECK: %[[WIDE:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: %[[N0:.+]] = stablehlo.slice %[[WIDE]]#0 [0:2, 0:111, 0:112]
// CHECK-NEXT: %[[N2:.+]] = stablehlo.slice %[[WIDE]]#2 [0:2, 0:111, 0:112]
// CHECK-NEXT: %[[P0:.+]] = stablehlo.pad %[[N0]],
// CHECK-NEXT: %[[P2:.+]] = stablehlo.pad %[[N2]],
// CHECK-NEXT: return %[[WIDE]]#0, %[[P0]], %[[P2]]

// -----

// Two results with users that communicate stay on the narrow call: behind
// slices of the sharded dimension XLA would no longer join their two halos
// into one.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @keep_two_communicating_results(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>) {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %wide:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %p0 = stablehlo.pad %narrow#0, %cst, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>, tensor<f32>) -> tensor<4x112x112xf32>
  %p2 = stablehlo.pad %narrow#2, %cst, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>, tensor<f32>) -> tensor<4x112x112xf32>
  return %wide#0, %p0, %p2 : tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>
}

// CHECK-LABEL: func.func @keep_two_communicating_results
// CHECK: %[[S:.+]] = stablehlo.slice %arg0 [0:4, 0:111, 0:112]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S]])

// -----

// Rows 1..111 of 112 on two devices take row 56 from the second device to
// the first: the slice moves data, so both calls stay.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @keep_window_that_moves_data(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>) {
  %s = stablehlo.slice %a [0:4, 1:112, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  return %wide#1, %narrow#1 : tensor<4x112x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @keep_window_that_moves_data
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg0 [0:4, 1:112, 0:112]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S]])

// -----

// A rotation wraps around at the ends of its operand: a slice along the
// rotated dimension gives other rotations, so both calls stay.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @keep_window_along_rotation(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x112x111xf32>) {
  %s = stablehlo.slice %a [0:4, 0:112, 0:111] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x112x111xf32>
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x111xf32>) -> (tensor<4x112x111xf32>, tensor<4x112x111xf32>)
  return %wide#1, %narrow#1 : tensor<4x112x112xf32>, tensor<4x112x111xf32>
}

// CHECK-LABEL: func.func @keep_window_along_rotation
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg0 [0:4, 0:112, 0:111]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S]])

// -----

// The wide call rotates left by one row; the narrow one is used for a
// rotation to the right, which the wide call does not compute.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_rotation_not_computed(
    %a: tensor<100x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
    -> (tensor<100x16xf32>, tensor<4x16xf32>) {
  %s = stablehlo.slice %a [0:4, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<100x16xf32>) -> tensor<4x16xf32>
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>]>} : (tensor<100x16xf32>) -> (tensor<100x16xf32>, tensor<100x16xf32>)
  %narrow:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=1,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>]>} : (tensor<4x16xf32>) -> (tensor<4x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>)
  return %wide#0, %narrow#2 : tensor<100x16xf32>, tensor<4x16xf32>
}

// CHECK-LABEL: func.func @keep_rotation_not_computed
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg0 [0:4, 0:16]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0"
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S]]) {backend_config = "dimension=1,left_amount=1,right_amount=1,bufferize=0"

// -----

// Calls that differ in bufferize stay apart.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @keep_other_bufferize(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>) {
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=1", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  return %wide#1, %narrow#1 : tensor<4x112x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @keep_other_bufferize
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg0 [0:4, 0:111, 0:112]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0"
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S]]) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=1"

// -----

// The operand of the wide call is defined after the narrow call, so the wide
// call cannot move up to it.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @keep_operand_defined_later(
    %root: tensor<4x126x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x111x112xf32>, tensor<4x112x112xf32>) {
  %s = stablehlo.slice %root [0:4, 7:118, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x126x112xf32>) -> tensor<4x111x112xf32>
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %w = stablehlo.slice %root [0:4, 7:119, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x126x112xf32>) -> tensor<4x112x112xf32>
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%w) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  return %narrow#1, %wide#1 : tensor<4x111x112xf32>, tensor<4x112x112xf32>
}

// CHECK-LABEL: func.func @keep_operand_defined_later
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg0 [0:4, 7:118, 0:112]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S]])
// CHECK-NEXT: %[[W:.+]] = stablehlo.slice %arg0 [0:4, 7:119, 0:112]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[W]])

// -----

// Calls with different shardings stay apart.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @keep_other_sharding(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>) {
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"x"}]>, <@mesh, [{}, {}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  return %wide#1, %narrow#1 : tensor<4x112x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @keep_other_sharding
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg0 [0:4, 0:111, 0:112]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S]])

// -----

// A call whose results are not sharded as its operand is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_results_sharded_unlike_operand(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<16xf32>, tensor<16xf32>) {
  %c1:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>, <@mesh, [{}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>)
  %c2:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>, <@mesh, [{}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>)
  return %c1#1, %c2#1 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @keep_results_sharded_unlike_operand
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)

// -----

// Rows 0..3 and rows 1..4: neither window contains the other.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_window_not_contained(
    %a: tensor<6x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
    -> (tensor<4x16xf32>, tensor<4x16xf32>) {
  %s0 = stablehlo.slice %a [0:4, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<6x16xf32>) -> tensor<4x16xf32>
  %s1 = stablehlo.slice %a [1:5, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<6x16xf32>) -> tensor<4x16xf32>
  %c0:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s0) {backend_config = "dimension=1,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>]>} : (tensor<4x16xf32>) -> (tensor<4x16xf32>, tensor<4x16xf32>)
  %c1:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s1) {backend_config = "dimension=1,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>]>} : (tensor<4x16xf32>) -> (tensor<4x16xf32>, tensor<4x16xf32>)
  return %c0#1, %c1#1 : tensor<4x16xf32>, tensor<4x16xf32>
}

// CHECK-LABEL: func.func @keep_window_not_contained
// CHECK-NEXT: %[[S0:.+]] = stablehlo.slice %arg0 [0:4, 0:16]
// CHECK-NEXT: %[[S1:.+]] = stablehlo.slice %arg0 [1:5, 0:16]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S0]])
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S1]])

// -----

// Every other row is not a window: slices with a stride are not looked
// through.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_strided_slice(
    %a: tensor<6x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
    -> (tensor<6x16xf32>, tensor<3x16xf32>) {
  %s = stablehlo.slice %a [0:6:2, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<6x16xf32>) -> tensor<3x16xf32>
  %wide:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>]>} : (tensor<6x16xf32>) -> (tensor<6x16xf32>, tensor<6x16xf32>)
  %narrow:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=1,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>]>} : (tensor<3x16xf32>) -> (tensor<3x16xf32>, tensor<3x16xf32>)
  return %wide#1, %narrow#1 : tensor<6x16xf32>, tensor<3x16xf32>
}

// CHECK-LABEL: func.func @keep_strided_slice
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg0 [0:6:2, 0:16]
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NEXT: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S]])

// -----

// Calls that rotate along different dimensions stay apart.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @keep_other_dimension(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>) {
  %cx:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %cy:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  return %cx#1, %cy#1 : tensor<4x112x112xf32>, tensor<4x112x112xf32>
}

// CHECK-LABEL: func.func @keep_other_dimension
// CHECK-NEXT: %[[CX:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=2,
// CHECK-NEXT: %[[CY:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=1,
// CHECK-NEXT: return %[[CX]]#1, %[[CY]]#1
