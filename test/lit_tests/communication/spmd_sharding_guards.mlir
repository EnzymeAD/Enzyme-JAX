// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{rotate_spmd=1 multirotate_custom_call=1 wrap_custom_call=1 multipad_custom_call=1 multislice_custom_call=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Dynamic-shaped and out-of-bounds ops must fail pattern matching cleanly
// instead of asserting or emitting invalid stablehlo.slice IR.
sdy.mesh @mesh = <["y"=2]>
func.func @dynamic_and_oob_guards(
    %dyn: tensor<?xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
    %dyn_unsh: tensor<?xf32>,
    %stat: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<16xf32>, tensor<16xf32>) {
  %r_dyn = "enzymexla.rotate"(%dyn) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %r_dyn_unsh = "enzymexla.rotate"(%dyn_unsh) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %mr_dyn:3 = "enzymexla.multi_rotate"(%dyn) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>)
  %w_dyn = "enzymexla.wrap"(%dyn) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %r_oob_dim = "enzymexla.rotate"(%stat) <{amount = 1 : i32, dimension = 2 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %r_oob_amt = "enzymexla.rotate"(%stat) <{amount = 20 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  return %r_dyn, %r_dyn_unsh, %mr_dyn#0, %w_dyn, %r_oob_dim, %r_oob_amt : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @dynamic_and_oob_guards
// CHECK-NOT: _SPMDInternalOp_
// CHECK-NOT: stablehlo.slice
// CHECK: "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: "enzymexla.rotate"(%arg1) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK: "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
// CHECK: "enzymexla.rotate"(%arg2) <{amount = 1 : i32, dimension = 2 : i32}>
// CHECK: "enzymexla.rotate"(%arg2) <{amount = 20 : i32, dimension = 0 : i32}>

// -----

// Non-divisible sharded dimension (2 devices): tensor<9xf32> across 2 devices
// has shard_size=5 and last_shard_size=4. A left-rotate of 5 exceeds
// last_shard_size (4) so it must not lower to _SPMDInternalOp_MultiRotate with
// left_amount=5; instead it lowers to right_amount=4 (<= last_shard_size=4).
sdy.mesh @mesh = <["y"=2]>
func.func @non_divisible_last_shard_bound(%arg0: tensor<9xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) -> tensor<9xf32> {
  %r = "enzymexla.rotate"(%arg0) <{amount = 5 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<9xf32>) -> tensor<9xf32>
  return %r : tensor<9xf32>
}

// CHECK-LABEL: func.func @non_divisible_last_shard_bound
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=0,left_amount=0,right_amount=4,bufferize=0"

// -----

// Non-divisible sharded dimension (3 devices): tensor<10xf32> across 3 devices
// has shard_size=4 and last_shard_size=2. Both left and right halo amounts must
// be <= last_shard_size (2) to avoid negative last-shard slice offsets in XLA's
// ConstructHaloExchangeSuperShard:
// - RotateOp(amount=7) has right_amount=3 in (last_shard_size=2, shard_size=4]:
//   must fall through to _SPMDInternalOp_RotateRight (not MultiRotate).
// - MultiRotateOp(left_amount=1, right_amount=3): must fall back to individual
//   rotates (with right-3 lowering to _SPMDInternalOp_RotateRight).
// - WrapOp(lhs=3, rhs=1): must fall back to slice+concat (not _SPMDInternalOp_Wrap).
sdy.mesh @mesh = <["y"=3]>
func.func @non_divisible_3dev_both_sides_bounds(
    %arg0: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<10xf32>, tensor<10xf32>, tensor<10xf32>, tensor<14xf32>) {
  %r = "enzymexla.rotate"(%arg0) <{amount = 7 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> tensor<10xf32>
  %mr:5 = "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 3 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> (tensor<10xf32>, tensor<10xf32>, tensor<10xf32>, tensor<10xf32>, tensor<10xf32>)
  %w = "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 3 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> tensor<14xf32>
  return %r, %mr#0, %mr#4, %w : tensor<10xf32>, tensor<10xf32>, tensor<10xf32>, tensor<14xf32>
}

// CHECK-LABEL: func.func @non_divisible_3dev_both_sides_bounds
// CHECK-NOT: right_amount=3
// CHECK-NOT: _SPMDInternalOp_Wrap
// CHECK-NOT: enzymexla.multi_rotate
// CHECK-NOT: enzymexla.rotate
// CHECK-NOT: enzymexla.wrap
// CHECK: stablehlo.custom_call @_SPMDInternalOp_RotateRight(%arg0) {backend_config = "dimension=0,amount=3"
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=0,left_amount=1,right_amount=0,bufferize=0"
// CHECK: stablehlo.custom_call @_SPMDInternalOp_RotateRight(%arg0) {backend_config = "dimension=0,amount=3"
// CHECK: stablehlo.concatenate

// -----

// MultiPad shard-growth check must use participatingShards rather than
// numDevicesAlongDimension: for tensor<12xf32> across 5 devices, shardSize=3,
// participatingShards=4, and lastShardSize=3. Padding by amount=1 produces
// resultSize=13, where ceil(13/5)=3 == shardSize, but XLA's MultiPad checks
// ceil(13/participatingShards=4)=4 != 3 and would fail TF_RET_CHECK.
sdy.mesh @mesh = <["y"=5]>
func.func @multipad_participating_shards_growth_guard(
    %arg0: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<13xf32>, tensor<13xf32>) {
  %pad_val = stablehlo.constant dense<0.0> : tensor<f32>
  %mp:2 = "enzymexla.multi_pad"(%arg0, %pad_val) <{amount = 1 : i64, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<12xf32>, tensor<f32>) -> (tensor<13xf32>, tensor<13xf32>)
  return %mp#0, %mp#1 : tensor<13xf32>, tensor<13xf32>
}

// CHECK-LABEL: func.func @multipad_participating_shards_growth_guard
// CHECK-NOT: _SPMDInternalOp_MultiPad
// CHECK: "enzymexla.multi_pad"(%arg0

// -----

// The operand of an _SPMDInternalOp_* call has to carry the sharding of the
// results: XLA exchanges the halos between the shards of the operand, as the
// operand itself is sharded (ConstructHaloExchangeSuperShard). With an operand
// that is replicated, or not annotated at all, a rotation is left alone, a
// multi_rotate becomes rotations and a wrap is lowered to slices.
sdy.mesh @mesh = <["y"=2]>
func.func @operand_without_result_sharding(
    %replicated: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %unannotated: tensor<16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<18xf32>) {
  %negated = stablehlo.negate %replicated : tensor<16xf32>
  %r0 = "enzymexla.rotate"(%negated) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %r1 = "enzymexla.rotate"(%unannotated) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %mr:3 = "enzymexla.multi_rotate"(%replicated) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %w = "enzymexla.wrap"(%replicated) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<18xf32>
  return %r0, %r1, %mr#0, %mr#2, %w : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<18xf32>
}

// CHECK-LABEL: func.func @operand_without_result_sharding
// CHECK-NEXT: %[[NEG:.+]] = stablehlo.negate %arg0
// CHECK-NEXT: "enzymexla.rotate"(%[[NEG]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK-NEXT: "enzymexla.rotate"(%arg1) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK-NEXT: "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK-NEXT: "enzymexla.rotate"(%arg0) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK-NEXT: stablehlo.slice %arg0 [15:16]
// CHECK-NEXT: stablehlo.slice %arg0 [0:1]
// CHECK-NEXT: stablehlo.concatenate
// CHECK-NEXT: return

// -----

// A constant expression is not exchanged either: XLA simplifies it before
// partitioning, after which it need not carry the sharding.
sdy.mesh @mesh = <["y"=2]>
func.func @constant_expression_operand() -> (tensor<16xf32>, tensor<16xf32>) {
  %cst = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<1.0> : tensor<16xf32>
  %r0 = "enzymexla.rotate"(%cst) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %row = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<[[1.0, 2.0, 3.0, 4.0]]> : tensor<1x4xf32>
  %column = stablehlo.transpose %row, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<1x4xf32>) -> tensor<4x1xf32>
  %grid = stablehlo.broadcast_in_dim %column, dims = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<4x1xf32>) -> tensor<4x4xf32>
  %table = stablehlo.reshape %grid {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<4x4xf32>) -> tensor<16xf32>
  %r1 = "enzymexla.rotate"(%table) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  return %r0, %r1 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @constant_expression_operand
// CHECK-NEXT: %[[CST:.+]] = sdy.constant
// CHECK-NEXT: "enzymexla.rotate"(%[[CST]])
// CHECK-NEXT: sdy.constant
// CHECK-NEXT: stablehlo.transpose
// CHECK-NEXT: stablehlo.broadcast_in_dim
// CHECK-NEXT: %[[TABLE:.+]] = stablehlo.reshape
// CHECK-NEXT: "enzymexla.rotate"(%[[TABLE]])
// CHECK-NEXT: return

// -----

// A loop-carried value has the sharding of the matching loop result: the
// sharded one is exchanged, the replicated one is not.
sdy.mesh @mesh = <["y"=2]>
func.func @loop_carried_operands(
    %field: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
    %replicated: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
    -> (tensor<16xf32>, tensor<16xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %res:3 = stablehlo.while(%i = %c0, %f = %field, %r = %replicated) : tensor<i32>, tensor<16xf32>, tensor<16xf32> attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>, <@mesh, [{"y"}]>, <@mesh, [{}]>]>}
    cond {
      %cond = stablehlo.compare LT, %i, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %rf = "enzymexla.rotate"(%f) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
      %rr = "enzymexla.rotate"(%r) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
      %nf = stablehlo.add %rf, %rr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<16xf32>
      stablehlo.return %ni, %nf, %r : tensor<i32>, tensor<16xf32>, tensor<16xf32>
    }
  return %res#1, %res#2 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @loop_carried_operands
// CHECK: stablehlo.while(%{{.+}} = %{{.+}}, %[[F:.+]] = %arg0, %[[R:.+]] = %arg1)
// CHECK: } do {
// CHECK-NEXT: stablehlo.add
// CHECK-NEXT: %[[HALO:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[F]]) {backend_config = "dimension=0,left_amount=1,right_amount=0,bufferize=0"
// CHECK-NEXT: %[[ROT:.+]] = "enzymexla.rotate"(%[[R]])
// CHECK-NEXT: stablehlo.add %[[HALO]]#0, %[[ROT]]
// CHECK-NEXT: stablehlo.return

// -----

// MultiPad and MultiSlice are held to the same: they are left alone.
sdy.mesh @mesh = <["y"=3]>
func.func @multipad_and_multislice_operands(
    %replicated: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
    -> (tensor<11xf32>, tensor<11xf32>, tensor<8xf32>, tensor<8xf32>) {
  %pad_val = stablehlo.constant dense<0.0> : tensor<f32>
  %cst = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<1.0> : tensor<10xf32>
  %mp:2 = "enzymexla.multi_pad"(%replicated, %pad_val) <{amount = 1 : i64, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>, tensor<f32>) -> (tensor<11xf32>, tensor<11xf32>)
  %ms:2 = "enzymexla.multi_slice"(%cst) <{amount = 1 : i32, dimension = 0 : i32, limit_indices = array<i64: 8>, start_indices = array<i64: 0>, strides = array<i64: 1>}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> (tensor<8xf32>, tensor<8xf32>)
  return %mp#0, %mp#1, %ms#0, %ms#1 : tensor<11xf32>, tensor<11xf32>, tensor<8xf32>, tensor<8xf32>
}

// CHECK-LABEL: func.func @multipad_and_multislice_operands
// CHECK-NOT: _SPMDInternalOp_
// CHECK: "enzymexla.multi_pad"(%arg0
// CHECK-NEXT: "enzymexla.multi_slice"(%
// CHECK-NEXT: return

// -----

// A loop-invariant stablehlo.while block argument initialized from a constant
// expression is folded into a constant by XLA's WhileLoopConstantSinking before
// SPMD partitioning and must not be lowered to _SPMDInternalOp_MultiRotate.
sdy.mesh @mesh = <["y"=2]>
func.func @loop_invariant_constant_while_operand(
    %field: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %cst = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<1.0> : tensor<16xf32>
  %res:3 = stablehlo.while(%i = %c0, %f = %field, %k = %cst) : tensor<i32>, tensor<16xf32>, tensor<16xf32> attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>}
    cond {
      %cond = stablehlo.compare LT, %i, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %rk = "enzymexla.rotate"(%k) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
      %nf = stablehlo.add %f, %rk {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<16xf32>
      stablehlo.return %ni, %nf, %k : tensor<i32>, tensor<16xf32>, tensor<16xf32>
    }
  return %res#1 : tensor<16xf32>
}

// CHECK-LABEL: func.func @loop_invariant_constant_while_operand
// CHECK-NOT: _SPMDInternalOp_
// CHECK: "enzymexla.rotate"(%{{.+}}) <{amount = 1 : i32, dimension = 0 : i32}>

// -----

// A stablehlo.while lacking an explicit sdy.sharding attribute still resolves
// its block argument's sharding from the matching init operand.
sdy.mesh @mesh = <["y"=2]>
func.func @while_operand_init_sharding_fallback(
    %field: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %res:2 = stablehlo.while(%i = %c0, %f = %field) : tensor<i32>, tensor<16xf32>
    cond {
      %cond = stablehlo.compare LT, %i, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %rf = "enzymexla.rotate"(%f) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
      stablehlo.return %ni, %rf : tensor<i32>, tensor<16xf32>
    }
  return %res#1 : tensor<16xf32>
}

// CHECK-LABEL: func.func @while_operand_init_sharding_fallback
// CHECK: stablehlo.while(%{{.+}} = %{{.+}}, %[[F:.+]] = %arg0)
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[F]]) {backend_config = "dimension=0,left_amount=1,right_amount=0,bufferize=0"
