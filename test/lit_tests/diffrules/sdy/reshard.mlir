// RUN: enzymexlamlir-opt %s --split-input-file --enzyme --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s

// The tangent is resharded to the same sharding as the primal. The operand has
// no sharding of its own, so the adjoint flowing back is resharded to the
// primal's sharding too.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @reshard(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %y = sdy.reshard %x <@mesh, [{}, {"y"}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @reshard_forward(%x : tensor<4x8xf32>, %dx : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.fwddiff @reshard(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

func.func @reshard_reverse(%x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @reshard(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @fwddiffereshard
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DX:[^:]+]]: tensor<4x8xf32>)
// CHECK:         %[[DY:.+]] = sdy.reshard %[[DX]] <@mesh, [{}, {"y"}]>
// CHECK:         return %[[DY]]

// CHECK-LABEL: func.func private @differeshard
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DRET:[^:]+]]: tensor<4x8xf32>)
// CHECK:         %[[DX:.+]] = sdy.reshard %[[DRET]] <@mesh, [{}, {"y"}]>
// CHECK:         return %[[DX]]

// -----

// The adjoint is resharded back to the sharding of a function argument.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @reshard_sharded_argument(%x : tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x8xf32> {
  %y = sdy.reshard %x <@mesh, [{}, {"y"}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @reshard_sharded_argument_reverse(%x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @reshard_sharded_argument(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @differeshard_sharded_argument
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32> {{.*}}, %[[DRET:[^:]+]]: tensor<4x8xf32>)
// CHECK:         %[[DX:.+]] = sdy.reshard %[[DRET]] <@mesh, [{"x"}, {}]>
// CHECK:         return %[[DX]]

// -----

// The adjoint is resharded back to the operand's sharding without its
// unreduced axes, since an adjoint is not a partial sum.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @reshard_unreduced_argument(%x : tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}], unreduced={"y"}>}) -> tensor<4x8xf32> {
  %y = sdy.reshard %x <@mesh, [{}, {"y"}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @reshard_unreduced_argument_reverse(%x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @reshard_unreduced_argument(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @differeshard_unreduced_argument
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32> {{.*}}, %[[DRET:[^:]+]]: tensor<4x8xf32>)
// CHECK:         sdy.reshard %[[DRET]] <@mesh, [{"x"}, {}]> :

// -----

// The adjoint is resharded back to the sharding of the operand's defining op.
// A batched tangent and adjoint get a leading open dimension.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @reshard_sharded_producer(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %s = stablehlo.sine %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x8xf32>
  %y = sdy.reshard %s <@mesh, [{}, {"y"}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @reshard_sharded_producer_reverse(%x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @reshard_sharded_producer(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

func.func @reshard_sharded_producer_batched_forward(%x : tensor<4x8xf32>, %dx : tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
  %r = enzyme.fwddiff @reshard_sharded_producer(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<4x8xf32>, tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  func.return %r : tensor<2x4x8xf32>
}

func.func @reshard_sharded_producer_batched_reverse(%x : tensor<4x8xf32>, %dy : tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
  %r = enzyme.autodiff @reshard_sharded_producer(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>],
    width = 2 : i64
  }> : (tensor<4x8xf32>, tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  func.return %r : tensor<2x4x8xf32>
}

// CHECK-LABEL: func.func private @differeshard_sharded_producer
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DRET:[^:]+]]: tensor<4x8xf32>)
// CHECK:         %[[DS:.+]] = sdy.reshard %[[DRET]] <@mesh, [{"x"}, {}]>
// CHECK:         stablehlo.multiply %[[DS]],

// CHECK-LABEL: func.func private @fwddiffe2reshard_sharded_producer
// CHECK:         sdy.reshard %{{.+}} <@mesh, [{?}, {}, {"y"}]> : tensor<2x4x8xf32>

// CHECK-LABEL: func.func private @diffe2reshard_sharded_producer
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DRET:[^:]+]]: tensor<2x4x8xf32>)
// CHECK:         sdy.reshard %[[DRET]] <@mesh, [{?}, {"x"}, {}]> : tensor<2x4x8xf32>

// -----

// The operand is an argument of a non-entry block, whose sharding is unknown,
// so the adjoint is resharded to the op's own sharding and not to the sharding
// of the function argument at the same index.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @reshard_block_argument(%x : tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x8xf32> {
  cf.br ^bb1(%x : tensor<4x8xf32>)
^bb1(%a : tensor<4x8xf32>):
  %y = sdy.reshard %a <@mesh, [{}, {"y"}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @reshard_block_argument_reverse(%x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @reshard_block_argument(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @differeshard_block_argument
// CHECK:         sdy.reshard %{{.+}} <@mesh, [{}, {"y"}]>
// CHECK-NOT:     sdy.reshard
// CHECK:         return

// -----

// The function argument at the block argument's index has a different rank,
// so taking its sharding would give the adjoint an invalid sharding.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @reshard_block_argument_other_rank(%s : tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, %x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  cf.br ^bb1(%x : tensor<4x8xf32>)
^bb1(%a : tensor<4x8xf32>):
  %y = sdy.reshard %a <@mesh, [{}, {"y"}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @reshard_block_argument_other_rank_reverse(%s : tensor<2xf32>, %x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @reshard_block_argument_other_rank(%s, %x, %dy) <{
    activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<2xf32>, tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @differeshard_block_argument_other_rank
// CHECK:         sdy.reshard %{{.+}} <@mesh, [{}, {"y"}]> : tensor<4x8xf32>
// CHECK-NOT:     sdy.reshard
// CHECK:         return
