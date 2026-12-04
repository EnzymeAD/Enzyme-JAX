// RUN: enzymexlamlir-opt %s --split-input-file --enzyme --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s --check-prefixes=CHECK,LEGACY
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme=dataflow=true --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s --check-prefixes=CHECK,DATAFLOW

// The tangent, and the adjoint flowing back to the operand, are constrained to
// the same sharding as the primal.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @constraint(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %y = sdy.sharding_constraint %x <@mesh, [{"x"}, {}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @constraint_forward(%x : tensor<4x8xf32>, %dx : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.fwddiff @constraint(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

func.func @constraint_reverse(%x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @constraint(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @fwddiffeconstraint
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DX:[^:]+]]: tensor<4x8xf32>)
// CHECK:         %[[DY:.+]] = sdy.sharding_constraint %[[DX]] <@mesh, [{"x"}, {}]>
// CHECK:         return %[[DY]]

// CHECK-LABEL: func.func private @diffeconstraint
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DRET:[^:]+]]: tensor<4x8xf32>)
// CHECK:         %[[DX:.+]] = sdy.sharding_constraint %[[DRET]] <@mesh, [{"x"}, {}]>
// CHECK:         return %[[DX]]

// -----

// The constrained adjoint feeds the derivative of the producer.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @constraint_in_expression(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %square = stablehlo.multiply %x, %x : tensor<4x8xf32>
  %y = sdy.sharding_constraint %square <@mesh, [{}, {"y"}]> : tensor<4x8xf32>
  %z = stablehlo.sine %y : tensor<4x8xf32>
  func.return %z : tensor<4x8xf32>
}

func.func @constraint_in_expression_reverse(%x : tensor<4x8xf32>, %dz : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @constraint_in_expression(%x, %dz) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @diffeconstraint_in_expression
// CHECK-SAME:    (%[[X:[^:]+]]: tensor<4x8xf32>, %[[DRET:[^:]+]]: tensor<4x8xf32>)
// CHECK:         %[[DY:.+]] = stablehlo.multiply %[[DRET]], %{{.+}}
// CHECK:         %[[DSQUARE:.+]] = sdy.sharding_constraint %[[DY]] <@mesh, [{}, {"y"}]>
// CHECK:         stablehlo.multiply %[[DSQUARE]], %[[X]]

// -----

// A batched tangent or adjoint (width 2) has a leading batch dimension, which
// the constraint leaves open and unsharded.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @constraint(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %y = sdy.sharding_constraint %x <@mesh, [{"x"}, {}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @constraint_batched_forward(%x : tensor<4x8xf32>, %dx : tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
  %r = enzyme.fwddiff @constraint(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<4x8xf32>, tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  func.return %r : tensor<2x4x8xf32>
}

func.func @constraint_batched_reverse(%x : tensor<4x8xf32>, %dy : tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
  %r = enzyme.autodiff @constraint(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>],
    width = 2 : i64
  }> : (tensor<4x8xf32>, tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  func.return %r : tensor<2x4x8xf32>
}

// CHECK-LABEL: func.func private @fwddiffe2constraint
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DX:[^:]+]]: tensor<2x4x8xf32>)
// CHECK:         sdy.sharding_constraint %[[DX]] <@mesh, [{?}, {"x"}, {}]> : tensor<2x4x8xf32>

// CHECK-LABEL: func.func private @diffe2constraint
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DRET:[^:]+]]: tensor<2x4x8xf32>)
// CHECK:         sdy.sharding_constraint %[[DRET]] <@mesh, [{?}, {"x"}, {}]> : tensor<2x4x8xf32>

// -----

// Priorities, open dimensions and replicated axes carry over to a batched
// tangent unchanged, and so do unreduced axes holding partial sums: the
// tangent of a partial sum is a partial sum. An adjoint is not a partial sum,
// so it drops the unreduced axes and keeps the rest of the sharding.
sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>

func.func @constraint_with_axes(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %y = sdy.sharding_constraint %x <@mesh, [{"x", ?}p1, {}], replicated={"y"}, unreduced={"z"}> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @constraint_with_axes_batched_forward(%x : tensor<4x8xf32>, %dx : tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
  %r = enzyme.fwddiff @constraint_with_axes(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<4x8xf32>, tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  func.return %r : tensor<2x4x8xf32>
}

func.func @constraint_with_axes_reverse(%x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @constraint_with_axes(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @fwddiffe2constraint_with_axes
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DX:[^:]+]]: tensor<2x4x8xf32>)
// CHECK:         sdy.sharding_constraint %[[DX]] <@mesh, [{?}, {"x", ?}p1, {}], replicated={"y"}, unreduced={"z"}>

// CHECK-LABEL: func.func private @diffeconstraint_with_axes
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DRET:[^:]+]]: tensor<4x8xf32>)
// CHECK:         sdy.sharding_constraint %[[DRET]] <@mesh, [{"x", ?}p1, {}], replicated={"y"}> :

// -----

// Partial maxima have no partial-maxima tangent, so the tangent drops the
// unreduced axes.
sdy.mesh @mesh = <["x"=2, "z"=2]>

func.func @constraint_unreduced_max(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %y = sdy.sharding_constraint %x <@mesh, [{"x"}, {}], unreduced=max{"z"}> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @constraint_unreduced_max_forward(%x : tensor<4x8xf32>, %dx : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.fwddiff @constraint_unreduced_max(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @fwddiffeconstraint_unreduced_max
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DX:[^:]+]]: tensor<4x8xf32>)
// CHECK:         sdy.sharding_constraint %[[DX]] <@mesh, [{"x"}, {}]> :

// -----

// A sharding on an inline mesh carries over to a batched tangent.
func.func @constraint_inline_mesh(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %y = sdy.sharding_constraint %x <mesh<["a"=2]>, [{"a"}, {}]> : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @constraint_inline_mesh_batched_forward(%x : tensor<4x8xf32>, %dx : tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
  %r = enzyme.fwddiff @constraint_inline_mesh(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<4x8xf32>, tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  func.return %r : tensor<2x4x8xf32>
}

// CHECK-LABEL: func.func private @fwddiffe2constraint_inline_mesh
// CHECK-SAME:    (%{{[^:]+}}: tensor<4x8xf32>, %[[DX:[^:]+]]: tensor<2x4x8xf32>)
// CHECK:         sdy.sharding_constraint %[[DX]] <mesh<["a"=2]>, [{?}, {"a"}, {}]>

// -----

// A constraint on an inactive operand has no derivative. The dataflow activity
// analysis marks the result of the non-Pure constraint active anyway, so in
// forward mode it constrains a zero tangent.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @negative_inactive_operand(%x : tensor<4x8xf32>, %c : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %cc = sdy.sharding_constraint %c <@mesh, [{"x"}, {}]> : tensor<4x8xf32>
  %y = stablehlo.multiply %x, %cc : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @negative_inactive_operand_forward(%x : tensor<4x8xf32>, %dx : tensor<4x8xf32>, %c : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.fwddiff @negative_inactive_operand(%x, %dx, %c) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

func.func @negative_inactive_operand_reverse(%x : tensor<4x8xf32>, %c : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @negative_inactive_operand(%x, %c, %dy) <{
    activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL:   func.func private @fwddiffenegative_inactive_operand
// LEGACY:          sdy.sharding_constraint
// LEGACY-NOT:      sdy.sharding_constraint
// DATAFLOW:        %[[ZERO:.+]] = arith.constant dense<0.000000e+00>
// DATAFLOW:        sdy.sharding_constraint %[[ZERO]] <@mesh, [{"x"}, {}]>
// DATAFLOW:        sdy.sharding_constraint %{{.+}} <@mesh, [{"x"}, {}]>
// DATAFLOW-NOT:    sdy.sharding_constraint
// CHECK:           return

// CHECK-LABEL: func.func private @diffenegative_inactive_operand
// CHECK:         sdy.sharding_constraint
// CHECK-NOT:     sdy.sharding_constraint
// CHECK:         return

// -----

// A constraint whose result is unused has no derivative, though the op is kept.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @negative_dangling(%x : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %d = sdy.sharding_constraint %x <@mesh, [{"x"}, {}]> : tensor<4x8xf32>
  %y = stablehlo.sine %x : tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @negative_dangling_forward(%x : tensor<4x8xf32>, %dx : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.fwddiff @negative_dangling(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

func.func @negative_dangling_reverse(%x : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.autodiff @negative_dangling(%x, %dy) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @fwddiffenegative_dangling
// CHECK:         sdy.sharding_constraint
// CHECK-NOT:     sdy.sharding_constraint
// CHECK:         return

// CHECK-LABEL: func.func private @diffenegative_dangling
// CHECK:         sdy.sharding_constraint
// CHECK-NOT:     sdy.sharding_constraint
// CHECK:         return

// -----

// A constraint whose result only feeds a comparison has no derivative.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @negative_mask_only(%x : tensor<4x8xf32>, %z : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c = sdy.sharding_constraint %x <@mesh, [{"x"}, {}]> : tensor<4x8xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<4x8xf32>
  %m = stablehlo.compare GT, %c, %zero : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
  %y = stablehlo.select %m, %z, %zero : tensor<4x8xi1>, tensor<4x8xf32>
  func.return %y : tensor<4x8xf32>
}

func.func @negative_mask_only_forward(%x : tensor<4x8xf32>, %dx : tensor<4x8xf32>, %z : tensor<4x8xf32>, %dz : tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = enzyme.fwddiff @negative_mask_only(%x, %dx, %z, %dz) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

func.func @negative_mask_only_reverse(%x : tensor<4x8xf32>, %z : tensor<4x8xf32>, %dy : tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %r:2 = enzyme.autodiff @negative_mask_only(%x, %z, %dy) <{
    activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>)
  func.return %r#0, %r#1 : tensor<4x8xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @fwddiffenegative_mask_only
// CHECK:         sdy.sharding_constraint
// CHECK-NOT:     sdy.sharding_constraint
// CHECK:         return

// CHECK-LABEL: func.func private @diffenegative_mask_only
// CHECK:         sdy.sharding_constraint
// CHECK-NOT:     sdy.sharding_constraint
// CHECK:         return
