// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function --verify-diagnostics %s

// Two arguments donate to one result.
module {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{argument 1's tf.aliasing_output must name a result no other argument names}}
  func.func @main(%a: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> tensor<8x16xf32> {
    %z = stablehlo.add %a, %w : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// A donation naming a result the function does not have.
module {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{argument 0's tf.aliasing_output must name a result no other argument names}}
  func.func @main(%a: tensor<8x16xf32> {tf.aliasing_output = 1 : i32}) -> tensor<8x16xf32> {
    %z = stablehlo.negate %a : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// A donation whose index is not a signless integer.
module {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{argument 0's tf.aliasing_output must name a result no other argument names}}
  func.func @main(%a: tensor<8x16xf32> {tf.aliasing_output = 0 : ui32}) -> tensor<8x16xf32> {
    %z = stablehlo.negate %a : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
