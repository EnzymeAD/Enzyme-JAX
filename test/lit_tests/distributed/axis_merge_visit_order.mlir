// RUN: enzymexlamlir-opt --convert-main-to-distributed-function="dump-operation-axes=true dump-value-axes=true" -split-input-file -o /dev/null %s 2>&1 | FileCheck %s

// A value and a broadcast of its row sums are added, so the row axis would have
// to equal the column axis. Operators visit largest tensor first, so the
// reduce, broadcast and add settle with shared axes, and the conflict breaks at
// the small exp, which keeps the reduce's row axis on its operand and result.
module @conflict_breaks_on_small_op {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(
      %x: tensor<8x8xf32>)
      -> tensor<8x8xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %sums = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<8x8xf32>, tensor<f32>) -> tensor<8xf32>
    %small = stablehlo.exponential %sums : tensor<8xf32>
    %wide = stablehlo.broadcast_in_dim %small, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
    %out = stablehlo.add %x, %wide : tensor<8x8xf32>
    return %out : tensor<8x8xf32>
  }
}

// -----

// The reduce, broadcast and add settle first with shared axes ROW and COL. The
// conflict between ROW and COL breaks at the call boundary or inside @f, which
// decides whether @f's argument takes ROW from the exp in @main or COL from
// the broadcast side. The two exps weigh the same and the one in @main comes
// first in block order, but @f is called twice, so its exp weighs double and
// settles first: its argument is COL and the break lands in @main.
module @call_count_decides_break {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func private @f(%a: tensor<8xf32>) -> tensor<8xf32> {
    %e = stablehlo.exponential %a : tensor<8xf32>
    return %e : tensor<8xf32>
  }

  func.func @main(
      %x: tensor<8x8xf32>,
      %s: tensor<8xf32>) -> tensor<8x8xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %sums = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<8x8xf32>, tensor<f32>) -> tensor<8xf32>
    %small = stablehlo.exponential %sums : tensor<8xf32>
    %called = func.call @f(%small) : (tensor<8xf32>) -> tensor<8xf32>
    %wide = stablehlo.broadcast_in_dim %called, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
    %out = stablehlo.add %x, %wide : tensor<8x8xf32>
    %unused = func.call @f(%s) : (tensor<8xf32>) -> tensor<8xf32>
    return %out : tensor<8x8xf32>
  }
}

// Checks follow the dump order: the first case's operation axes, then the
// second case's value axes.
// CHECK-LABEL: ===== Logical Axes per Operation =====
// CHECK: stablehlo.reduce{{.*}}: {{\[}}[[ROW:a[0-9]+]]{{\]}} {{\[}}[[COL:a[0-9]+]]{{\]}}
// CHECK: stablehlo.exponential{{.*}}: {{\[}}[[ROW]]{{\]}}{{$}}
// CHECK: stablehlo.broadcast_in_dim{{.*}}: {{\[}}[[ROW]]{{\]}} {{\[}}[[COL]]{{\]}}{{$}}
// CHECK: stablehlo.add{{.*}}: {{\[}}[[ROW]]{{\]}} {{\[}}[[COL]]{{\]}}{{$}}
// CHECK: ===== Logical Axes per Value =====
// CHECK: %arg0 : {{\[}}[[ROW:a[0-9]+]]{{\]}} {{\[}}[[COL:a[0-9]+]]{{\]}}
// CHECK: %1 : {{\[}}[[ROW]]{{\]}}
// CHECK-NEXT: %2 : {{\[}}[[COL]]{{\]}}
// CHECK: ===== End Logical Axes per Value =====
// CHECK: %arg0 : {{\[}}[[COL]]{{\]}}
