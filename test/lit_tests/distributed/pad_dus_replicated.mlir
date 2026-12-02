// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --shardy-to-distributed-pipeline="dump-value-axes=true whole-program=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DUMP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-rollouts=20 search-seed=0" --distributed-search-lowering-pipeline %s 2>/dev/null | FileCheck %s --check-prefix=LOWER
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-grammar-operators %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SIG

// A same-size pad with nonzero padding, a dynamic_update_slice whose update
// is smaller than its operand, and an enzymexla.rotate move elements between
// blocks along those dimensions. Those dimensions are unshardable, so whatever
// plan the search picks, the per-device op runs on the whole dimension.

// The pad's result is unshardable along the shifted dimension. Its operand is
// cut off by the local edge break and stays shardable.
// DUMP: ===== Logical Axes per Value =====
// DUMP-NEXT: %arg0 : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[COLUMN:[0-9]+]]{{\]}}{{$}}
// DUMP-NEXT: %cst :
// DUMP-NEXT: %{{[0-9]+}} : {{\[}}%{{[0-9]+}}(unshardable){{\]}} {{\[}}%[[COLUMN]]{{\]}}{{$}}
// DUMP-NEXT: %{{[0-9]+}} : {{\[}}%{{[0-9]+}}(unshardable){{\]}} {{\[}}%[[COLUMN]]{{\]}}{{$}}
// DUMP-NEXT: ===== End Logical Axes per Value =====

// The per-device pad runs on whole rows.
// LOWER-LABEL: module @pad_shift
// LOWER-NOT: stablehlo.pad
// LOWER: stablehlo.pad {{.*}} : (tensor<64x{{[0-9]+}}xf32>, tensor<f32>) -> tensor<64x{{[0-9]+}}xf32>
// LOWER-NOT: stablehlo.pad
module @pad_shift {
  func.func public @main(%x: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %p = stablehlo.pad %x, %z, low = [-1, 0], high = [1, 0], interior = [0, 0] : (tensor<64x64xf32>, tensor<f32>) -> tensor<64x64xf32>
    return %p : tensor<64x64xf32>
  }
}

// -----

// With constant start indices both the operand's and the update's sliced
// axes would otherwise be pass-through. The dot's result, read by the update,
// stays shardable; the update's result is unshardable along the sliced
// dimension.
// DUMP: ===== Logical Axes per Value =====
// DUMP: %c_0 :
// DUMP-NEXT: %{{[0-9]+}} : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%{{[0-9]+}}{{\]}}{{$}}
// DUMP-NEXT: %{{[0-9]+}} : {{\[}}%{{[0-9]+}}(unshardable){{\]}} {{\[}}%{{[0-9]+}}{{\]}}{{$}}
// DUMP-NEXT: %{{[0-9]+}} : {{\[}}%{{[0-9]+}}(unshardable){{\]}} {{\[}}%{{[0-9]+}}{{\]}}{{$}}
// DUMP-NEXT: ===== End Logical Axes per Value =====

// The per-device update writes into whole rows with the whole update.
// LOWER-LABEL: module @dus_constant_indices
// LOWER-NOT: stablehlo.dynamic_update_slice
// LOWER: stablehlo.dynamic_update_slice {{.*}} : (tensor<64x{{[0-9]+}}xf32>, tensor<8x{{[0-9]+}}xf32>, tensor<i32>, tensor<i32>) -> tensor<64x{{[0-9]+}}xf32>
// LOWER-NOT: stablehlo.dynamic_update_slice
module @dus_constant_indices {
  func.func public @main(%x: tensor<64x64xf32>, %w: tensor<64x64xf32>, %u: tensor<8x64xf32>) -> tensor<64x64xf32> {
    %i = stablehlo.constant dense<40> : tensor<i32>
    %j = stablehlo.constant dense<0> : tensor<i32>
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %d = stablehlo.dynamic_update_slice %a, %u, %i, %j : (tensor<64x64xf32>, tensor<8x64xf32>, tensor<i32>, tensor<i32>) -> tensor<64x64xf32>
    return %d : tensor<64x64xf32>
  }
}

// -----

// Interior padding with a cropping edge keeps the size too: every second
// element is a pad value, so each output row reads row i/2 of the input.
// LOWER-LABEL: module @pad_interior_crop
// LOWER-NOT: stablehlo.pad
// LOWER: stablehlo.pad {{.*}} : (tensor<64x1xf32>, tensor<f32>) -> tensor<64x1xf32>
// LOWER-NOT: stablehlo.pad
module @pad_interior_crop {
  func.func public @main(%x: tensor<64x64xf32>, %w: tensor<64x1xf32>) -> tensor<64x1xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x1xf32>) -> tensor<64x1xf32>
    %p = stablehlo.pad %a, %z, low = [0, 0], high = [-63, 0], interior = [1, 0] : (tensor<64x1xf32>, tensor<f32>) -> tensor<64x1xf32>
    return %p : tensor<64x1xf32>
  }
}

// -----

// A rotate's Shardy rule makes every dimension pass-through; the rotated
// dimension is made local and the other stays parallel.
// SIG: remark: grammar sdy.enzymexla.rotate axes {{.*}} signature [local, parallel]{{$}}

// The per-device rotate runs on whole columns.
// LOWER-LABEL: module @rotate_shift
// LOWER-NOT: enzymexla.rotate
// LOWER: "enzymexla.rotate"({{.*}} : (tensor<64x{{[0-9]+}}xf32>) -> tensor<64x{{[0-9]+}}xf32>
// LOWER-NOT: enzymexla.rotate
module @rotate_shift {
  func.func public @main(%x: tensor<64x64xf32>, %w: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %r = "enzymexla.rotate"(%a) <{amount = 1 : i32, dimension = 0 : i32}> : (tensor<64x64xf32>) -> tensor<64x64xf32>
    return %r : tensor<64x64xf32>
  }
}
