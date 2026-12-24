// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=elementwise_concat" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=elementwise_concat;concat_elementwise;concat_push_binop_add<1>;concat_push_binop_mul<1>;concat_to_pad<1>;concatenate_subtract_to_subtract_pad;add_simplify<16>;sub_simplify<16>;mul_simplify<16>;mul_const_prop;concat_const_prop<1>(1024);concatenate_op_canon<16>(1024);pad_simplify<16>(1024)" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s --check-prefix=CYCLE

// Piecewise-constant 1D broadcast multiplied by a single-use concatenate along
// the same dimension pushes into the pieces with per-piece splats, eliminating
// the 1D constant broadcast, and does not cycle with concat_elementwise /
// concat_push_binop_mul.

// CHECK-LABEL: func.func @piecewise_broadcast_mul
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<5.000000e-01> : tensor<2x1x4xf32>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<-1.250000e-01> : tensor<2x3x4xf32>
// CHECK-NOT: stablehlo.broadcast_in_dim
// CHECK-DAG: %[[M0:.+]] = stablehlo.multiply %[[C0]], %arg0 : tensor<2x1x4xf32>
// CHECK-DAG: %[[M1:.+]] = stablehlo.multiply %[[C1]], %arg1 : tensor<2x3x4xf32>
// CHECK-DAG: %[[M2:.+]] = stablehlo.multiply %[[C0]], %arg2 : tensor<2x1x4xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %[[M0]], %[[M1]], %[[M2]], dim = 1 : (tensor<2x1x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x5x4xf32>
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @piecewise_broadcast_mul
// CYCLE-NOT: stablehlo.broadcast_in_dim
// CYCLE: stablehlo.concatenate
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return
func.func @piecewise_broadcast_mul(%a0: tensor<2x1x4xf32>, %a1: tensor<2x3x4xf32>, %a2: tensor<2x1x4xf32>) -> tensor<2x5x4xf32> {
  %w = stablehlo.constant dense<[0.5, -0.125, -0.125, -0.125, 0.5]> : tensor<5xf32>
  %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<5xf32>) -> tensor<2x5x4xf32>
  %c = stablehlo.concatenate %a0, %a1, %a2, dim = 1 : (tensor<2x1x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x5x4xf32>
  %m = stablehlo.multiply %wb, %c : tensor<2x5x4xf32>
  return %m : tensor<2x5x4xf32>
}

// -----

// Piecewise-constant FMA chain: add(mul(broadcast(pw_cst), concat1), concat2)
// collapses both concatenates and the piecewise constant into a single
// concatenate, and stays fused under the full concat pattern set.

// CHECK-LABEL: func.func @piecewise_fma_chain
// CHECK-NOT: stablehlo.broadcast_in_dim
// CHECK-DAG: %[[M0:.+]] = stablehlo.multiply %{{.+}}, %arg0 : tensor<2x2x4xf32>
// CHECK-DAG: %[[M1:.+]] = stablehlo.multiply %{{.+}}, %arg1 : tensor<2x3x4xf32>
// CHECK-DAG: %[[M2:.+]] = stablehlo.multiply %{{.+}}, %arg2 : tensor<2x1x4xf32>
// CHECK-DAG: %[[A0:.+]] = stablehlo.add %[[M0]], %arg3 : tensor<2x2x4xf32>
// CHECK-DAG: %[[A1:.+]] = stablehlo.add %[[M1]], %arg4 : tensor<2x3x4xf32>
// CHECK-DAG: %[[A2:.+]] = stablehlo.add %[[M2]], %arg5 : tensor<2x1x4xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %[[A0]], %[[A1]], %[[A2]], dim = 1 : (tensor<2x2x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x6x4xf32>
// CHECK-NOT: stablehlo.concatenate
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @piecewise_fma_chain
// CYCLE-NOT: stablehlo.broadcast_in_dim
// CYCLE: stablehlo.concatenate
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return
func.func @piecewise_fma_chain(
    %a0: tensor<2x2x4xf32>, %a1: tensor<2x3x4xf32>, %a2: tensor<2x1x4xf32>,
    %b0: tensor<2x2x4xf32>, %b1: tensor<2x3x4xf32>, %b2: tensor<2x1x4xf32>) -> tensor<2x6x4xf32> {
  %w = stablehlo.constant dense<[0.5, 0.5, -0.125, -0.125, -0.125, 0.5]> : tensor<6xf32>
  %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<6xf32>) -> tensor<2x6x4xf32>
  %c1 = stablehlo.concatenate %a0, %a1, %a2, dim = 1 : (tensor<2x2x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x6x4xf32>
  %c2 = stablehlo.concatenate %b0, %b1, %b2, dim = 1 : (tensor<2x2x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x6x4xf32>
  %m = stablehlo.multiply %wb, %c1 : tensor<2x6x4xf32>
  %r = stablehlo.add %m, %c2 : tensor<2x6x4xf32>
  return %r : tensor<2x6x4xf32>
}

// -----

// A ternary op is split the same way: fma(broadcast(pw_cst), concat1, concat2)
// becomes one concatenate of an fma per piece.

// CHECK-LABEL: func.func @piecewise_fma_op
// CHECK-NOT: stablehlo.broadcast_in_dim
// CHECK-DAG: %[[F0:.+]] = stablehlo.fma %{{.+}}, %arg0, %arg2 : tensor<2x2xf32>
// CHECK-DAG: %[[F1:.+]] = stablehlo.fma %{{.+}}, %arg1, %arg3 : tensor<2x3xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %[[F0]], %[[F1]], dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
// CHECK-NOT: stablehlo.concatenate
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @piecewise_fma_op
// CYCLE-NOT: stablehlo.broadcast_in_dim
// CYCLE: stablehlo.concatenate
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return
func.func @piecewise_fma_op(
    %a0: tensor<2x2xf32>, %a1: tensor<2x3xf32>,
    %b0: tensor<2x2xf32>, %b1: tensor<2x3xf32>) -> tensor<2x5xf32> {
  %w = stablehlo.constant dense<[0.5, 0.5, -0.125, -0.125, -0.125]> : tensor<5xf32>
  %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<5xf32>) -> tensor<2x5xf32>
  %c1 = stablehlo.concatenate %a0, %a1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %c2 = stablehlo.concatenate %b0, %b1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %r = stablehlo.fma %wb, %c1, %c2 : tensor<2x5xf32>
  return %r : tensor<2x5xf32>
}

// -----

// Piecewise-constant FMA where both sides are zero-padded concatenates along
// dim 1 collapses both pads and both concatenates into a single concatenate
// and folds the zero-padded additions inline.

// CHECK-LABEL: func.func @piecewise_fma_with_pads
// CHECK-NOT: stablehlo.broadcast_in_dim
// CHECK-NOT: stablehlo.pad
// CHECK-DAG: %[[M0:.+]] = stablehlo.multiply %{{.+}}, %arg0 : tensor<2x1x4xf32>
// CHECK-DAG: %[[M1:.+]] = stablehlo.multiply %{{.+}}, %arg1 : tensor<2x3x4xf32>
// CHECK-DAG: %[[A1:.+]] = stablehlo.add %[[M1]], %arg2 : tensor<2x3x4xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %[[M0]], %[[A1]], %{{.+}}, dim = 1 : (tensor<2x1x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x5x4xf32>
// CHECK-NOT: stablehlo.concatenate
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @piecewise_fma_with_pads
// CYCLE-NOT: stablehlo.broadcast_in_dim
// CYCLE-NOT: stablehlo.pad
// CYCLE-DAG: %[[M0:.+]] = stablehlo.multiply %{{.+}}, %arg0 : tensor<2x1x4xf32>
// CYCLE-DAG: %[[M1:.+]] = stablehlo.multiply %{{.+}}, %arg1 : tensor<2x3x4xf32>
// CYCLE-DAG: %[[A1:.+]] = stablehlo.add %[[M1]], %arg2 : tensor<2x3x4xf32>
// CYCLE: %[[R:.+]] = stablehlo.concatenate %[[M0]], %[[A1]], %arg3, dim = 1 : (tensor<2x1x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x5x4xf32>
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return %[[R]]
func.func @piecewise_fma_with_pads(
    %a0: tensor<2x1x4xf32>, %a1: tensor<2x3x4xf32>,
    %b1: tensor<2x3x4xf32>, %b2: tensor<2x1x4xf32>) -> tensor<2x5x4xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %w = stablehlo.constant dense<[0.5, -0.125, -0.125, -0.125, 0.5]> : tensor<5xf32>
  %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<5xf32>) -> tensor<2x5x4xf32>
  %c1 = stablehlo.concatenate %a0, %a1, dim = 1 : (tensor<2x1x4xf32>, tensor<2x3x4xf32>) -> tensor<2x4x4xf32>
  %p1 = stablehlo.pad %c1, %zero, low = [0, 0, 0], high = [0, 1, 0], interior = [0, 0, 0] : (tensor<2x4x4xf32>, tensor<f32>) -> tensor<2x5x4xf32>
  %c2 = stablehlo.concatenate %b1, %b2, dim = 1 : (tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x4x4xf32>
  %p2 = stablehlo.pad %c2, %zero, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<2x4x4xf32>, tensor<f32>) -> tensor<2x5x4xf32>
  %m = stablehlo.multiply %wb, %p1 : tensor<2x5x4xf32>
  %r = stablehlo.add %m, %p2 : tensor<2x5x4xf32>
  return %r : tensor<2x5x4xf32>
}

// -----

// Aligned concatenates with splat-zero pieces in add fold the zero pieces
// inline and collapse to a single concatenate.

// CHECK-LABEL: func.func @aligned_zero_concat_add
// CHECK: %[[S:.+]] = stablehlo.add %arg0, %arg3 : tensor<2x3xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %arg2, %[[S]], %arg1, dim = 1 : (tensor<2x1xf32>, tensor<2x3xf32>, tensor<2x2xf32>) -> tensor<2x6xf32>
// CHECK-NOT: stablehlo.concatenate
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @aligned_zero_concat_add
// CYCLE: %[[S:.+]] = stablehlo.add %arg0, %arg3 : tensor<2x3xf32>
// CYCLE: %[[R:.+]] = stablehlo.concatenate %arg2, %[[S]], %arg1, dim = 1 : (tensor<2x1xf32>, tensor<2x3xf32>, tensor<2x2xf32>) -> tensor<2x6xf32>
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return %[[R]]
func.func @aligned_zero_concat_add(
    %a1: tensor<2x3xf32>, %a2: tensor<2x2xf32>,
    %b0: tensor<2x1xf32>, %b1: tensor<2x3xf32>) -> tensor<2x6xf32> {
  %z1 = stablehlo.constant dense<0.0> : tensor<2x1xf32>
  %z2 = stablehlo.constant dense<0.0> : tensor<2x2xf32>
  %c1 = stablehlo.concatenate %z1, %a1, %a2, dim = 1 : (tensor<2x1xf32>, tensor<2x3xf32>, tensor<2x2xf32>) -> tensor<2x6xf32>
  %c2 = stablehlo.concatenate %b0, %b1, %z2, dim = 1 : (tensor<2x1xf32>, tensor<2x3xf32>, tensor<2x2xf32>) -> tensor<2x6xf32>
  %r = stablehlo.add %c1, %c2 : tensor<2x6xf32>
  return %r : tensor<2x6xf32>
}

// -----

// Aligned concatenates with a splat-one piece in multiply fold the unit
// multiply inline.

// CHECK-LABEL: func.func @aligned_one_mul
// CHECK: %[[M:.+]] = stablehlo.multiply %arg0, %arg2 : tensor<2x3xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %arg1, %[[M]], dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
// CHECK-NOT: stablehlo.concatenate
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @aligned_one_mul
// CYCLE: %[[M:.+]] = stablehlo.multiply %arg0, %arg2 : tensor<2x3xf32>
// CYCLE: %[[R:.+]] = stablehlo.concatenate %arg1, %[[M]], dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return %[[R]]
func.func @aligned_one_mul(%a1: tensor<2x3xf32>, %b0: tensor<2x2xf32>, %b1: tensor<2x3xf32>) -> tensor<2x5xf32> {
  %one = stablehlo.constant dense<1.0> : tensor<2x2xf32>
  %c1 = stablehlo.concatenate %one, %a1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %c2 = stablehlo.concatenate %b0, %b1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %r = stablehlo.multiply %c1, %c2 : tensor<2x5xf32>
  return %r : tensor<2x5xf32>
}

// -----

// Direct 1D piecewise-constant integer tensor (no broadcast_in_dim).

// CHECK-LABEL: func.func @piecewise_1d_int
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<2> : tensor<2xi64>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<5> : tensor<3xi64>
// CHECK-DAG: %[[M0:.+]] = stablehlo.multiply %[[C0]], %arg0 : tensor<2xi64>
// CHECK-DAG: %[[M1:.+]] = stablehlo.multiply %[[C1]], %arg1 : tensor<3xi64>
// CHECK: %[[R:.+]] = stablehlo.concatenate %[[M0]], %[[M1]], dim = 0 : (tensor<2xi64>, tensor<3xi64>) -> tensor<5xi64>
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @piecewise_1d_int
// CYCLE: stablehlo.concatenate
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return
func.func @piecewise_1d_int(%a0: tensor<2xi64>, %a1: tensor<3xi64>) -> tensor<5xi64> {
  %w = stablehlo.constant dense<[2, 2, 5, 5, 5]> : tensor<5xi64>
  %c = stablehlo.concatenate %a0, %a1, dim = 0 : (tensor<2xi64>, tensor<3xi64>) -> tensor<5xi64>
  %m = stablehlo.multiply %w, %c : tensor<5xi64>
  return %m : tensor<5xi64>
}

// -----

// Complex zero-padded aligned concatenates fold the complex zero pieces.

// CHECK-LABEL: func.func @complex_zero_pad_add
// CHECK-NOT: stablehlo.pad
// CHECK: %[[S:.+]] = stablehlo.add %arg1, %arg2 : tensor<3xcomplex<f64>>
// CHECK: %[[R:.+]] = stablehlo.concatenate %arg0, %[[S]], %arg3, dim = 0 : (tensor<2xcomplex<f64>>, tensor<3xcomplex<f64>>, tensor<2xcomplex<f64>>) -> tensor<7xcomplex<f64>>
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @complex_zero_pad_add
// CYCLE-NOT: stablehlo.pad
// CYCLE: %[[S:.+]] = stablehlo.add %arg1, %arg2 : tensor<3xcomplex<f64>>
// CYCLE: %[[R:.+]] = stablehlo.concatenate %arg0, %[[S]], %arg3, dim = 0 : (tensor<2xcomplex<f64>>, tensor<3xcomplex<f64>>, tensor<2xcomplex<f64>>) -> tensor<7xcomplex<f64>>
// CYCLE: return %[[R]]
func.func @complex_zero_pad_add(
    %a0: tensor<2xcomplex<f64>>, %a1: tensor<3xcomplex<f64>>,
    %b1: tensor<3xcomplex<f64>>, %b2: tensor<2xcomplex<f64>>) -> tensor<7xcomplex<f64>> {
  %zero = stablehlo.constant dense<(0.0, 0.0)> : tensor<complex<f64>>
  %c1 = stablehlo.concatenate %a0, %a1, dim = 0 : (tensor<2xcomplex<f64>>, tensor<3xcomplex<f64>>) -> tensor<5xcomplex<f64>>
  %p1 = stablehlo.pad %c1, %zero, low = [0], high = [2], interior = [0] : (tensor<5xcomplex<f64>>, tensor<complex<f64>>) -> tensor<7xcomplex<f64>>
  %c2 = stablehlo.concatenate %b1, %b2, dim = 0 : (tensor<3xcomplex<f64>>, tensor<2xcomplex<f64>>) -> tensor<5xcomplex<f64>>
  %p2 = stablehlo.pad %c2, %zero, low = [2], high = [0], interior = [0] : (tensor<5xcomplex<f64>>, tensor<complex<f64>>) -> tensor<7xcomplex<f64>>
  %r = stablehlo.add %p1, %p2 : tensor<7xcomplex<f64>>
  return %r : tensor<7xcomplex<f64>>
}

// -----

// Sharding is preserved on the outer concatenate while enzymexla analysis
// attributes and sharding are stripped from the smaller piece ops.

// CHECK-LABEL: func.func @sharding_and_attrs
// CHECK-NOT: enzymexla.no_nan
// CHECK: stablehlo.multiply %{{.+}}, %arg0 : tensor<2x1x4xf32>
// CHECK: stablehlo.multiply %{{.+}}, %arg1 : tensor<2x3x4xf32>
// CHECK: stablehlo.concatenate %{{.+}}, %{{.+}}, dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {}]>]>} : (tensor<2x1x4xf32>, tensor<2x3x4xf32>) -> tensor<2x4x4xf32>

// CYCLE-LABEL: func.func @sharding_and_attrs
// CYCLE-NOT: enzymexla.no_nan
// CYCLE: stablehlo.concatenate %{{.+}}, %{{.+}}, dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {}]>]>}
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @sharding_and_attrs(%a0: tensor<2x1x4xf32>, %a1: tensor<2x3x4xf32>) -> tensor<2x4x4xf32> {
    %w = stablehlo.constant dense<[0.5, -0.125, -0.125, -0.125]> : tensor<4xf32>
    %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<4xf32>) -> tensor<2x4x4xf32>
    %c = stablehlo.concatenate %a0, %a1, dim = 1 : (tensor<2x1x4xf32>, tensor<2x3x4xf32>) -> tensor<2x4x4xf32>
    %m = stablehlo.multiply %wb, %c {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>], sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {}]>]>} : tensor<2x4x4xf32>
    return %m : tensor<2x4x4xf32>
  }
}

// -----

// Negative: multi-use concatenate is left alone.

// CHECK-LABEL: func.func @neg_multi_use_concat
// CHECK: stablehlo.broadcast_in_dim
// CHECK: stablehlo.concatenate %arg0, %arg1
// CHECK: stablehlo.multiply

// CYCLE-LABEL: func.func @neg_multi_use_concat
// CYCLE: stablehlo.broadcast_in_dim
// CYCLE: stablehlo.concatenate %arg0, %arg1
func.func @neg_multi_use_concat(%a0: tensor<2x1x4xf32>, %a1: tensor<2x3x4xf32>) -> (tensor<2x4x4xf32>, tensor<2x4x4xf32>) {
  %w = stablehlo.constant dense<[0.5, -0.125, -0.125, -0.125]> : tensor<4xf32>
  %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<4xf32>) -> tensor<2x4x4xf32>
  %c = stablehlo.concatenate %a0, %a1, dim = 1 : (tensor<2x1x4xf32>, tensor<2x3x4xf32>) -> tensor<2x4x4xf32>
  %m = stablehlo.multiply %wb, %c : tensor<2x4x4xf32>
  return %m, %c : tensor<2x4x4xf32>, tensor<2x4x4xf32>
}

// -----

// Negative: non-piecewise 1D constant (varies inside a piece) is left alone.

// CHECK-LABEL: func.func @neg_non_piecewise_const
// CHECK: stablehlo.broadcast_in_dim
// CHECK: stablehlo.concatenate %arg0, %arg1
// CHECK: stablehlo.multiply

// CYCLE-LABEL: func.func @neg_non_piecewise_const
// CYCLE: stablehlo.broadcast_in_dim
func.func @neg_non_piecewise_const(%a0: tensor<2x2x4xf32>, %a1: tensor<2x2x4xf32>) -> tensor<2x4x4xf32> {
  %w = stablehlo.constant dense<[1.0, 2.0, 3.0, 3.0]> : tensor<4xf32>
  %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<4xf32>) -> tensor<2x4x4xf32>
  %c = stablehlo.concatenate %a0, %a1, dim = 1 : (tensor<2x2x4xf32>, tensor<2x2x4xf32>) -> tensor<2x4x4xf32>
  %m = stablehlo.multiply %wb, %c : tensor<2x4x4xf32>
  return %m : tensor<2x4x4xf32>
}

// -----

// Negative: uniform splat constant stays hoisted outside the concatenate.

// CHECK-LABEL: func.func @neg_uniform_splat
// CHECK: stablehlo.concatenate %arg0, %arg1
// CHECK: stablehlo.multiply

// CYCLE-LABEL: func.func @neg_uniform_splat
// CYCLE: stablehlo.concatenate %arg0, %arg1
// CYCLE: stablehlo.multiply
func.func @neg_uniform_splat(%a0: tensor<2x2x4xf32>, %a1: tensor<2x3x4xf32>) -> tensor<2x5x4xf32> {
  %w = stablehlo.constant dense<0.5> : tensor<2x5x4xf32>
  %c = stablehlo.concatenate %a0, %a1, dim = 1 : (tensor<2x2x4xf32>, tensor<2x3x4xf32>) -> tensor<2x5x4xf32>
  %m = stablehlo.multiply %w, %c : tensor<2x5x4xf32>
  return %m : tensor<2x5x4xf32>
}

// -----

// Negative: same single-use concatenate used twice (distinctConcats == 1) is
// left alone even when its pieces carry non-uniform constants.

// CHECK-LABEL: func.func @neg_same_concat_twice
// CHECK: %[[C:.+]] = stablehlo.concatenate
// CHECK: stablehlo.multiply %[[C]], %[[C]]

// CYCLE-LABEL: func.func @neg_same_concat_twice
// CYCLE: %[[C:.+]] = stablehlo.concatenate
// CYCLE: stablehlo.multiply %[[C]], %[[C]]
func.func @neg_same_concat_twice(%a0: tensor<2x2xf32>, %a1: tensor<2x3xf32>) -> tensor<2x5xf32> {
  %c0 = stablehlo.constant dense<0.5> : tensor<2x2xf32>
  %c1 = stablehlo.constant dense<-0.125> : tensor<2x3xf32>
  %m0 = stablehlo.multiply %c0, %a0 : tensor<2x2xf32>
  %m1 = stablehlo.multiply %c1, %a1 : tensor<2x3xf32>
  %c = stablehlo.concatenate %m0, %m1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %sq = stablehlo.multiply %c, %c : tensor<2x5xf32>
  return %sq : tensor<2x5xf32>
}

// -----

// Negative: two concatenates of the same pieces are one column. That is what
// concat_elementwise hoists concat(mul(m0, m0), mul(m1, m1)) into (the next
// test); splitting it again would be undone by that hoist, without end.

// CHECK-LABEL: func.func @neg_duplicate_concats
// CHECK: %[[C1:.+]] = stablehlo.concatenate
// CHECK: %[[C2:.+]] = stablehlo.concatenate
// CHECK: stablehlo.multiply %[[C1]], %[[C2]]

// CYCLE-LABEL: func.func @neg_duplicate_concats
// CYCLE: %[[C1:.+]] = stablehlo.concatenate
// CYCLE: %[[C2:.+]] = stablehlo.concatenate
// CYCLE: stablehlo.multiply %[[C1]], %[[C2]]
func.func @neg_duplicate_concats(%a0: tensor<2x2xf32>, %a1: tensor<2x3xf32>) -> tensor<2x5xf32> {
  %c0 = stablehlo.constant dense<0.5> : tensor<2x2xf32>
  %c1 = stablehlo.constant dense<-0.125> : tensor<2x3xf32>
  %m0 = stablehlo.multiply %c0, %a0 : tensor<2x2xf32>
  %m1 = stablehlo.multiply %c1, %a1 : tensor<2x3xf32>
  %k1 = stablehlo.concatenate %m0, %m1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %k2 = stablehlo.concatenate %m0, %m1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %sq = stablehlo.multiply %k1, %k2 : tensor<2x5xf32>
  return %sq : tensor<2x5xf32>
}

// -----

// CHECK-LABEL: func.func @squared_scaled_pieces
// CHECK: stablehlo.concatenate

// CYCLE-LABEL: func.func @squared_scaled_pieces
// CYCLE: %[[C1:.+]] = stablehlo.concatenate
// CYCLE: %[[C2:.+]] = stablehlo.concatenate
// CYCLE: stablehlo.multiply %[[C1]], %[[C2]]
func.func @squared_scaled_pieces(%a0: tensor<2x2xf32>, %a1: tensor<2x3xf32>) -> tensor<2x5xf32> {
  %c0 = stablehlo.constant dense<0.5> : tensor<2x2xf32>
  %c1 = stablehlo.constant dense<-0.125> : tensor<2x3xf32>
  %m0 = stablehlo.multiply %c0, %a0 : tensor<2x2xf32>
  %m1 = stablehlo.multiply %c1, %a1 : tensor<2x3xf32>
  %s0 = stablehlo.multiply %m0, %m0 : tensor<2x2xf32>
  %s1 = stablehlo.multiply %m1, %m1 : tensor<2x3xf32>
  %r = stablehlo.concatenate %s0, %s1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  return %r : tensor<2x5xf32>
}

// -----

// The same with a splat for a piece: concat_to_pad makes pads of the two
// hoisted concatenates, which still are one column.

// CHECK-LABEL: func.func @doubled_pieces_splat_end
// CHECK: stablehlo.concatenate

// CYCLE-LABEL: func.func @doubled_pieces_splat_end
// CYCLE: %[[P1:.+]] = stablehlo.pad
// CYCLE: %[[P2:.+]] = stablehlo.pad
// CYCLE: stablehlo.add %[[P1]], %[[P2]]
func.func @doubled_pieces_splat_end(%a1: tensor<2x3xf32>) -> tensor<2x5xf32> {
  %two = stablehlo.constant dense<2.0> : tensor<2x2xf32>
  %c1 = stablehlo.constant dense<-0.125> : tensor<2x3xf32>
  %m1 = stablehlo.multiply %c1, %a1 : tensor<2x3xf32>
  %s0 = stablehlo.add %two, %two : tensor<2x2xf32>
  %s1 = stablehlo.add %m1, %m1 : tensor<2x3xf32>
  %r = stablehlo.concatenate %s0, %s1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  return %r : tensor<2x5xf32>
}

// -----

// Negative: plain aligned add(concat, concat) without piecewise constants or
// identity-fold pieces is left alone (no conflict with concat_elementwise).

// CHECK-LABEL: func.func @neg_plain_concat_add
// CHECK: stablehlo.concatenate %arg0, %arg1
// CHECK: stablehlo.concatenate %arg2, %arg3
// CHECK: stablehlo.add

// CYCLE-LABEL: func.func @neg_plain_concat_add
// CYCLE: stablehlo.concatenate %arg0, %arg1
// CYCLE: stablehlo.concatenate %arg2, %arg3
// CYCLE: stablehlo.add
func.func @neg_plain_concat_add(
    %a0: tensor<2x2xf32>, %a1: tensor<2x3xf32>,
    %b0: tensor<2x2xf32>, %b1: tensor<2x3xf32>) -> tensor<2x5xf32> {
  %c1 = stablehlo.concatenate %a0, %a1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %c2 = stablehlo.concatenate %b0, %b1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %r = stablehlo.add %c1, %c2 : tensor<2x5xf32>
  return %r : tensor<2x5xf32>
}

// -----

// Negative: all unit-size pieces along dim are left alone for batching
// (ConcatInsertDimToBatch / ConcatReshapeReduce).

// CHECK-LABEL: func.func @neg_all_unit_extents
// CHECK: stablehlo.broadcast_in_dim
// CHECK: stablehlo.concatenate %arg0, %arg1
// CHECK: stablehlo.multiply

// CYCLE-LABEL: func.func @neg_all_unit_extents
// CYCLE: stablehlo.broadcast_in_dim
func.func @neg_all_unit_extents(%a0: tensor<1x4xf32>, %a1: tensor<1x4xf32>) -> tensor<2x4xf32> {
  %w = stablehlo.constant dense<[0.5, -0.125]> : tensor<2xf32>
  %wb = stablehlo.broadcast_in_dim %w, dims = [0] : (tensor<2xf32>) -> tensor<2x4xf32>
  %c = stablehlo.concatenate %a0, %a1, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<2x4xf32>
  %m = stablehlo.multiply %wb, %c : tensor<2x4xf32>
  return %m : tensor<2x4xf32>
}

// -----

// Negative: elementwise op read by >= 2 slices along dim is left alone
// (avoids undoing SliceToBatch).

// CHECK-LABEL: func.func @neg_multi_slice_users
// CHECK: stablehlo.broadcast_in_dim
// CHECK: stablehlo.concatenate %arg0, %arg1
// CHECK: stablehlo.multiply

// CYCLE-LABEL: func.func @neg_multi_slice_users
// CYCLE: stablehlo.broadcast_in_dim
func.func @neg_multi_slice_users(%a0: tensor<2x2xf32>, %a1: tensor<2x3xf32>) -> (tensor<2x2xf32>, tensor<2x3xf32>) {
  %w = stablehlo.constant dense<[0.5, 0.5, -0.125, -0.125, -0.125]> : tensor<5xf32>
  %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<5xf32>) -> tensor<2x5xf32>
  %c = stablehlo.concatenate %a0, %a1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %m = stablehlo.multiply %wb, %c : tensor<2x5xf32>
  %s0 = stablehlo.slice %m [0:2, 0:2] : (tensor<2x5xf32>) -> tensor<2x2xf32>
  %s1 = stablehlo.slice %m [0:2, 2:5] : (tensor<2x5xf32>) -> tensor<2x3xf32>
  return %s0, %s1 : tensor<2x2xf32>, tensor<2x3xf32>
}

// -----

// Negative: 3-piece subtract of opposite zero-pads is left alone so it does
// not cycle with ConcatenateSubtractToSubtractPad.

// CHECK-LABEL: func.func @neg_subtract_opposite_zero_pads
// CHECK: stablehlo.pad
// CHECK: stablehlo.pad
// CHECK: stablehlo.subtract

// CYCLE-LABEL: func.func @neg_subtract_opposite_zero_pads
// CYCLE: stablehlo.pad
// CYCLE: stablehlo.pad
// CYCLE: stablehlo.subtract
func.func @neg_subtract_opposite_zero_pads(
    %left: tensor<2x2xf32>, %a: tensor<2x3xf32>,
    %b: tensor<2x3xf32>, %c: tensor<2x2xf32>) -> tensor<2x7xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %c1 = stablehlo.concatenate %left, %a, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
  %p1 = stablehlo.pad %c1, %zero, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<2x5xf32>, tensor<f32>) -> tensor<2x7xf32>
  %c2 = stablehlo.concatenate %b, %c, dim = 1 : (tensor<2x3xf32>, tensor<2x2xf32>) -> tensor<2x5xf32>
  %p2 = stablehlo.pad %c2, %zero, low = [0, 2], high = [0, 0], interior = [0, 0] : (tensor<2x5xf32>, tensor<f32>) -> tensor<2x7xf32>
  %r = stablehlo.subtract %p1, %p2 : tensor<2x7xf32>
  return %r : tensor<2x7xf32>
}

// -----

// Negative: the same with the second pad folded to a constant that is zero
// over the first piece, which is what concatenate_subtract_to_subtract_pad
// makes of concat(left, a - 1, -3).

// CHECK-LABEL: func.func @neg_subtract_zero_lead_constant
// CHECK: stablehlo.pad
// CHECK: stablehlo.subtract

// CYCLE-LABEL: func.func @neg_subtract_zero_lead_constant
// CYCLE: stablehlo.pad
// CYCLE: stablehlo.subtract
func.func @neg_subtract_zero_lead_constant(%left: tensor<3xf32>, %a: tensor<2xf32>) -> tensor<7xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %w = stablehlo.constant dense<[0.0, 0.0, 0.0, 1.0, 1.0, 3.0, 3.0]> : tensor<7xf32>
  %c = stablehlo.concatenate %left, %a, dim = 0 : (tensor<3xf32>, tensor<2xf32>) -> tensor<5xf32>
  %p = stablehlo.pad %c, %zero, low = [0], high = [2], interior = [0] : (tensor<5xf32>, tensor<f32>) -> tensor<7xf32>
  %r = stablehlo.subtract %p, %w : tensor<7xf32>
  return %r : tensor<7xf32>
}

// -----

// Negative: plain pad + pad without any concatenate is left to
// AddPadPadToConcat / BinopPadPad.

// CHECK-LABEL: func.func @neg_plain_pad_pad
// CHECK: stablehlo.pad
// CHECK: stablehlo.pad
// CHECK: stablehlo.add

// CYCLE-LABEL: func.func @neg_plain_pad_pad
// CYCLE: stablehlo.pad
// CYCLE: stablehlo.pad
// CYCLE: stablehlo.add
func.func @neg_plain_pad_pad(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> tensor<2x6xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %p1 = stablehlo.pad %a, %zero, low = [0, 0], high = [0, 3], interior = [0, 0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2x6xf32>
  %p2 = stablehlo.pad %b, %zero, low = [0, 3], high = [0, 0], interior = [0, 0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2x6xf32>
  %r = stablehlo.add %p1, %p2 : tensor<2x6xf32>
  return %r : tensor<2x6xf32>
}

// -----

// Mixed splat/non-constant piece column (e.g. after constant reassociation
// pushes a piece's scalar factor inside a pad) stays fused into a single
// concatenate and is not re-hoisted by concat_elementwise into a padded
// tensor alongside a second concatenate.

// CHECK-LABEL: func.func @mixed_splat_fma_chain
// CHECK-DAG: %[[A0:.+]] = stablehlo.add %{{.+}}, %arg3 : tensor<2x2x4xf32>
// CHECK-DAG: %[[A1:.+]] = stablehlo.add %{{.+}}, %arg4 : tensor<2x3x4xf32>
// CHECK-DAG: %[[A2:.+]] = stablehlo.add %{{.+}}, %arg5 : tensor<2x1x4xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %[[A0]], %[[A1]], %[[A2]], dim = 1 : (tensor<2x2x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x6x4xf32>
// CHECK-NOT: stablehlo.concatenate
// CHECK: return %[[R]]

// CYCLE-LABEL: func.func @mixed_splat_fma_chain
// CYCLE-NOT: stablehlo.pad
// CYCLE: stablehlo.concatenate
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return
func.func @mixed_splat_fma_chain(
    %a0: tensor<2x2x4xf32>, %scale: tensor<2x3x4xf32>, %a1: tensor<2x3x4xf32>,
    %b0: tensor<2x2x4xf32>, %b1: tensor<2x3x4xf32>, %b2: tensor<2x1x4xf32>,
    %a2: tensor<2x1x4xf32>) -> tensor<2x6x4xf32> {
  %c0 = stablehlo.constant dense<0.5> : tensor<2x2x4xf32>
  %c2 = stablehlo.constant dense<0.5> : tensor<2x1x4xf32>
  %m0 = stablehlo.multiply %c0, %a0 : tensor<2x2x4xf32>
  %m1 = stablehlo.multiply %scale, %a1 : tensor<2x3x4xf32>
  %m2 = stablehlo.multiply %c2, %a2 : tensor<2x1x4xf32>
  %c_lhs = stablehlo.concatenate %m0, %m1, %m2, dim = 1 : (tensor<2x2x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x6x4xf32>
  %c_rhs = stablehlo.concatenate %b0, %b1, %b2, dim = 1 : (tensor<2x2x4xf32>, tensor<2x3x4xf32>, tensor<2x1x4xf32>) -> tensor<2x6x4xf32>
  %r = stablehlo.add %c_lhs, %c_rhs : tensor<2x6x4xf32>
  return %r : tensor<2x6x4xf32>
}

// -----

// Positive guard check: concat(mul(0.5, slice(x, 0:2)), mul(-0.125, slice(x, 2:5)))
// still hoists under concat_elementwise / concat_push_binop_mul because the
// non-constant slices merge back to %x (eliminating the concatenate).

// CHECK-LABEL: func.func @pos_hoist_collapsing_slices
// CHECK: stablehlo.concatenate

// CYCLE-LABEL: func.func @pos_hoist_collapsing_slices
// CYCLE: stablehlo.multiply
// CYCLE-NOT: stablehlo.concatenate
// CYCLE: return
func.func @pos_hoist_collapsing_slices(%x: tensor<5xf32>) -> tensor<5xf32> {
  %c0 = stablehlo.constant dense<0.5> : tensor<2xf32>
  %c1 = stablehlo.constant dense<-0.125> : tensor<3xf32>
  %s0 = stablehlo.slice %x [0:2] : (tensor<5xf32>) -> tensor<2xf32>
  %s1 = stablehlo.slice %x [2:5] : (tensor<5xf32>) -> tensor<3xf32>
  %m0 = stablehlo.multiply %c0, %s0 : tensor<2xf32>
  %m1 = stablehlo.multiply %c1, %s1 : tensor<3xf32>
  %r = stablehlo.concatenate %m0, %m1, dim = 0 : (tensor<2xf32>, tensor<3xf32>) -> tensor<5xf32>
  return %r : tensor<5xf32>
}

// -----

// A column that is one splat (the subtrahends) hoists as one constant next to
// the one concatenate, and the hoisted subtract is not split again, whether or
// not concat_to_pad makes a pad of the two constants first.

// CHECK-LABEL: func.func @uniform_splat_column
// CHECK: stablehlo.concatenate

// CYCLE-LABEL: func.func @uniform_splat_column
// CYCLE: %[[C:.+]] = stablehlo.concatenate
// CYCLE: stablehlo.subtract %[[C]], %{{.+}} : tensor<2x4xf32>
func.func @uniform_splat_column(%a0: tensor<2x3xf32>, %a1: tensor<2x1xf32>) -> tensor<2x4xf32> {
  %c0 = stablehlo.constant dense<1.0> : tensor<2x3xf32>
  %c1 = stablehlo.constant dense<0.5> : tensor<2x1xf32>
  %one0 = stablehlo.constant dense<1.0> : tensor<2x3xf32>
  %one1 = stablehlo.constant dense<1.0> : tensor<2x1xf32>
  %s0 = stablehlo.add %a0, %c0 : tensor<2x3xf32>
  %s1 = stablehlo.add %a1, %c1 : tensor<2x1xf32>
  %d0 = stablehlo.subtract %s0, %one0 : tensor<2x3xf32>
  %d1 = stablehlo.subtract %s1, %one1 : tensor<2x1xf32>
  %r = stablehlo.concatenate %d0, %d1, dim = 1 : (tensor<2x3xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %r : tensor<2x4xf32>
}

// -----

// The same with one of the splats a slice of a larger one.

// CHECK-LABEL: func.func @uniform_splat_column_through_slice
// CHECK: stablehlo.concatenate

// CYCLE-LABEL: func.func @uniform_splat_column_through_slice
// CYCLE: %[[C:.+]] = stablehlo.concatenate
// CYCLE: stablehlo.subtract %[[C]], %{{.+}} : tensor<2x4xf32>
func.func @uniform_splat_column_through_slice(%a0: tensor<2x3xf32>, %a1: tensor<2x1xf32>) -> tensor<2x4xf32> {
  %c0 = stablehlo.constant dense<1.0> : tensor<2x3xf32>
  %c1 = stablehlo.constant dense<0.5> : tensor<2x1xf32>
  %ones = stablehlo.constant dense<1.0> : tensor<2x4xf32>
  %one1 = stablehlo.slice %ones [0:2, 3:4] : (tensor<2x4xf32>) -> tensor<2x1xf32>
  %s0 = stablehlo.add %a0, %c0 : tensor<2x3xf32>
  %s1 = stablehlo.add %a1, %c1 : tensor<2x1xf32>
  %d0 = stablehlo.subtract %s0, %c0 : tensor<2x3xf32>
  %d1 = stablehlo.subtract %s1, %one1 : tensor<2x1xf32>
  %r = stablehlo.concatenate %d0, %d1, dim = 1 : (tensor<2x3xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %r : tensor<2x4xf32>
}
