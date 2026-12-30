// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | stablehlo-translate --interpret
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=dynamic_i32 outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s --check-prefix=DYN-I32
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=dynamic_ui32 outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s --check-prefix=DYN-UI32

module {
  func.func private @static_i32(%x: tensor<3xf32>) -> tensor<3xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %cN = stablehlo.constant dense<3> : tensor<i32>
    %r0, %r1 = stablehlo.while(%i = %c0, %acc = %x) : tensor<i32>, tensor<3xf32>
    cond {
      %p = stablehlo.compare LT, %i, %cN : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %na = stablehlo.multiply %acc, %acc : tensor<3xf32>
      stablehlo.return %ni, %na : tensor<i32>, tensor<3xf32>
    }
    return %r1 : tensor<3xf32>
  }

  func.func private @static_i16_2d(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i16>
    %c1 = stablehlo.constant dense<1> : tensor<i16>
    %cN = stablehlo.constant dense<2> : tensor<i16>
    %r0, %r1 = stablehlo.while(%i = %c0, %acc = %x) : tensor<i16>, tensor<2x3xf32>
    cond {
      %p = stablehlo.compare LT, %i, %cN : (tensor<i16>, tensor<i16>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i16>
      %na = stablehlo.multiply %acc, %acc : tensor<2x3xf32>
      stablehlo.return %ni, %na : tensor<i16>, tensor<2x3xf32>
    }
    return %r1 : tensor<2x3xf32>
  }

  func.func private @static_ui32(%x: tensor<3xf32>) -> tensor<3xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<ui32>
    %c1 = stablehlo.constant dense<1> : tensor<ui32>
    %cN = stablehlo.constant dense<3> : tensor<ui32>
    %r0, %r1 = stablehlo.while(%i = %c0, %acc = %x) : tensor<ui32>, tensor<3xf32>
    cond {
      %p = stablehlo.compare LT, %i, %cN : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<ui32>
      %na = stablehlo.multiply %acc, %acc : tensor<3xf32>
      stablehlo.return %ni, %na : tensor<ui32>, tensor<3xf32>
    }
    return %r1 : tensor<3xf32>
  }

  func.func private @static_ui64(%x: tensor<3xf32>) -> tensor<3xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<ui64>
    %c1 = stablehlo.constant dense<1> : tensor<ui64>
    %cN = stablehlo.constant dense<3> : tensor<ui64>
    %r0, %r1 = stablehlo.while(%i = %c0, %acc = %x) : tensor<ui64>, tensor<3xf32>
    cond {
      %p = stablehlo.compare LT, %i, %cN : (tensor<ui64>, tensor<ui64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<ui64>
      %na = stablehlo.multiply %acc, %acc : tensor<3xf32>
      stablehlo.return %ni, %na : tensor<ui64>, tensor<3xf32>
    }
    return %r1 : tensor<3xf32>
  }

  func.func private @bounded_dyn_i32(%x: tensor<3xf32>, %n: tensor<i32>) -> tensor<3xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %c4 = stablehlo.constant dense<4> : tensor<i32>
    %cN = stablehlo.minimum %n, %c4 {enzymexla.bounds = [[0, 4]]} : tensor<i32>
    %r0, %r1 = stablehlo.while(%i = %c0, %acc = %x) : tensor<i32>, tensor<3xf32>
    cond {
      %p = stablehlo.compare LT, %i, %cN : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %na = stablehlo.multiply %acc, %acc : tensor<3xf32>
      stablehlo.return %ni, %na : tensor<i32>, tensor<3xf32>
    }
    return %r1 : tensor<3xf32>
  }

  func.func private @bounded_dyn_ui32(%x: tensor<3xf32>, %n: tensor<ui32>) -> tensor<3xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<ui32>
    %c1 = stablehlo.constant dense<1> : tensor<ui32>
    %c4 = stablehlo.constant dense<4> : tensor<ui32>
    %cN = stablehlo.minimum %n, %c4 {enzymexla.bounds = [[0, 4]]} : tensor<ui32>
    %r0, %r1 = stablehlo.while(%i = %c0, %acc = %x) : tensor<ui32>, tensor<3xf32>
    cond {
      %p = stablehlo.compare LT, %i, %cN : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<ui32>
      %na = stablehlo.multiply %acc, %acc : tensor<3xf32>
      stablehlo.return %ni, %na : tensor<ui32>, tensor<3xf32>
    }
    return %r1 : tensor<3xf32>
  }

  func.func @dynamic_i32(%x: tensor<3xf32>, %cN: tensor<i32>) -> tensor<3xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %r0, %r1 = stablehlo.while(%i = %c0, %acc = %x) : tensor<i32>, tensor<3xf32>
    cond {
      %p = stablehlo.compare LT, %i, %cN : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %na = stablehlo.multiply %acc, %acc : tensor<3xf32>
      stablehlo.return %ni, %na : tensor<i32>, tensor<3xf32>
    }
    return %r1 : tensor<3xf32>
  }

  func.func @dynamic_ui32(%x: tensor<3xf32>, %cN: tensor<ui32>) -> tensor<3xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<ui32>
    %c1 = stablehlo.constant dense<1> : tensor<ui32>
    %r0, %r1 = stablehlo.while(%i = %c0, %acc = %x) : tensor<ui32>, tensor<3xf32>
    cond {
      %p = stablehlo.compare LT, %i, %cN : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<ui32>
      %na = stablehlo.multiply %acc, %acc : tensor<3xf32>
      stablehlo.return %ni, %na : tensor<ui32>, tensor<3xf32>
    }
    return %r1 : tensor<3xf32>
  }

  func.func @main() {
    %x = stablehlo.constant dense<[1.0, 2.0, -0.5]> : tensor<3xf32>
    %d = stablehlo.constant dense<1.0> : tensor<3xf32>
    %want = stablehlo.constant dense<[8.0, 1024.0, -0.0625]> : tensor<3xf32>

    %x2d = stablehlo.constant dense<[[1.0, 2.0, -0.5], [0.5, -1.0, 1.5]]> : tensor<2x3xf32>
    %d2d = stablehlo.constant dense<1.0> : tensor<2x3xf32>
    %want2d = stablehlo.constant dense<[[4.0, 32.0, -0.5], [0.5, -4.0, 13.5]]> : tensor<2x3xf32>

    %n_i32 = stablehlo.constant dense<3> : tensor<i32>
    %n_ui32 = stablehlo.constant dense<3> : tensor<ui32>

    %g0 = enzyme.autodiff @static_i32(%x, %d) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    check.expect_almost_eq %g0, %want : tensor<3xf32>

    %g1 = enzyme.autodiff @static_i16_2d(%x2d, %d2d) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
    check.expect_almost_eq %g1, %want2d : tensor<2x3xf32>

    %g2 = enzyme.autodiff @static_ui32(%x, %d) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    check.expect_almost_eq %g2, %want : tensor<3xf32>

    %g3 = enzyme.autodiff @static_ui64(%x, %d) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    check.expect_almost_eq %g3, %want : tensor<3xf32>

    %g4 = enzyme.autodiff @bounded_dyn_i32(%x, %n_i32, %d) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3xf32>, tensor<i32>, tensor<3xf32>) -> tensor<3xf32>
    check.expect_almost_eq %g4, %want : tensor<3xf32>

    %g5 = enzyme.autodiff @bounded_dyn_ui32(%x, %n_ui32, %d) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3xf32>, tensor<ui32>, tensor<3xf32>) -> tensor<3xf32>
    check.expect_almost_eq %g5, %want : tensor<3xf32>

    return
  }
}

// CHECK-LABEL: func.func private @diffestatic_i32
// CHECK: stablehlo.dynamic_update_slice {{.*}} : (tensor<3x3xf32>, tensor<1x3xf32>, tensor<i32>, tensor<i32>) -> tensor<3x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}, sizes = [1, 3] : (tensor<3x3xf32>, tensor<i64>, tensor<i64>) -> tensor<1x3xf32>

// CHECK-LABEL: func.func private @diffestatic_i16_2d
// CHECK: stablehlo.dynamic_update_slice {{.*}} : (tensor<2x2x3xf32>, tensor<1x2x3xf32>, tensor<i16>, tensor<i16>, tensor<i16>) -> tensor<2x2x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}, sizes = [1, 2, 3] : (tensor<2x2x3xf32>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x3xf32>

// CHECK-LABEL: func.func private @diffestatic_ui32
// CHECK: stablehlo.dynamic_update_slice {{.*}} : (tensor<3x3xf32>, tensor<1x3xf32>, tensor<ui32>, tensor<ui32>) -> tensor<3x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}, sizes = [1, 3] : (tensor<3x3xf32>, tensor<i64>, tensor<i64>) -> tensor<1x3xf32>

// CHECK-LABEL: func.func private @diffestatic_ui64
// CHECK: stablehlo.dynamic_update_slice {{.*}} : (tensor<3x3xf32>, tensor<1x3xf32>, tensor<ui64>, tensor<ui64>) -> tensor<3x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}, sizes = [1, 3] : (tensor<3x3xf32>, tensor<i64>, tensor<i64>) -> tensor<1x3xf32>

// CHECK-LABEL: func.func private @diffebounded_dyn_i32
// CHECK: stablehlo.dynamic_update_slice {{.*}} : (tensor<4x3xf32>, tensor<1x3xf32>, tensor<i32>, tensor<i32>) -> tensor<4x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}, sizes = [1, 3] : (tensor<4x3xf32>, tensor<i32>, tensor<i32>) -> tensor<1x3xf32>

// CHECK-LABEL: func.func private @diffebounded_dyn_ui32
// CHECK: stablehlo.dynamic_update_slice {{.*}} : (tensor<4x3xf32>, tensor<1x3xf32>, tensor<ui32>, tensor<ui32>) -> tensor<4x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}, sizes = [1, 3] : (tensor<4x3xf32>, tensor<ui32>, tensor<ui32>) -> tensor<1x3xf32>

// DYN-I32-LABEL: func.func @dynamic_i32
// DYN-I32: stablehlo.dynamic_update_slice {{.*}} : (tensor<?x3xf32>, tensor<1x3xf32>, tensor<i32>, tensor<i32>) -> tensor<?x3xf32>
// DYN-I32: stablehlo.dynamic_slice {{.*}}, sizes = [1, 3] : (tensor<?x3xf32>, tensor<i32>, tensor<i32>) -> tensor<1x3xf32>

// DYN-UI32-LABEL: func.func @dynamic_ui32
// DYN-UI32: stablehlo.dynamic_update_slice {{.*}} : (tensor<?x3xf32>, tensor<1x3xf32>, tensor<ui32>, tensor<ui32>) -> tensor<?x3xf32>
// DYN-UI32: stablehlo.dynamic_slice {{.*}}, sizes = [1, 3] : (tensor<?x3xf32>, tensor<ui32>, tensor<ui32>) -> tensor<1x3xf32>
