// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math --arith-raise --enzyme-hlo-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --lower-enzymexla-ml --enzyme-hlo-opt --drop-unsupported-attributes --symbol-dce | stablehlo-translate --interpret
// An inner checkpointed loop reading a value defined in the enclosing loop body
// must replay it from the cache instead of using the non-dominating original.

module {
  func.func private @f(%arg0: tensor<3xf64>) -> tensor<3xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %0:2 = stablehlo.while(%i = %c0, %x = %arg0) : tensor<i64>, tensor<3xf64>
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %s = stablehlo.sine %x : tensor<3xf64>
      %2:2 = stablehlo.while(%j = %c0, %y = %x) : tensor<i64>, tensor<3xf64> attributes {enzyme.disable_mincut, enzyme.checkpoint_period = 2 : i64, enzyme.enable_checkpointing = true}
      cond {
        %p = stablehlo.compare LT, %j, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
        stablehlo.return %p : tensor<i1>
      } do {
        %j1 = stablehlo.add %j, %c1 : tensor<i64>
        %m = stablehlo.multiply %s, %y : tensor<3xf64>
        stablehlo.return %j1, %m : tensor<i64>, tensor<3xf64>
      }
      stablehlo.return %i1, %2#1 : tensor<i64>, tensor<3xf64>
    }
    return %0#1 : tensor<3xf64>
  }
  func.func @main() -> (tensor<3xf64>, tensor<3xf64>) {
    %a = stablehlo.constant dense<[0.5, 1.0, 1.5]> : tensor<3xf64>
    %d = stablehlo.constant dense<[1.0, 1.0, 1.0]> : tensor<3xf64>
    %1:2 = enzyme.autodiff @f(%a, %d) <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]}> : (tensor<3xf64>, tensor<3xf64>) -> (tensor<3xf64>, tensor<3xf64>)
    return %1#0, %1#1 : tensor<3xf64>, tensor<3xf64>
  }
}

// CHECK:  func.func private @diffef(%arg0: tensor<3xf64>, %arg1: tensor<3xf64>) -> (tensor<3xf64>, tensor<3xf64>) {
// CHECK-NEXT:    %c = stablehlo.constant dense<3> : tensor<i64>
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<2x3xf64>
// CHECK-NEXT:    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<4x3xf64>
// CHECK-NEXT:    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<4x2x3xf64>
// CHECK-NEXT:    %c_2 = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT:    %c_3 = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT:    %c_4 = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT:    %c_5 = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT:    %cst_6 = stablehlo.constant dense<0.000000e+00> : tensor<3xf64>
// CHECK-NEXT:    %0:4 = stablehlo.while(%iterArg = %c_5, %iterArg_7 = %arg0, %iterArg_8 = %cst_1, %iterArg_9 = %cst_0) : tensor<i64>, tensor<3xf64>, tensor<4x2x3xf64>, tensor<4x3xf64>
// CHECK-NEXT:    cond {
// CHECK-NEXT:      %2 = stablehlo.compare LT, %iterArg, %c_3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:      stablehlo.return %2 : tensor<i1>
// CHECK-NEXT:    } do {
// CHECK-NEXT:      %2 = stablehlo.reshape %iterArg_7 : (tensor<3xf64>) -> tensor<1x3xf64>
// CHECK-NEXT:      %3 = stablehlo.dynamic_update_slice %iterArg_9, %2, %iterArg, %c_5 : (tensor<4x3xf64>, tensor<1x3xf64>, tensor<i64>, tensor<i64>) -> tensor<4x3xf64>
// CHECK-NEXT:      %4 = stablehlo.add %iterArg, %c_4 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:      %5 = stablehlo.sine %iterArg_7 : tensor<3xf64>
// CHECK-NEXT:      %6:3 = stablehlo.while(%iterArg_10 = %c_5, %iterArg_11 = %iterArg_7, %iterArg_12 = %cst) : tensor<i64>, tensor<3xf64>, tensor<2x3xf64>
// CHECK-NEXT:      cond {
// CHECK-NEXT:        %9 = stablehlo.compare LT, %iterArg_10, %c_2 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:        stablehlo.return %9 : tensor<i1>
// CHECK-NEXT:      } do {
// CHECK-NEXT:        %9:2 = stablehlo.while(%iterArg_13 = %c_5, %iterArg_14 = %iterArg_11) : tensor<i64>, tensor<3xf64> attributes {enzyme.disable_mincut, enzymexla.checkpoint_segment}
// CHECK-NEXT:        cond {
// CHECK-NEXT:          %13 = stablehlo.compare LT, %iterArg_13, %c_2 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:          stablehlo.return %13 : tensor<i1>
// CHECK-NEXT:        } do {
// CHECK-NEXT:          %13 = stablehlo.multiply %5, %iterArg_14 : tensor<3xf64>
// CHECK-NEXT:          %14 = stablehlo.add %iterArg_13, %c_4 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:          stablehlo.return %14, %13 : tensor<i64>, tensor<3xf64>
// CHECK-NEXT:        }
// CHECK-NEXT:        %10 = stablehlo.reshape %iterArg_11 : (tensor<3xf64>) -> tensor<1x3xf64>
// CHECK-NEXT:        %11 = stablehlo.dynamic_update_slice %iterArg_12, %10, %iterArg_10, %c_5 : (tensor<2x3xf64>, tensor<1x3xf64>, tensor<i64>, tensor<i64>) -> tensor<2x3xf64>
// CHECK-NEXT:        %12 = stablehlo.add %iterArg_10, %c_4 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:        stablehlo.return %12, %9#1, %11 : tensor<i64>, tensor<3xf64>, tensor<2x3xf64>
// CHECK-NEXT:      }
// CHECK-NEXT:      %7 = stablehlo.reshape %6#2 : (tensor<2x3xf64>) -> tensor<1x2x3xf64>
// CHECK-NEXT:      %8 = stablehlo.dynamic_update_slice %iterArg_8, %7, %iterArg, %c_5, %c_5 : (tensor<4x2x3xf64>, tensor<1x2x3xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x3xf64>
// CHECK-NEXT:      stablehlo.return %4, %6#1, %8, %3 : tensor<i64>, tensor<3xf64>, tensor<4x2x3xf64>, tensor<4x3xf64>
// CHECK-NEXT:    }
// CHECK-NEXT:    %1:2 = stablehlo.while(%iterArg = %c_5, %iterArg_7 = %arg1) : tensor<i64>, tensor<3xf64>
// CHECK-NEXT:    cond {
// CHECK-NEXT:      %2 = stablehlo.compare LT, %iterArg, %c_3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:      stablehlo.return %2 : tensor<i1>
// CHECK-NEXT:    } do {
// CHECK-NEXT:      %2 = stablehlo.subtract %c, %iterArg {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:      %3 = stablehlo.dynamic_slice %0#3, %2, %c_5, sizes = [1, 3] : (tensor<4x3xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT:      %4 = stablehlo.reshape %3 : (tensor<1x3xf64>) -> tensor<3xf64>
// CHECK-NEXT:      %5 = stablehlo.sine %4 : tensor<3xf64>
// CHECK-NEXT:      %6 = stablehlo.add %iterArg, %c_4 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:      %7:3 = stablehlo.while(%iterArg_8 = %c_5, %iterArg_9 = %iterArg_7, %iterArg_10 = %cst_6) : tensor<i64>, tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT:      cond {
// CHECK-NEXT:        %11 = stablehlo.compare LT, %iterArg_8, %c_2 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:        stablehlo.return %11 : tensor<i1>
// CHECK-NEXT:      } do {
// CHECK-NEXT:        %11 = stablehlo.subtract %c_4, %iterArg_8 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:        %12 = stablehlo.dynamic_slice %0#2, %2, %11, %c_5, sizes = [1, 1, 3] : (tensor<4x2x3xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x1x3xf64>
// CHECK-NEXT:        %13 = stablehlo.reshape %12 : (tensor<1x1x3xf64>) -> tensor<3xf64>
// CHECK-NEXT:        %14:3 = stablehlo.while(%iterArg_11 = %c_5, %iterArg_12 = %13, %iterArg_13 = %cst) : tensor<i64>, tensor<3xf64>, tensor<2x3xf64>
// CHECK-NEXT:        cond {
// CHECK-NEXT:          %17 = stablehlo.compare LT, %iterArg_11, %c_2 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:          stablehlo.return %17 : tensor<i1>
// CHECK-NEXT:        } do {
// CHECK-NEXT:          %17 = stablehlo.reshape %iterArg_12 : (tensor<3xf64>) -> tensor<1x3xf64>
// CHECK-NEXT:          %18 = stablehlo.dynamic_update_slice %iterArg_13, %17, %iterArg_11, %c_5 : (tensor<2x3xf64>, tensor<1x3xf64>, tensor<i64>, tensor<i64>) -> tensor<2x3xf64>
// CHECK-NEXT:          %19 = stablehlo.multiply %5, %iterArg_12 : tensor<3xf64>
// CHECK-NEXT:          %20 = stablehlo.add %iterArg_11, %c_4 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:          stablehlo.return %20, %19, %18 : tensor<i64>, tensor<3xf64>, tensor<2x3xf64>
// CHECK-NEXT:        }
// CHECK-NEXT:        %15:3 = stablehlo.while(%iterArg_11 = %c_5, %iterArg_12 = %iterArg_9, %iterArg_13 = %iterArg_10) : tensor<i64>, tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT:        cond {
// CHECK-NEXT:          %17 = stablehlo.compare LT, %iterArg_11, %c_2 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:          stablehlo.return %17 : tensor<i1>
// CHECK-NEXT:        } do {
// CHECK-NEXT:          %17 = stablehlo.subtract %c_4, %iterArg_11 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:          %18 = stablehlo.dynamic_slice %14#2, %17, %c_5, sizes = [1, 3] : (tensor<2x3xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT:          %19 = stablehlo.reshape %18 : (tensor<1x3xf64>) -> tensor<3xf64>
// CHECK-NEXT:          %20 = stablehlo.multiply %iterArg_12, %19 : tensor<3xf64>
// CHECK-NEXT:          %21 = stablehlo.add %iterArg_13, %20 : tensor<3xf64>
// CHECK-NEXT:          %22 = stablehlo.multiply %iterArg_12, %5 : tensor<3xf64>
// CHECK-NEXT:          %23 = stablehlo.add %iterArg_11, %c_4 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:          stablehlo.return %23, %22, %21 : tensor<i64>, tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT:        }
// CHECK-NEXT:        %16 = stablehlo.add %iterArg_8, %c_4 {enzymexla.bounds = {{.*}} : tensor<i64>
// CHECK-NEXT:        stablehlo.return %16, %15#1, %15#2 : tensor<i64>, tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT:      }
// CHECK-NEXT:      %8 = stablehlo.cosine %4 : tensor<3xf64>
// CHECK-NEXT:      %9 = stablehlo.multiply %7#2, %8 : tensor<3xf64>
// CHECK-NEXT:      %10 = stablehlo.add %7#1, %9 : tensor<3xf64>
// CHECK-NEXT:      stablehlo.return %6, %10 : tensor<i64>, tensor<3xf64>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0#1, %1#1 : tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT:  }
