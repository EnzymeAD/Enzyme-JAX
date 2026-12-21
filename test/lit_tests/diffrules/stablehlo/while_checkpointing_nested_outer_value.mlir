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
