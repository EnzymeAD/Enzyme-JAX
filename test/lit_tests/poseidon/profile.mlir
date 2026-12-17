// RUN: enzymexlamlir-opt -split-input-file --poseidon-profile %s --verify-diagnostics | FileCheck %s
// RUN: enzymexlamlir-opt -split-input-file --pass-pipeline="builtin.module(poseidon-profile,enzyme{postpasses=\"arith-raise{stablehlo=true},enzyme-batch-to-stablehlo,canonicalize,cse,canonicalize,remove-unnecessary-enzyme-ops,enzyme-simplify-math,canonicalize,cse,canonicalize,arith-raise{stablehlo=true}\"},canonicalize,remove-unnecessary-enzyme-ops,enzyme-simplify-math)" %s --verify-diagnostics | FileCheck %s --check-prefix=ADJOINT

// poseidon-profile adds, for each core poseidon-rewrite would write, the
// least and greatest element of each of its inputs, and the sensitivity
// statistics of the core's output, as results. The output's adjoint comes
// from enzyme.autodiff of a clone of the function in which the output's uses
// outside its chain read it plus a new argument; the second run
// differentiates it as Reactant does.

// CHECK-LABEL: func.func @sqrt_difference
// CHECK-SAME:    -> (tensor<1024xf64>,
// CHECK-SAME:    tensor<f64> {poseidon.bound = "min", poseidon.core = "sqrt_difference/0", poseidon.input = "x0"},
// CHECK-SAME:    tensor<f64> {poseidon.bound = "max", poseidon.core = "sqrt_difference/0", poseidon.input = "x0"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "sqrt_difference/0", poseidon.sensitivity = "SumSens"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "sqrt_difference/0", poseidon.sensitivity = "SumGrad"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "sqrt_difference/0", poseidon.sensitivity = "SumAbsGrad"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "sqrt_difference/0", poseidon.sensitivity = "NonFinite"})
// CHECK:         %[[SUB:.*]] = stablehlo.subtract
// CHECK-NEXT:    %[[D:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<1024xf64>
// CHECK-NEXT:    %[[SEED:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1024xf64>
// CHECK-NEXT:    %[[G:.*]] = enzyme.autodiff @sqrt_difference.poseidon.perturbed(%arg0, %[[D]], %[[SEED]])
// CHECK-SAME:      activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>]
// CHECK-SAME:      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
// CHECK-NEXT:    %[[INF:.*]] = stablehlo.constant dense<0x7FF0000000000000> : tensor<f64>
// CHECK-NEXT:    %[[MIN:.*]] = stablehlo.reduce(%arg0 init: %[[INF]]) applies stablehlo.minimum across dimensions = [0] : (tensor<1024xf64>, tensor<f64>) -> tensor<f64>
// CHECK-NEXT:    %[[NINF:.*]] = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
// CHECK-NEXT:    %[[MAX:.*]] = stablehlo.reduce(%arg0 init: %[[NINF]]) applies stablehlo.maximum across dimensions = [0] : (tensor<1024xf64>, tensor<f64>) -> tensor<f64>
// Only the elements where both the adjoint and the output are finite count.
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<1024xf64>
// CHECK-NEXT:    %[[FINITE:.*]] = stablehlo.constant dense<0x7FF0000000000000> : tensor<1024xf64>
// CHECK-NEXT:    %[[ABSG:.*]] = stablehlo.abs %[[G]]
// CHECK-NEXT:    %[[GOK:.*]] = stablehlo.compare LT, %[[ABSG]], %[[FINITE]], FLOAT
// CHECK-NEXT:    %[[ABSV:.*]] = stablehlo.abs %[[SUB]]
// CHECK-NEXT:    %[[VOK:.*]] = stablehlo.compare LT, %[[ABSV]], %[[FINITE]], FLOAT
// CHECK-NEXT:    %[[OK:.*]] = stablehlo.and %[[GOK]], %[[VOK]]
// CHECK-NEXT:    %[[GV:.*]] = stablehlo.multiply %[[G]], %[[SUB]]
// CHECK-NEXT:    %[[ABSGV:.*]] = stablehlo.abs %[[GV]]
// CHECK-NEXT:    %[[SENS:.*]] = stablehlo.select %[[OK]], %[[ABSGV]], %[[ZERO]]
// CHECK-NEXT:    %[[ZERO0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[SUMSENS:.*]] = stablehlo.reduce(%[[SENS]] init: %[[ZERO0]]) applies stablehlo.add across dimensions = [0] : (tensor<1024xf64>, tensor<f64>) -> tensor<f64>
// CHECK-NEXT:    %[[GRAD:.*]] = stablehlo.select %[[OK]], %[[G]], %[[ZERO]]
// CHECK-NEXT:    stablehlo.constant
// CHECK-NEXT:    %[[SUMGRAD:.*]] = stablehlo.reduce(%[[GRAD]]
// CHECK-NEXT:    %[[ABSGRAD:.*]] = stablehlo.select %[[OK]], %[[ABSG]], %[[ZERO]]
// CHECK-NEXT:    stablehlo.constant
// CHECK-NEXT:    %[[SUMABSGRAD:.*]] = stablehlo.reduce(%[[ABSGRAD]]
// The other elements count where the adjoint is not 0.
// CHECK-NEXT:    %[[NZ:.*]] = stablehlo.compare NE, %[[G]], %[[ZERO]], FLOAT
// CHECK-NEXT:    %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1024xf64>
// CHECK-NEXT:    %[[INFLUENCED:.*]] = stablehlo.select %[[NZ]], %[[ONE]], %[[ZERO]]
// CHECK-NEXT:    %[[LEFTOUT:.*]] = stablehlo.select %[[OK]], %[[ZERO]], %[[INFLUENCED]]
// CHECK-NEXT:    stablehlo.constant
// CHECK-NEXT:    %[[NONFINITE:.*]] = stablehlo.reduce(%[[LEFTOUT]]
// CHECK-NEXT:    return %[[SUB]], %[[MIN]], %[[MAX]], %[[SUMSENS]], %[[SUMGRAD]], %[[SUMABSGRAD]], %[[NONFINITE]] :
func.func @sqrt_difference(%x: tensor<1024xf64>) -> tensor<1024xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<1024xf64>
  %0 = stablehlo.add %x, %one : tensor<1024xf64>
  %1 = stablehlo.sqrt %0 : tensor<1024xf64>
  %2 = stablehlo.sqrt %x : tensor<1024xf64>
  %3 = stablehlo.subtract %1, %2 : tensor<1024xf64>
  return %3 : tensor<1024xf64>
}

// All dimensions are reduced, in the tensor's own precision.
// CHECK-LABEL: func.func @one_minus_erf
// CHECK-SAME:    -> (tensor<2x3xf32>, tensor<f32> {poseidon.bound = "min", poseidon.core = "one_minus_erf/0", poseidon.input = "x0"}, tensor<f32> {poseidon.bound = "max", poseidon.core = "one_minus_erf/0", poseidon.input = "x0"}, tensor<f32> {poseidon.core = "one_minus_erf/0", poseidon.sensitivity = "SumSens"}, tensor<f32> {poseidon.core = "one_minus_erf/0", poseidon.sensitivity = "SumGrad"}, tensor<f32> {poseidon.core = "one_minus_erf/0", poseidon.sensitivity = "SumAbsGrad"}, tensor<f32> {poseidon.core = "one_minus_erf/0", poseidon.sensitivity = "NonFinite"})
// CHECK:         stablehlo.reduce(%arg0 init: %{{.*}}) applies stablehlo.minimum across dimensions = [0, 1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<f32>
// CHECK:         stablehlo.reduce(%arg0 init: %{{.*}}) applies stablehlo.maximum across dimensions = [0, 1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<f32>
// CHECK-COUNT-4: stablehlo.reduce(%{{.*}} init: %{{.*}}) applies stablehlo.add across dimensions = [0, 1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<f32>
func.func @one_minus_erf(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %one = stablehlo.constant dense<1.0> : tensor<2x3xf32>
  %0 = chlo.erf %x : tensor<2x3xf32> -> tensor<2x3xf32>
  %1 = stablehlo.subtract %one, %0 : tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}

// Two cores of very different sensitivity feed one result; a third combines
// them. Differentiated, the adjoint of core 0 is the seed, of core 1 the seed
// times 1e-12, and of core 2, the result itself, the seed.
// ADJOINT-LABEL: func.func @two_cores
// ADJOINT:         %[[SEED:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<f64>
// ADJOINT:         %[[G:.*]]:3 = call @diffetwo_cores.poseidon.perturbed(%arg0, %arg1, %{{.*}}, %{{.*}}, %{{.*}}, %[[SEED]])
// ADJOINT-LABEL: func.func private @diffetwo_cores.poseidon.perturbed
// ADJOINT-SAME:    %[[DSEED:[^:]*]]: tensor<f64>) -> (tensor<4xf64>, tensor<4xf64>, tensor<f64>)
// ADJOINT-DAG:     %[[EPS:.*]] = stablehlo.constant dense<9.9999999999999998E-13> : tensor<f64>
// ADJOINT-DAG:     %[[SCALED:.*]] = stablehlo.multiply %[[DSEED]], %[[EPS]]
// ADJOINT-DAG:     %[[G1:.*]] = stablehlo.broadcast_in_dim %[[SCALED]], dims = [] : (tensor<f64>) -> tensor<4xf64>
// ADJOINT-DAG:     %[[G0:.*]] = stablehlo.broadcast_in_dim %[[DSEED]], dims = [] : (tensor<f64>) -> tensor<4xf64>
// ADJOINT:         return %[[G0]], %[[G1]], %[[DSEED]]
func.func @two_cores(%x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<f64> {
  %one = stablehlo.constant dense<1.0> : tensor<4xf64>
  %eps = stablehlo.constant dense<1.0e-12> : tensor<f64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0 = stablehlo.add %x, %one : tensor<4xf64>
  %1 = stablehlo.sqrt %0 : tensor<4xf64>
  %2 = stablehlo.sqrt %x : tensor<4xf64>
  %3 = stablehlo.subtract %1, %2 : tensor<4xf64>
  %4 = stablehlo.cosine %y : tensor<4xf64>
  %5 = stablehlo.subtract %one, %4 : tensor<4xf64>
  %6 = stablehlo.multiply %y, %y : tensor<4xf64>
  %7 = stablehlo.divide %5, %6 : tensor<4xf64>
  %s0 = stablehlo.reduce(%3 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
  %s1 = stablehlo.reduce(%7 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
  %8 = stablehlo.multiply %eps, %s1 : tensor<f64>
  %9 = stablehlo.add %s0, %8 : tensor<f64>
  return %9 : tensor<f64>
}

// -----

// A core computed in a loop has no one value at the function's return.
func.func @loop(%x: tensor<4xf64>) -> tensor<4xf64> {
  %r = stablehlo.while(%iterArg = %x) : tensor<4xf64>
    cond {
      %c = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %0 = stablehlo.exponential %iterArg : tensor<4xf64>
      // expected-error@below {{poseidon-profile: loop/0 is not defined in the entry block of @loop}}
      %1 = stablehlo.sqrt %0 : tensor<4xf64>
      stablehlo.return %1 : tensor<4xf64>
    }
  return %r : tensor<4xf64>
}
