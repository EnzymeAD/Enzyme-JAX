// RUN: enzymexlamlir-opt %s --split-input-file --raise-affine-to-stablehlo | FileCheck %s --check-prefix=RAISE
// RUN: enzymexlamlir-opt %s --split-input-file --raise-affine-to-stablehlo --canonicalize --arith-raise --enzyme-hlo-opt=max_constant_expansion=0 | FileCheck %s

module {
  func.func @sincos_parallel(%in: memref<16xf64>, %out_s: memref<16xf64>, %out_c: memref<16xf64>) {
    affine.parallel (%i) = (0) to (16) {
      %x = affine.load %in[%i] : memref<16xf64>
      %s, %c = math.sincos %x : f64
      affine.store %s, %out_s[%i] : memref<16xf64>
      affine.store %c, %out_c[%i] : memref<16xf64>
    }
    return
  }
}

// RAISE-LABEL: func.func private @sincos_parallel_raised(%arg0: tensor<16xf64>, %arg1: tensor<16xf64>, %arg2: tensor<16xf64>) -> (tensor<16xf64>, tensor<16xf64>, tensor<16xf64>)
// RAISE: %[[S:.+]], %[[C:.+]] = math.sincos %arg0 : tensor<16xf64>
// RAISE: stablehlo.dynamic_update_slice %arg1, %[[S]]
// RAISE: stablehlo.dynamic_update_slice %arg2, %[[C]]

// CHECK-LABEL: func.func private @sincos_parallel_raised(%arg0: tensor<16xf64>, %arg1: tensor<16xf64>, %arg2: tensor<16xf64>) -> (tensor<16xf64>, tensor<16xf64>, tensor<16xf64>)
// CHECK-NEXT:    %[[S:.+]] = stablehlo.sine %arg0 : tensor<16xf64>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.cosine %arg0 : tensor<16xf64>
// CHECK-NEXT:    return %arg0, %[[S]], %[[C]] : tensor<16xf64>, tensor<16xf64>, tensor<16xf64>
// CHECK-NEXT:  }

// -----

module {
  func.func @sincos_fastmath(%in: memref<8xf32>, %out_s: memref<8xf32>, %out_c: memref<8xf32>) {
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %in[%i] : memref<8xf32>
      %s, %c = math.sincos %x fastmath<afn> : f32
      affine.store %s, %out_s[%i] : memref<8xf32>
      affine.store %c, %out_c[%i] : memref<8xf32>
    }
    return
  }
}

// RAISE-LABEL: func.func private @sincos_fastmath_raised(%arg0: tensor<8xf32>, %arg1: tensor<8xf32>, %arg2: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>)
// RAISE: %[[S:.+]], %[[C:.+]] = math.sincos %arg0 fastmath<afn> : tensor<8xf32>
// RAISE: stablehlo.dynamic_update_slice %arg1, %[[S]]
// RAISE: stablehlo.dynamic_update_slice %arg2, %[[C]]

// CHECK-LABEL: func.func private @sincos_fastmath_raised(%arg0: tensor<8xf32>, %arg1: tensor<8xf32>, %arg2: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>)
// CHECK-NEXT:    %[[S:.+]] = stablehlo.sine %arg0 : tensor<8xf32>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.cosine %arg0 : tensor<8xf32>
// CHECK-NEXT:    return %arg0, %[[S]], %[[C]] : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>
// CHECK-NEXT:  }

// -----

module {
  func.func @sincos_if(%in: memref<4xf64>, %out_s: memref<4xf64>, %out_c: memref<4xf64>) {
    affine.parallel (%i) = (0) to (4) {
      %x = affine.load %in[%i] : memref<4xf64>
      %zero = arith.constant 0.0 : f64
      %one = arith.constant 1.0 : f64
      %cond = arith.cmpf ogt, %x, %zero : f64
      %s, %c = scf.if %cond -> (f64, f64) {
        %sv, %cv = math.sincos %x : f64
        scf.yield %sv, %cv : f64, f64
      } else {
        scf.yield %zero, %one : f64, f64
      }
      affine.store %s, %out_s[%i] : memref<4xf64>
      affine.store %c, %out_c[%i] : memref<4xf64>
    }
    return
  }
}

// RAISE-LABEL: func.func private @sincos_if_raised(%arg0: tensor<4xf64>, %arg1: tensor<4xf64>, %arg2: tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>)
// RAISE: %[[S:.+]], %[[C:.+]] = math.sincos %arg0 : tensor<4xf64>

// CHECK-LABEL: func.func private @sincos_if_raised(%arg0: tensor<4xf64>, %arg1: tensor<4xf64>, %arg2: tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>)
// CHECK-NEXT:    %[[ONE:.+]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[CMP:.+]] = stablehlo.compare GT, %arg0, %[[ZERO]], FLOAT
// CHECK-NEXT:    %[[S:.+]] = stablehlo.sine %arg0 : tensor<4xf64>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.cosine %arg0 : tensor<4xf64>
// CHECK-NEXT:    %[[SEL_S:.+]] = stablehlo.select %[[CMP]], %[[S]], %[[ZERO]] : tensor<4xi1>, tensor<4xf64>
// CHECK-NEXT:    %[[SEL_C:.+]] = stablehlo.select %[[CMP]], %[[C]], %[[ONE]] : tensor<4xi1>, tensor<4xf64>
// CHECK-NEXT:    return %arg0, %[[SEL_S]], %[[SEL_C]] : tensor<4xf64>, tensor<4xf64>, tensor<4xf64>
// CHECK-NEXT:  }

// -----

module {
  func.func @sincos_invariant(%in: memref<f64>, %out_s: memref<4xf64>, %out_c: memref<4xf64>) {
    %x = affine.load %in[] : memref<f64>
    %s, %c = math.sincos %x : f64
    affine.parallel (%i) = (0) to (4) {
      affine.store %s, %out_s[%i] : memref<4xf64>
      affine.store %c, %out_c[%i] : memref<4xf64>
    }
    return
  }
}

// RAISE-LABEL: func.func private @sincos_invariant_raised(%arg0: tensor<f64>, %arg1: tensor<4xf64>, %arg2: tensor<4xf64>) -> (tensor<f64>, tensor<4xf64>, tensor<4xf64>)
// RAISE-NEXT:    %[[S:.+]], %[[C:.+]] = math.sincos %arg0 : tensor<f64>

// CHECK-LABEL: func.func private @sincos_invariant_raised(%arg0: tensor<f64>, %arg1: tensor<4xf64>, %arg2: tensor<4xf64>) -> (tensor<f64>, tensor<4xf64>, tensor<4xf64>)
// CHECK-NEXT:    %[[S:.+]] = stablehlo.sine %arg0 : tensor<f64>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.cosine %arg0 : tensor<f64>
// CHECK-NEXT:    %[[BS:.+]] = stablehlo.broadcast_in_dim %[[S]], dims = [] : (tensor<f64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[BC:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [] : (tensor<f64>) -> tensor<4xf64>
// CHECK-NEXT:    return %arg0, %[[BS]], %[[BC]] : tensor<f64>, tensor<4xf64>, tensor<4xf64>
// CHECK-NEXT:  }

// -----

module {
  func.func @sincos_for_reduction(%in: memref<4xf64>, %out: memref<f64>) {
    %init = arith.constant 0.0 : f64
    %acc = affine.for %i = 0 to 4 iter_args(%a = %init) -> (f64) {
      %x = affine.load %in[%i] : memref<4xf64>
      %s, %c = math.sincos %x : f64
      %sum = arith.addf %s, %c : f64
      %next = arith.addf %a, %sum : f64
      affine.yield %next : f64
    }
    affine.store %acc, %out[] : memref<f64>
    return
  }
}

// RAISE-LABEL: func.func private @sincos_for_reduction_raised(%arg0: tensor<4xf64>, %arg1: tensor<f64>) -> (tensor<4xf64>, tensor<f64>)
// RAISE: %[[S:.+]], %[[C:.+]] = math.sincos %arg0 : tensor<4xf64>

// CHECK-LABEL: func.func private @sincos_for_reduction_raised(%arg0: tensor<4xf64>, %arg1: tensor<f64>) -> (tensor<4xf64>, tensor<f64>)
// CHECK-NEXT:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.+]] = stablehlo.sine %arg0 : tensor<4xf64>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.cosine %arg0 : tensor<4xf64>
// CHECK-NEXT:    %[[ADD:.+]] = stablehlo.add %[[S]], %[[C]] : tensor<4xf64>
// CHECK-NEXT:    %[[RED:.+]] = stablehlo.reduce(%[[ADD]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
// CHECK-NEXT:    return %arg0, %[[RED]] : tensor<4xf64>, tensor<f64>
// CHECK-NEXT:  }
