// RUN: enzymexlamlir-opt --distributed-drop-sharding-choice %s | FileCheck %s

// The drop pass takes the recorded choice off every op, including one inside
// the region of another, and the derive-operators flag off the module.
// CHECK-NOT: derive_operators
// CHECK: func.func @main
// CHECK-NOT: sharding_choice
module attributes {distributed.derive_operators} {
  func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
    %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[4], [8], [8]], labels = [0, 1], pieces = [[8, -1], [8, -1]], overlaps = []>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %1 = scf.execute_region -> tensor<4x8xcomplex<f32>> {
      %2 = stablehlo.fft %0, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[4], [8], [8]], labels = [0, 1], pieces = [[8, -1], [8, -1]], overlaps = []>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
      scf.yield %2 : tensor<4x8xcomplex<f32>>
    }
    return %1 : tensor<4x8xcomplex<f32>>
  }
}
