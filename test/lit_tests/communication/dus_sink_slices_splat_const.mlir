// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// A weight that is 0.5 in the first column of a dimension sharded over two
// devices and -0.125 in the others, the way the main pipeline writes a
// constant that differs between the pieces of a dimension: a pad of a splat.
// The window [0, 1) is not on the shard boundary (8), and XLA's partitioner
// pads a constant like any other operand, exchanging its halo. Every device
// can build the weight from an iota instead: the pad becomes a select of the
// two values on the mask of the window, whatever the size of the window.
sdy.mesh @mesh = <["y"=2]>
func.func @pad_of_splat(%x: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) -> tensor<4x16xf32> {
  %half = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<5.000000e-01> : tensor<4x1xf32>
  %c = stablehlo.constant dense<-1.250000e-01> : tensor<f32>
  %w = stablehlo.pad %half, %c, low = [0, 0], high = [0, 15], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<4x1xf32>, tensor<f32>) -> tensor<4x16xf32>
  %r = stablehlo.multiply %w, %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x16xf32>
  return %r : tensor<4x16xf32>
}

// CHECK-LABEL: func.func @pad_of_splat
// CHECK-DAG: %[[FILL:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<-1.250000e-01> : tensor<4x16xf32>
// CHECK-DAG: %[[HALF:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<5.000000e-01> : tensor<4x16xf32>
// CHECK-DAG: %[[LO:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<0> : tensor<4x16xi32>
// CHECK-DAG: %[[HI:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<1> : tensor<4x16xi32>
// CHECK: %[[IOTA:.+]] = stablehlo.iota dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x16xi32>
// CHECK-NEXT: %[[GE:.+]] = stablehlo.compare GE, %[[IOTA]], %[[LO]]
// CHECK-NEXT: %[[LT:.+]] = stablehlo.compare LT, %[[IOTA]], %[[HI]]
// CHECK-NEXT: %[[IN:.+]] = stablehlo.and %[[GE]], %[[LT]]
// CHECK-NEXT: %[[W:.+]] = stablehlo.select %[[IN]], %[[HALF]], %[[FILL]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x16xi1>, tensor<4x16xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.multiply %[[W]], %arg0
// CHECK-NEXT: return %[[R]]
// CHECK-NOT: stablehlo.pad

// -----

// The same in one dimension, the splat at the far end of it: the window is
// [15, 16).
sdy.mesh @mesh = <["y"=2]>
func.func @pad_of_splat_at_the_end(%x: tensor<16xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) -> tensor<16xf64> {
  %zero = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<0.000000e+00> : tensor<1xf64>
  %c = stablehlo.constant dense<2.000000e+00> : tensor<f64>
  %w = stablehlo.pad %zero, %c, low = [15], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<1xf64>, tensor<f64>) -> tensor<16xf64>
  %r = stablehlo.add %w, %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<16xf64>
  return %r : tensor<16xf64>
}

// CHECK-LABEL: func.func @pad_of_splat_at_the_end
// CHECK-DAG: %[[FILL:.+]] = stablehlo.constant {{.*}}dense<2.000000e+00> : tensor<16xf64>
// CHECK-DAG: %[[ZERO:.+]] = stablehlo.constant {{.*}}dense<0.000000e+00> : tensor<16xf64>
// CHECK-DAG: %[[LO:.+]] = stablehlo.constant {{.*}}dense<15> : tensor<16xi32>
// CHECK-DAG: %[[HI:.+]] = stablehlo.constant {{.*}}dense<16> : tensor<16xi32>
// CHECK: %[[IOTA:.+]] = stablehlo.iota dim = 0
// CHECK-NEXT: %[[GE:.+]] = stablehlo.compare GE, %[[IOTA]], %[[LO]]
// CHECK-NEXT: %[[LT:.+]] = stablehlo.compare LT, %[[IOTA]], %[[HI]]
// CHECK-NEXT: %[[IN:.+]] = stablehlo.and %[[GE]], %[[LT]]
// CHECK-NEXT: %[[W:.+]] = stablehlo.select %[[IN]], %[[ZERO]], %[[FILL]]
// CHECK-NEXT: %[[R:.+]] = stablehlo.add %[[W]], %arg0
// CHECK-NEXT: return %[[R]]
// CHECK-NOT: stablehlo.pad

// -----

// A splat padded along an unsharded dimension as well: the select replaces
// the padding along the sharded dimension only, and a pad along the unsharded
// one, which every device does on its own, is left around it.
sdy.mesh @mesh = <["y"=2]>
func.func @pad_of_splat_unsharded_dim_too(%x: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) -> tensor<4x16xf32> {
  %half = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<5.000000e-01> : tensor<3x1xf32>
  %c = stablehlo.constant dense<-1.250000e-01> : tensor<f32>
  %w = stablehlo.pad %half, %c, low = [1, 2], high = [0, 13], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<3x1xf32>, tensor<f32>) -> tensor<4x16xf32>
  %r = stablehlo.multiply %w, %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x16xf32>
  return %r : tensor<4x16xf32>
}

// CHECK-LABEL: func.func @pad_of_splat_unsharded_dim_too
// CHECK-DAG: %[[FILL:.+]] = stablehlo.constant {{.*}}dense<-1.250000e-01> : tensor<3x16xf32>
// CHECK-DAG: %[[HALF:.+]] = stablehlo.constant {{.*}}dense<5.000000e-01> : tensor<3x16xf32>
// CHECK-DAG: %[[LO:.+]] = stablehlo.constant {{.*}}dense<2> : tensor<3x16xi32>
// CHECK-DAG: %[[HI:.+]] = stablehlo.constant {{.*}}dense<3> : tensor<3x16xi32>
// CHECK-DAG: %[[C:.+]] = stablehlo.constant dense<-1.250000e-01> : tensor<f32>
// CHECK: %[[IOTA:.+]] = stablehlo.iota dim = 1 {{.*}}: tensor<3x16xi32>
// CHECK-NEXT: %[[GE:.+]] = stablehlo.compare GE, %[[IOTA]], %[[LO]]
// CHECK-NEXT: %[[LT:.+]] = stablehlo.compare LT, %[[IOTA]], %[[HI]]
// CHECK-NEXT: %[[IN:.+]] = stablehlo.and %[[GE]], %[[LT]]
// CHECK-NEXT: %[[S:.+]] = stablehlo.select %[[IN]], %[[HALF]], %[[FILL]] {{.*}}: tensor<3x16xi1>, tensor<3x16xf32>
// CHECK-NEXT: %[[W:.+]] = stablehlo.pad %[[S]], %[[C]], low = [1, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<3x16xf32>, tensor<f32>) -> tensor<4x16xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.multiply %[[W]], %arg0
// CHECK-NEXT: return %[[R]]

// -----

// A splat padded along an unsharded dimension alone moves no data: the pad
// stays.
sdy.mesh @mesh = <["y"=2]>
func.func @pad_of_splat_unsharded_dim_only(%x: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) -> tensor<4x16xf32> {
  %half = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<5.000000e-01> : tensor<1x16xf32>
  %c = stablehlo.constant dense<-1.250000e-01> : tensor<f32>
  %w = stablehlo.pad %half, %c, low = [0, 0], high = [3, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<1x16xf32>, tensor<f32>) -> tensor<4x16xf32>
  %r = stablehlo.multiply %w, %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x16xf32>
  return %r : tensor<4x16xf32>
}

// CHECK-LABEL: func.func @pad_of_splat_unsharded_dim_only
// CHECK: %[[W:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 0], high = [3, 0], interior = [0, 0]
// CHECK-NEXT: %[[R:.+]] = stablehlo.multiply %[[W]], %arg0
// CHECK-NEXT: return %[[R]]
// CHECK-NOT: stablehlo.select
