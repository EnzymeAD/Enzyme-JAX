// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function="derive-operators report-breaks" %s -o /dev/null 2>&1 | FileCheck %s

// The axis analysis prices a break against the primes of the PhysicalMesh's
// axis extents. A derived 6-point fft keeps one of its digits (2 or 3) local,
// and its free argument breaks from it on that digit; the cheaper break wins.

// On a mesh of primes {2}, a digit of 3 can never be sharded, so gathering it
// costs nothing and the fft keeps the 3 local.
// CHECK: Break report: @main
// CHECK-NEXT: break reason=local func=@main from=arg#0 to=stablehlo.fft(0) {{.*}} from-digits=3 to-digits=3L
// CHECK-NEXT: End break report: 1 breaks
module @mesh_of_two {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%x: tensor<8x6xcomplex<f32>>) -> tensor<8x6xcomplex<f32>> {
    %a = stablehlo.fft %x, type = FFT, length = [6] : (tensor<8x6xcomplex<f32>>) -> tensor<8x6xcomplex<f32>>
    return %a : tensor<8x6xcomplex<f32>>
  }
}

// -----

// With axes of 2 and 3, gathering the 3 moves 2/3 of the tensor and gathering
// the 2 only 1/2, so the fft keeps the 2 local.
// CHECK: Break report: @main
// CHECK-NEXT: break reason=local func=@main from=arg#0 to=stablehlo.fft(0) {{.*}} from-digits=2 to-digits=2L
// CHECK-NEXT: End break report: 1 breaks
module @mesh_of_two_and_three {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]
  func.func @main(%x: tensor<8x6xcomplex<f32>>) -> tensor<8x6xcomplex<f32>> {
    %a = stablehlo.fft %x, type = FFT, length = [6] : (tensor<8x6xcomplex<f32>>) -> tensor<8x6xcomplex<f32>>
    return %a : tensor<8x6xcomplex<f32>>
  }
}

// -----

// A single axis of 6 has the primes 2 and 3 too.
// CHECK: Break report: @main
// CHECK-NEXT: break reason=local func=@main from=arg#0 to=stablehlo.fft(0) {{.*}} from-digits=2 to-digits=2L
// CHECK-NEXT: End break report: 1 breaks
module @mesh_of_six {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<6, 1>]
  func.func @main(%x: tensor<8x6xcomplex<f32>>) -> tensor<8x6xcomplex<f32>> {
    %a = stablehlo.fft %x, type = FFT, length = [6] : (tensor<8x6xcomplex<f32>>) -> tensor<8x6xcomplex<f32>>
    return %a : tensor<8x6xcomplex<f32>>
  }
}
