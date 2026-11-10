// RUN: enzymexlamlir-opt --verify-diagnostics --distributed-print-compute-cost %s -o /dev/null

// distributed-print-compute-cost prices stablehlo.fft by its transform sizes
// (ComputeCost.cpp): a transform along an axis of size n over a tensor of E
// elements is E / n transforms of 5 n log2(n) flops, so a complex fft costs
// 5 * E * sum(log2 n over fft_length). RFFT and IRFFT cost half that, with E
// the real tensor's element count (the RFFT input, the IRFFT result). Bytes
// are operand plus result bytes; complex<f32> is 8 bytes.
// The mesh's device_flops = device_mem_bandwidth = 1.0e11 give F = M = 100
// per ns (see compute_cost_roofline.mlir), so time = max(flops/100, bytes/100).
//
//   fft 1-D complex<f32> 1024: flops = 5 * 1024 * 10 = 51200,
//     bytes = 8192 + 8192 = 16384, time = max(512, 163.84) = 512
//   fft 2-D complex<f32> 64x64, fft_length [64, 64]:
//     flops = 5 * 4096 * (6 + 6) = 245760, bytes = 32768 * 2 = 65536,
//     time = 2457.6
//   batched fft 4x256 complex<f32>, fft_length [256]: only the last axis
//     transforms: flops = 5 * 1024 * 8 = 40960, bytes = 8192 * 2 = 16384,
//     time = 409.6
//   rfft f32 1024 -> complex<f32> 513: flops = 2.5 * 1024 * 10 = 25600,
//     bytes = 4096 + 4104 = 8200, time = 256
//   irfft complex<f32> 513 -> f32 1024: same flops and bytes as the rfft
//
// Total = 512 + 2457.6 + 409.6 + 256 + 256 = 3891.2 over 5 ops.

// expected-remark @below {{compute cost: total=3891.2 over 1 kernels, 5 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @main(%a: tensor<1024xcomplex<f32>>, %b: tensor<64x64xcomplex<f32>>, %c: tensor<4x256xcomplex<f32>>, %r: tensor<1024xf32>, %h: tensor<513xcomplex<f32>>) -> (tensor<1024xcomplex<f32>>, tensor<64x64xcomplex<f32>>, tensor<4x256xcomplex<f32>>, tensor<513xcomplex<f32>>, tensor<1024xf32>) {
    %o:5 = distributed.DistributedKernel (%a : tensor<1024xcomplex<f32>>, %b : tensor<64x64xcomplex<f32>>, %c : tensor<4x256xcomplex<f32>>, %r : tensor<1024xf32>, %h : tensor<513xcomplex<f32>>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1024xcomplex<f32>>, tensor<64x64xcomplex<f32>>, tensor<4x256xcomplex<f32>>, tensor<513xcomplex<f32>>, tensor<1024xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    ^bb0(%xa: tensor<1024xcomplex<f32>>, %xb: tensor<64x64xcomplex<f32>>, %xc: tensor<4x256xcomplex<f32>>, %xr: tensor<1024xf32>, %xh: tensor<513xcomplex<f32>>):
      // expected-remark @below {{flops=51200 bytes=16384 time=512}}
      %fa = stablehlo.fft %xa, type = FFT, length = [1024] : (tensor<1024xcomplex<f32>>) -> tensor<1024xcomplex<f32>>
      // expected-remark @below {{flops=245760 bytes=65536 time=2457.6}}
      %fb = stablehlo.fft %xb, type = FFT, length = [64, 64] : (tensor<64x64xcomplex<f32>>) -> tensor<64x64xcomplex<f32>>
      // expected-remark @below {{flops=40960 bytes=16384 time=409.6}}
      %fc = stablehlo.fft %xc, type = FFT, length = [256] : (tensor<4x256xcomplex<f32>>) -> tensor<4x256xcomplex<f32>>
      // expected-remark @below {{flops=25600 bytes=8200 time=256}}
      %fr = stablehlo.fft %xr, type = RFFT, length = [1024] : (tensor<1024xf32>) -> tensor<513xcomplex<f32>>
      // expected-remark @below {{flops=25600 bytes=8200 time=256}}
      %fh = stablehlo.fft %xh, type = IRFFT, length = [1024] : (tensor<513xcomplex<f32>>) -> tensor<1024xf32>
      distributed.DistributedYield (%fa : tensor<1024xcomplex<f32>>, %fb : tensor<64x64xcomplex<f32>>, %fc : tensor<4x256xcomplex<f32>>, %fr : tensor<513xcomplex<f32>>, %fh : tensor<1024xf32>)
    }
    return %o#0, %o#1, %o#2, %o#3, %o#4 : tensor<1024xcomplex<f32>>, tensor<64x64xcomplex<f32>>, tensor<4x256xcomplex<f32>>, tensor<513xcomplex<f32>>, tensor<1024xf32>
  }
}
