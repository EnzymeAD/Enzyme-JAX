// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-compute-cost %s -o /dev/null

// The in-house roofline counts real flops for complex element types
// (ComputeCost.h): contractions 4x, elementwise multiply 6, divide 11, other
// arithmetic 2, transcendentals 4x, reduce 2 per input element, fft
// unchanged. Only flops change; bytes are as for any op (complex<f32> is 8
// bytes per element).

// A complex dot_general is flop-bound at F = M = 100 per ns and takes 4x the
// f32 one's time:
//   f32:     flops = 2 * 32 * 16 = 1024, bytes = 224 * 4 = 896, time = 10.24
//   complex: flops = 4 * 1024 = 4096, bytes = 224 * 8 = 1792, time = 40.96
// A complex multiply of 8x4 is memory-bound there, so its 6x flops leave its
// time unchanged: flops = 6 * 32 = 192, bytes = 3 * 256 = 768, time = 7.68.
// expected-remark @below {{compute cost: total=58.88 over 1 kernels, 3 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @complex_dot_flop_bound(%a: tensor<8x16xf32>, %b: tensor<16x4xf32>, %ca: tensor<8x16xcomplex<f32>>, %cb: tensor<16x4xcomplex<f32>>) -> (tensor<8x4xf32>, tensor<8x4xcomplex<f32>>, tensor<8x4xcomplex<f32>>) {
    %r:3 = distributed.DistributedKernel (%a : tensor<8x16xf32>, %b : tensor<16x4xf32>, %ca : tensor<8x16xcomplex<f32>>, %cb : tensor<16x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<8x4xf32>, tensor<8x4xcomplex<f32>>, tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%x: tensor<8x16xf32>, %y: tensor<16x4xf32>, %cx: tensor<8x16xcomplex<f32>>, %cy: tensor<16x4xcomplex<f32>>):
      // expected-remark @below {{flops=1024 bytes=896 time=10.24}}
      %d = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x4xf32>) -> tensor<8x4xf32>
      // expected-remark @below {{flops=4096 bytes=1792 time=40.96}}
      %cd = stablehlo.dot_general %cx, %cy, contracting_dims = [1] x [0] : (tensor<8x16xcomplex<f32>>, tensor<16x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
      // expected-remark @below {{flops=192 bytes=768 time=7.68}}
      %m = stablehlo.multiply %cd, %cd : tensor<8x4xcomplex<f32>>
      distributed.DistributedYield (%d : tensor<8x4xf32>, %cd : tensor<8x4xcomplex<f32>>, %m : tensor<8x4xcomplex<f32>>)
    }
    return %r#0, %r#1, %r#2 : tensor<8x4xf32>, tensor<8x4xcomplex<f32>>, tensor<8x4xcomplex<f32>>
  }
}

// -----

// Under a small F (1 per ns, M = 100 per ns) every op below is flop-bound, so
// its time is its flop count. On complex<f32> 4-vectors:
//   multiply 6 * 4 = 24; divide 11 * 4 = 44; add 2 * 4 = 8;
//   exponential 4 * 4 = 16; reduce 2 * (4 + 1) = 10 (operand and init);
//   legacy dot 4x4 . 4 -> 4: 4 * 2 * 4 * 4 = 128;
//   convolution 1x4x2 * 3x2x1 -> 1x2x1: 4 * 2 * 2 * (6 / 1) = 96;
//   fft of 8: 5 * 8 * 3 = 120, as for any complex transform.
// An f32 multiply of 4 stays at 4 flops.
// expected-remark @below {{compute cost: total=450 over 1 kernels, 10 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e11}

  func.func @complex_elementwise_flop_bound(%a: tensor<4xcomplex<f32>>, %m: tensor<4x4xcomplex<f32>>, %image: tensor<1x4x2xcomplex<f32>>, %kernel: tensor<3x2x1xcomplex<f32>>, %v: tensor<8xcomplex<f32>>, %f: tensor<4xf32>) -> (tensor<4xcomplex<f32>>, tensor<complex<f32>>, tensor<4xcomplex<f32>>, tensor<1x2x1xcomplex<f32>>, tensor<8xcomplex<f32>>, tensor<4xf32>) {
    %r:6 = distributed.DistributedKernel (%a : tensor<4xcomplex<f32>>, %m : tensor<4x4xcomplex<f32>>, %image : tensor<1x4x2xcomplex<f32>>, %kernel : tensor<3x2x1xcomplex<f32>>, %v : tensor<8xcomplex<f32>>, %f : tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xcomplex<f32>>, tensor<complex<f32>>, tensor<4xcomplex<f32>>, tensor<1x2x1xcomplex<f32>>, tensor<8xcomplex<f32>>, tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    ^bb0(%x: tensor<4xcomplex<f32>>, %xm: tensor<4x4xcomplex<f32>>, %xi: tensor<1x4x2xcomplex<f32>>, %xk: tensor<3x2x1xcomplex<f32>>, %xv: tensor<8xcomplex<f32>>, %xf: tensor<4xf32>):
      // expected-remark @below {{flops=24 bytes=96 time=24}}
      %mul = stablehlo.multiply %x, %x : tensor<4xcomplex<f32>>
      // expected-remark @below {{flops=44 bytes=96 time=44}}
      %div = stablehlo.divide %mul, %x : tensor<4xcomplex<f32>>
      // expected-remark @below {{flops=8 bytes=96 time=8}}
      %add = stablehlo.add %div, %x : tensor<4xcomplex<f32>>
      // expected-remark @below {{flops=16 bytes=64 time=16}}
      %exp = stablehlo.exponential %add : tensor<4xcomplex<f32>>
      // expected-remark @below {{flops=0 bytes=0 time=0}}
      %zero = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
      // expected-remark @below {{flops=10 bytes=48 time=10}}
      %sum = stablehlo.reduce(%exp init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
      // expected-remark @below {{flops=128 bytes=192 time=128}}
      %dot = stablehlo.dot %xm, %x : (tensor<4x4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
      // expected-remark @below {{flops=96 bytes=128 time=96}}
      %conv = stablehlo.convolution(%xi, %xk)
          dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
          window = {stride = [1], pad = [[0, 0]], rhs_dilate = [1]}
          {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
          : (tensor<1x4x2xcomplex<f32>>, tensor<3x2x1xcomplex<f32>>) -> tensor<1x2x1xcomplex<f32>>
      // expected-remark @below {{flops=120 bytes=128 time=120}}
      %fft = stablehlo.fft %xv, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
      // expected-remark @below {{flops=4 bytes=48 time=4}}
      %fmul = stablehlo.multiply %xf, %xf : tensor<4xf32>
      distributed.DistributedYield (%add : tensor<4xcomplex<f32>>, %sum : tensor<complex<f32>>, %dot : tensor<4xcomplex<f32>>, %conv : tensor<1x2x1xcomplex<f32>>, %fft : tensor<8xcomplex<f32>>, %fmul : tensor<4xf32>)
    }
    return %r#0, %r#1, %r#2, %r#3, %r#4, %r#5 : tensor<4xcomplex<f32>>, tensor<complex<f32>>, tensor<4xcomplex<f32>>, tensor<1x2x1xcomplex<f32>>, tensor<8xcomplex<f32>>, tensor<4xf32>
  }
}
