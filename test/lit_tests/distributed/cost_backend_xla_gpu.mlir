// REQUIRES: cost-backend-xla-gpu
// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-annotate-kernel-latency %s | FileCheck %s

// The xla_gpu backend prices a kernel whole, by what XLA's GPU passes make of
// it, and puts the price on the last op. Rates come from XLA's specs:
//   - a100_sxm_80: 2.03904e12 bytes/s; scalar f32 19.49 TFLOP/s; matrix f32
//     (TF32) 155.93 and bf16 311.87 TFLOP/s;
//   - h100_sxm: 3.35232e12 bytes/s; matrix f32 494.59 TFLOP/s.
// Every item pays fusion_launch, 1000 ns by default.

// Five elementwise ops on 1024x1024 f32 become one loop fusion, priced by
// XLA's model: it reads x once and writes the result once, 8388608 bytes or
// 4114 ns, plus the share of its compute the model doesn't overlap with
// memory (about 40 ns), plus one launch. The per-op roofline would charge
// every intermediate, about five times that.
// CHECK-LABEL: func.func @fused_elementwise_chain
// CHECK: stablehlo.multiply {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK: stablehlo.add {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK: stablehlo.multiply {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK: stablehlo.exponential {{.*}} {distributed.latency = 0.000000e+00 : f64}
// CHECK: stablehlo.subtract {{.*}} {distributed.latency = 5.15{{[0-9]*}}e+03 : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @fused_elementwise_chain(%x: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>):
    %0 = stablehlo.multiply %a, %a : tensor<1024x1024xf32>
    %1 = stablehlo.add %0, %a : tensor<1024x1024xf32>
    %2 = stablehlo.multiply %1, %1 : tensor<1024x1024xf32>
    %3 = stablehlo.exponential %2 : tensor<1024x1024xf32>
    %4 = stablehlo.subtract %3, %a : tensor<1024x1024xf32>
    distributed.DistributedYield (%4 : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}

// -----

// A 1024^3 f32 GEMM is compute-bound at the matrix units' f32 rate:
// 2.147e9 flops in 13772 ns, against 6171 ns for its 12582912 bytes.
// CHECK-LABEL: func.func @gemm_f32_a100
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 14771.68{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @gemm_f32_a100(%x: tensor<1024x1024xf32>, %w: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>, %w : tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>, %b: tensor<1024x1024xf32>):
    %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    distributed.DistributedYield (%d : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}

// -----

// The same GEMM on H100: 4342 ns of flops against 3753 ns of bytes, and a
// launch of 2 us set by fusion_launch.
// CHECK-LABEL: func.func @gemm_f32_h100_launch
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 6341.98{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "h100_sxm", fusion_launch = 2.0e-6}}
func.func @gemm_f32_h100_launch(%x: tensor<1024x1024xf32>, %w: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>, %w : tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>, %b: tensor<1024x1024xf32>):
    %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    distributed.DistributedYield (%d : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}

// -----

// A bf16 GEMM runs at the bf16 matrix rate, twice the f32 one: 6886 ns.
// CHECK-LABEL: func.func @gemm_bf16_a100
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 7885.84{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @gemm_bf16_a100(%x: tensor<1024x1024xbf16>, %w: tensor<1024x1024xbf16>) -> tensor<1024x1024xbf16> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xbf16>, %w : tensor<1024x1024xbf16>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xbf16>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xbf16>, %b: tensor<1024x1024xbf16>):
    %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<1024x1024xbf16>, tensor<1024x1024xbf16>) -> tensor<1024x1024xbf16>
    distributed.DistributedYield (%d : tensor<1024x1024xbf16>)
  }
  return %r : tensor<1024x1024xbf16>
}

// -----

// A complex GEMM counts 8 real flops per multiply-add, at the f32 matrix
// rate: 512^3 complex<f32> is 1.074e9 flops, 6886 ns.
// CHECK-LABEL: func.func @gemm_complex_a100
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 7885.84{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @gemm_complex_a100(%x: tensor<512x512xcomplex<f32>>, %w: tensor<512x512xcomplex<f32>>) -> tensor<512x512xcomplex<f32>> {
  %r = distributed.DistributedKernel (%x : tensor<512x512xcomplex<f32>>, %w : tensor<512x512xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<512x512xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<512x512xcomplex<f32>>, %b: tensor<512x512xcomplex<f32>>):
    %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<512x512xcomplex<f32>>, tensor<512x512xcomplex<f32>>) -> tensor<512x512xcomplex<f32>>
    distributed.DistributedYield (%d : tensor<512x512xcomplex<f32>>)
  }
  return %r : tensor<512x512xcomplex<f32>>
}

// -----

// An fft is outside XLA's model and takes the roofline with the in-house
// flop count: 5 * 65536 * log2(1024) flops is 168 ns at the scalar f32 rate,
// under its 1048576 bytes' 514 ns.
// CHECK-LABEL: func.func @fft_roofline
// CHECK: stablehlo.fft {{.*}} {distributed.latency = 1514.24{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @fft_roofline(%x: tensor<64x1024xcomplex<f32>>) -> tensor<64x1024xcomplex<f32>> {
  %r = distributed.DistributedKernel (%x : tensor<64x1024xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<64x1024xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<64x1024xcomplex<f32>>):
    %f = stablehlo.fft %a, type = FFT, length = [1024] : (tensor<64x1024xcomplex<f32>>) -> tensor<64x1024xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64x1024xcomplex<f32>>)
  }
  return %r : tensor<64x1024xcomplex<f32>>
}

// -----

// A sort is outside XLA's model too: 262144 * log2(256) compares, 108 ns,
// under its 2097152 bytes' 1028 ns.
// CHECK-LABEL: func.func @sort_roofline
// CHECK: "stablehlo.sort"
// CHECK: }) {distributed.latency = 2028.49{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @sort_roofline(%x: tensor<1024x256xf32>) -> tensor<1024x256xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x256xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x256xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x256xf32>):
    %s = "stablehlo.sort"(%a) <{dimension = 1 : i64, is_stable = false}> ({
    ^bb0(%l: tensor<f32>, %r: tensor<f32>):
      %c = stablehlo.compare LT, %l, %r : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) : (tensor<1024x256xf32>) -> tensor<1024x256xf32>
    distributed.DistributedYield (%s : tensor<1024x256xf32>)
  }
  return %r : tensor<1024x256xf32>
}

// -----

// An f32 GEMM at HIGHEST precision rules out TF32 and runs at the scalar f32
// rate: 2.147e9 flops in 110174 ns.
// CHECK-LABEL: func.func @gemm_f32_highest_precision
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 111173.47{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @gemm_f32_highest_precision(%x: tensor<1024x1024xf32>, %w: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>, %w : tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>, %b: tensor<1024x1024xf32>):
    %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    distributed.DistributedYield (%d : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}

// -----

// A HIGHEST f32 convolution becomes a cuDNN call that keeps its precision
// and runs at the scalar f32 rate: XLA's 2.366e9 flops (padded taps left
// out) in 121376 ns. XLA adds three transposes to cuDNN's layout (8228,
// 1229 and 8228 ns), and the four items pay a launch each.
// CHECK-LABEL: func.func @convolution_f32_highest
// CHECK: stablehlo.convolution{{.*}} distributed.latency = 143061.66{{[0-9]*}} : f64
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @convolution_f32_highest(%x: tensor<8x64x64x64xf32>, %w: tensor<3x3x64x64xf32>) -> tensor<8x64x64x64xf32> {
  %r = distributed.DistributedKernel (%x : tensor<8x64x64x64xf32>, %w : tensor<3x3x64x64xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], [], []] : unreduced_axes = []>]>
      -> (tensor<8x64x64x64xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [], [], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<8x64x64x64xf32>, %b: tensor<3x3x64x64xf32>):
    %c = stablehlo.convolution(%a, %b) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]} : (tensor<8x64x64x64xf32>, tensor<3x3x64x64xf32>) -> tensor<8x64x64x64xf32>
    distributed.DistributedYield (%c : tensor<8x64x64x64xf32>)
  }
  return %r : tensor<8x64x64x64xf32>
}

// -----

// The BF16_BF16_F32_X6 algorithm runs six bf16 passes on the matrix units:
// 2.147e9 flops at a sixth of the bf16 rate, 41315 ns. XLA splits the
// contraction in two and adds the reduce of the halves (6179 ns), and both
// items pay a launch.
// CHECK-LABEL: func.func @gemm_bf16_x6
// CHECK: stablehlo.dot_general{{.*}} {distributed.latency = 49494.05{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @gemm_bf16_x6(%x: tensor<1024x1024xf32>, %w: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>, %w : tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>, %b: tensor<1024x1024xf32>):
    %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 6, allow_imprecise_accumulation = false> : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    distributed.DistributedYield (%d : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}
// -----

// A triangular solve is outside XLA's model and takes the in-house count:
// 1024^3 flops, 55087 ns at the scalar f32 rate. XLA adds three transposes
// of 8388608 bytes, 4114 ns each, and every item pays a launch.
// CHECK-LABEL: func.func @triangular_solve_roofline
// CHECK: stablehlo.triangular_solve{{.*}} {distributed.latency = 71428.73{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @triangular_solve_roofline(%x: tensor<1024x1024xf32>, %w: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>, %w : tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>, %b: tensor<1024x1024xf32>):
    %t = "stablehlo.triangular_solve"(%a, %b) {left_side = true, lower = true, unit_diagonal = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    distributed.DistributedYield (%t : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}

// -----

// A long 1-D sort becomes a CUB custom call HloCostAnalysis has no counts
// for. It is charged its 8388608 bytes by shape, its workspace left out:
// 5394 ns at a100_sxm_40's 1.5552e12 bytes/s. Deviceless, XLA picks CUB only
// for specs it has CUB scratch sizes for, a100_sxm_40 among them.
// CHECK-LABEL: func.func @sort_library_call
// CHECK: "stablehlo.sort"
// CHECK: }) {distributed.latency = 6393.90{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_40"}}
func.func @sort_library_call(%x: tensor<1048576xf32>) -> tensor<1048576xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1048576xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1048576xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1048576xf32>):
    %s = "stablehlo.sort"(%a) <{dimension = 0 : i64, is_stable = false}> ({
    ^bb0(%l: tensor<f32>, %r: tensor<f32>):
      %c = stablehlo.compare LT, %l, %r : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) : (tensor<1048576xf32>) -> tensor<1048576xf32>
    distributed.DistributedYield (%s : tensor<1048576xf32>)
  }
  return %r : tensor<1048576xf32>
}

// -----

// A while loop of known trip count is its body ten times and its condition
// eleven: each trip runs an exponential fusion (4130 ns) and the counter's
// add, each check the compare, about 1 us each with their launches. XLA's
// copies of the loop's inputs add 6114 ns.
// CHECK-LABEL: func.func @while_known_trip_count
// CHECK: stablehlo.while{{.*}} attributes {distributed.latency = 78448.25 : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @while_known_trip_count(%x: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>):
    %zero = stablehlo.constant dense<0> : tensor<i64>
    %w:2 = stablehlo.while(%i = %zero, %acc = %a) : tensor<i64>, tensor<1024x1024xf32>
      cond {
      %limit = stablehlo.constant dense<10> : tensor<i64>
      %p = stablehlo.compare LT, %i, %limit : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i64>
      %n = stablehlo.add %i, %one : tensor<i64>
      %m = stablehlo.multiply %acc, %acc : tensor<1024x1024xf32>
      %e = stablehlo.exponential %m : tensor<1024x1024xf32>
      stablehlo.return %n, %e : tensor<i64>, tensor<1024x1024xf32>
    }
    distributed.DistributedYield (%w#1 : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}

// -----

// A while loop whose trip count XLA can't find is priced as one iteration,
// with a warning: 8135 ns for the trip and its two checks, and 6114 ns for
// the copies.
// CHECK-LABEL: func.func @while_unknown_trip_count
// CHECK: stablehlo.while{{.*}} attributes {distributed.latency = 1.424900e+04 : f64}
// expected-warning @+3 {{cost backend 'xla_gpu' priced 1 while loop(s) of unknown trip count as one iteration}}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @while_unknown_trip_count(%x: tensor<1024x1024xf32>, %limit: tensor<i64>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>, %limit : tensor<i64>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>, %l: tensor<i64>):
    %zero = stablehlo.constant dense<0> : tensor<i64>
    %w:2 = stablehlo.while(%i = %zero, %acc = %a) : tensor<i64>, tensor<1024x1024xf32>
      cond {
      %p = stablehlo.compare LT, %i, %l : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i64>
      %n = stablehlo.add %i, %one : tensor<i64>
      %m = stablehlo.multiply %acc, %acc : tensor<1024x1024xf32>
      %e = stablehlo.exponential %m : tensor<1024x1024xf32>
      stablehlo.return %n, %e : tensor<i64>, tensor<1024x1024xf32>
    }
    distributed.DistributedYield (%w#1 : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}

// -----

// A conditional is its costlier branch: the GEMM (14772 ns with its launch),
// not the negation (5122 ns). Branches as cheap as the negation alone XLA
// turns into a select.
// CHECK-LABEL: func.func @conditional_costliest_branch
// CHECK: "stablehlo.if"
// CHECK: }) {distributed.latency = 14771.68{{[0-9]*}} : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @conditional_costliest_branch(%x: tensor<1024x1024xf32>, %flag: tensor<i1>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>, %flag : tensor<i1>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>, %f: tensor<i1>):
    %c = "stablehlo.if"(%f) ({
      %e = stablehlo.dot_general %a, %a, contracting_dims = [1] x [0] : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
      stablehlo.return %e : tensor<1024x1024xf32>
    }, {
      %n = stablehlo.negate %a : tensor<1024x1024xf32>
      stablehlo.return %n : tensor<1024x1024xf32>
    }) : (tensor<i1>) -> tensor<1024x1024xf32>
    distributed.DistributedYield (%c : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}

// -----

// A spec the xla_gpu backend doesn't offer is diagnosed.
// expected-error @below {{xla_gpu cost backend argument 'gpu_spec' must name a known spec (a100_pcie_80, a100_sxm_40, a100_sxm_80, h100_pcie, h100_sxm), got "v100"}}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "v100"}}
func.func @negative_unknown_spec(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<4xf32>):
    %s = stablehlo.add %a, %a : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// The spec is required.
// expected-error @below {{xla_gpu cost backend needs the argument 'gpu_spec'}}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {fusion_launch = 0.0}}
func.func @negative_missing_spec(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<4xf32>):
    %s = stablehlo.add %a, %a : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// An argument the backend doesn't read is diagnosed.
// expected-error @below {{unknown xla_gpu cost backend argument 'flops' (known: gpu_spec, fusion_launch)}}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "h100_sxm", flops = 1.0e12}}
func.func @negative_unknown_argument(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<4xf32>):
    %s = stablehlo.add %a, %a : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A launch must be a number of seconds at least 0.
// expected-error @below {{xla_gpu cost backend argument 'fusion_launch' must be a number of seconds at least 0, got -1.000000e+00 : f64}}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "h100_sxm", fusion_launch = -1.0}}
func.func @negative_launch_below_zero(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<4xf32>):
    %s = stablehlo.add %a, %a : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}
