// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=all unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s

// The price of one chunk of each event along each digit it carries, at the
// largest count K of 2, 4 and 8 that divides the digit's extent, with logical
// axis 1's major digit on mesh digit 0 in every case. A device does a flop or
// moves a byte per nanosecond, so the roofline prices are whole numbers. A
// kernel's chunk is the cost query lowered at the chunk's placement; a
// collective is re-planned at the chunk's payload, beside its whole plan.
// The chords run through c1 and the query cK as queried, with the width
// K cK / c1 - 1.

// chunk_prices_dft_unit: the 64-point fft unit of
// print_lns_events_classes.mlir. Its first dft term reads axis 1's eight
// local elements as 1@1 on the unit's input and writes them as the plan's
// digit s1.d2, which the twiddle after it reads. Each term's chunk is its
// kernel, glue included, on the chunk mesh: the dft's along s1.d2 is an
// eighth of its 1536. The twiddle's exponent multiplies s1.d6's coordinate by
// another digit's; held on the chunk axis, s1.d6 is a scalar, so the index
// decode and the exponent shrink to scalar work and the chunk costs 2140,
// below half the whole's 7036: the width is negative. The all-to-all after
// them, re-planned along axis 2's bit (s1.d3), is still one all-to-all, of 128
// bytes in place of 256.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 1 term 0 seconds 1536 {{.*}} carries [1@1>s1.d2x8 2@1>s1.d3x2]{{$}}
// CHECK-NEXT: event 1: kernel step 1 term 1 seconds 7036 {{.*}} carries [s1.d6x2 s1.d2x8 s1.d3x2]{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 1@1>s1.d2x8: kernel K 8 query 192{{$}}
// CHECK: event 1 s1.d6x2: kernel K 2 query 2140{{$}}
// CHECK: event 2 s1.d3x2: collective K 2 chunk {{[0-9]+}} ns [all-to-all in 128 out 128 {{[0-9]+}} ns] whole {{[0-9]+}} ns [all-to-all in 256 out 256 {{[0-9]+}} ns]{{$}}
// CHECK-LABEL: remark: chunk chords
// CHECK-NEXT: event 0 1@1>s1.d2x8: c1 1536 K 8 cK 192 w 0 c(2) 768 c(4) 384 c(8) 192{{$}}
// CHECK: event 1 s1.d6x2: c1 7036 K 2 cK 2140 w -0.3917 c(2) 2140{{$}}
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// chunk_prices_elementwise: an ordinary kernel adding and multiplying 4 x 8
// tensors, 384 ns at its 4 x 4 tile. Every op of it carries either local
// digit, so a chunk along either is exactly a quarter, 96 ns, the chord is
// straight, and c(K) is the query itself.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 0 seconds 384 {{.*}} carries [0@1x4 1@1x4]{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 0@1x4: kernel K 4 query 96{{$}}
// CHECK-NEXT: event 0 1@1x4: kernel K 4 query 96{{$}}
// CHECK-LABEL: remark: chunk chords
// CHECK-NEXT: event 0 0@1x4: c1 384 K 4 cK 96 w 0 c(2) 192 c(4) 96{{$}}
func.func @main(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  %1 = stablehlo.multiply %0, %b : tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}

// -----

// chunk_prices_reduce: a reduce over dimension 1 (logical axis 1, its major
// digit held) at a 4 x 4 tile, 84 ns: 64 bytes in, 16 out and the 4-byte
// init value. A chunk along axis 0 reads the whole init value, so it is 24 ns,
// above a quarter (21), and the width is 4 * 24 / 84 - 1 = 0.142857. The
// all-reduce after it, re-planned at a quarter of its payload, is one
// all-reduce of 4 bytes in place of 16.
// CHECK-LABEL: remark: events{{$}}
// CHECK: event 1: kernel step {{[0-9]+}} seconds 84 {{.*}} carries [0@1x4]{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 1 0@1x4: kernel K 4 query 24{{$}}
// CHECK-NEXT: event 2 0@1x4: collective K 4 chunk {{[0-9]+}} ns [all-reduce in 4 out 4 {{[0-9]+}} ns] whole {{[0-9]+}} ns [all-reduce in 16 out 16 {{[0-9]+}} ns]{{$}}
// Its chord runs through c1 = 84 and the query at K = 4: c(2) = 84 + (24 -
// 84) (1/2) / (3/4) = 44, and c(K) is the query, 24.
// CHECK-LABEL: remark: chunk chords
// CHECK-NEXT: event 1 0@1x4: c1 84 K 4 cK 24 w 0.142857 c(2) 44 c(4) 24{{$}}
func.func @main(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %0 = stablehlo.reduce(%a init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// chunk_prices_sort: the edge into a sort along dimension 1 all-gathers axis
// 1's held digit and leaves axis 0 local. Re-planned at a quarter of its
// payload along axis 0, it gathers 16 bytes into 32 in place of 64 into 128.
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 0@1x4: collective K 4 chunk {{[0-9]+}} ns [all-gather in 16 out 32 {{[0-9]+}} ns] whole {{[0-9]+}} ns [all-gather in 64 out 128 {{[0-9]+}} ns]{{$}}
func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = "stablehlo.sort"(%a) ({
  ^bb0(%x: tensor<f32>, %y: tensor<f32>):
    %less = stablehlo.compare LT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %less : tensor<i1>
  }) {dimension = 1 : i64, is_stable = false} : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
