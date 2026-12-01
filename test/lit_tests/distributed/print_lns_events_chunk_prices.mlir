// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=all chunk-query=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s

// The price of one chunk of each event along each digit it carries, with
// logical axis 1's major digit on mesh digit 0 in every case. A device does a
// flop or moves a byte per nanosecond, so the roofline prices are whole
// numbers. A kernel's `over-k` is its time over the digit's extent, checked
// against the cost query lowered at the chunk's placement; a collective is
// re-planned at the chunk's payload, beside its whole plan.

// chunk_prices_dft_unit: the 64-point fft unit of
// print_lns_events_classes.mlir. Its first dft term takes 1536 ns, 512 for
// each of its two transposes and 512 for the fft, so a chunk along axis 1's
// eight local elements is 192 ns and one along axis 2's bit 768 ns, as the
// term lowered at either chunk prices it.
// The twiddle after it takes 7036 ns, and its time over k is off both ways.
// Along axis 2's bit a chunk is dearer than half (3580): every chunk pays the
// scalar constants and coordinate decode again. Along the private digit u6 a
// chunk is cheaper than half (2140): the whole twiddle decodes u6's
// coordinate per element, which a chunk does once, as scalar arithmetic. The
// all-to-all after them, re-planned at half its payload along axis 2's bit,
// is still one all-to-all, of 128 bytes in place of 256.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 1 term 0 seconds 1536 {{.*}} carries [1@1x8 2@1x2]{{$}}
// CHECK-NEXT: event 1: kernel step 1 term 1 seconds 7036 {{.*}} carries [u6@s1x2 1@1x8 2@1x2]{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 1@1x8: kernel over-k 192 query 192 agrees{{$}}
// CHECK-NEXT: event 0 2@1x2: kernel over-k 768 query 768 agrees{{$}}
// CHECK-NEXT: event 1 u6@s1x2: kernel over-k 3518 query 2140 differs{{$}}
// CHECK: event 1 2@1x2: kernel over-k 3518 query 3580 differs{{$}}
// CHECK: event 2 2@1x2: collective chunk {{[0-9]+}} ns [all-to-all in 128 out 128 {{[0-9]+}} ns] whole {{[0-9]+}} ns [all-to-all in 256 out 256 {{[0-9]+}} ns]{{$}}
// The chords runs are planned at. Along u6 the query (2140) is below the
// twiddle's half (3518), so c_K is raised to c1 / K = 3518. Along axis 1's
// eight elements the query at K = 8 is 988, and c(k) = c1 + (988 - c1)
// (1 - 1/k) / (7/8) gives 3580 at k = 2 and 1852 at k = 4.
// CHECK-LABEL: remark: chunk chords
// CHECK: event 1 u6@s1x2: c1 7036 K 2 cK 3518 c(2) 3518{{$}}
// CHECK-NEXT: event 1 1@1x8: c1 7036 K 8 cK 988 c(2) 3580 c(4) 1852 c(8) 988{{$}}
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// chunk_prices_elementwise: an ordinary kernel adding and multiplying 4 x 8
// tensors, 384 ns at its 4 x 4 tile. Every op of it carries either local
// digit, so a chunk along either is exactly a quarter, 96 ns.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 0 seconds 384 {{.*}} carries [0@1x4 1@1x4]{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 0@1x4: kernel over-k 96 query 96 agrees{{$}}
// CHECK-NEXT: event 0 1@1x4: kernel over-k 96 query 96 agrees{{$}}
func.func @main(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  %1 = stablehlo.multiply %0, %b : tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}

// -----

// chunk_prices_reduce: a reduce over dimension 1 (logical axis 1, its major
// digit held) at a 4 x 4 tile, 84 ns: 64 bytes in, 16 out and the 4-byte
// init value. A chunk along axis 0 reads the whole init value, so it is 24 ns
// where 84 / 4 gives 21. The all-reduce after it, re-planned at a quarter of its
// payload, is one all-reduce of 4 bytes in place of 16.
// CHECK-LABEL: remark: events{{$}}
// CHECK: event 1: kernel step {{[0-9]+}} seconds 84 {{.*}} carries [0@1x4]{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 1 0@1x4: kernel over-k 21 query 24 differs{{$}}
// CHECK-NEXT: event 2 0@1x4: collective chunk {{[0-9]+}} ns [all-reduce in 4 out 4 {{[0-9]+}} ns] whole {{[0-9]+}} ns [all-reduce in 16 out 16 {{[0-9]+}} ns]{{$}}
// Its chord runs through c1 = 84 and the query at K = 4: c(2) = 84 + (24 -
// 84) (1/2) / (3/4) = 44, and c(K) is the query, 24.
// CHECK-LABEL: remark: chunk chords
// CHECK-NEXT: event 1 0@1x4: c1 84 K 4 cK 24 c(2) 44 c(4) 24{{$}}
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
// CHECK-NEXT: event 0 0@1x4: collective chunk {{[0-9]+}} ns [all-gather in 16 out 32 {{[0-9]+}} ns] whole {{[0-9]+}} ns [all-gather in 64 out 128 {{[0-9]+}} ns]{{$}}
func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = "stablehlo.sort"(%a) ({
  ^bb0(%x: tensor<f32>, %y: tensor<f32>):
    %less = stablehlo.compare LT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %less : tensor<i1>
  }) {dimension = 1 : i64, is_stable = false} : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
