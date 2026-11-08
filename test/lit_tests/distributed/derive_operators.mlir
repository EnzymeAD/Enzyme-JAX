// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function=dump-operation-axes %s 2>&1 >/dev/null | FileCheck %s --check-prefixes=BOTH,OFF
// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function="dump-operation-axes derive-operators" %s 2>&1 >/dev/null | FileCheck %s --check-prefixes=BOTH,ON

// With derive-operators, an operator of a kind that has rewrite rules (a dft)
// takes its axes from its derivation frontier instead of its base case. The
// dumps list, per operator axis, its logical axes; `(unshardable)` marks the
// device-local ones. The dump has no per-function labels, so each case is
// anchored on its operator's types.

// An 8-point fft: without the option, a dft's axes are device-local. Derived,
// its input is cut into digits of 2, 2 and 2 and its output into 2 and 4, each with one
// local digit and the rest shardable. The argument's digits are free, so no
// string dominates them (each has a local digit) and the choice is made by
// scoring. The batch axis is shardable either way.
// BOTH: stablehlo.fft %{{[^,]+}}, type = FFT, length = [8]{{.*}} : (tensor<4x8xcomplex<f32>>){{.*}} : {{\[}}{{a[0-9]+}}{{\]}} {{\[}}
// OFF-SAME: {{a[0-9]+}}(unshardable){{\]}} {{\[}}{{a[0-9]+}}(unshardable){{\]}}
// ON-SAME: {{a[0-9]+}}(unshardable), {{a[0-9]+}}, {{a[0-9]+}}{{\]}} {{\[}}{{a[0-9]+}}(unshardable), {{a[0-9]+}}{{\]}}
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// Both batch dimensions of an fft stay on the base path: one shardable axis
// each, shared by the operand and result, with the option on or off.
// BOTH: stablehlo.fft %{{[^,]+}}, type = FFT, length = [8]{{.*}} : (tensor<2x4x8xcomplex<f32>>){{.*}} : {{\[}}{{a[0-9]+}}{{\]}} {{\[}}{{a[0-9]+}}{{\]}} {{\[}}
func.func @main(%a: tensor<2x4x8xcomplex<f32>>) -> tensor<2x4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<2x4x8xcomplex<f32>>) -> tensor<2x4x8xcomplex<f32>>
  return %0 : tensor<2x4x8xcomplex<f32>>
}

// -----

// A Shardy-described kind has no rules, so the option leaves it alone.
// BOTH: stablehlo.add %{{[^,]+}}, %{{[^ ]+}}{{.*}} : {{\[}}{{a[0-9]+}}{{\]}} {{\[}}{{a[0-9]+}}{{\]}}
func.func @main(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// An fft whose operand comes from another fft's result is refined by that
// result's digits: its input is cut where the producer's output is, and its
// axes are the producer's, so no collective sits between them.
// ON: %[[FIRST:[0-9]+]] = stablehlo.fft %{{[^,]+}}, type = FFT, length = [8]{{.*}} : {{\[}}[[BATCH:a[0-9]+]]{{\]}} {{\[}}{{.*}}{{\]}} {{\[}}[[LOCAL:a[0-9]+]](unshardable), [[SHARDED:a[0-9]+]]{{\]}}
// ON: stablehlo.fft %[[FIRST]], type = FFT, length = [4, 8]{{.*}} : {{\[}}[[BATCH]]{{\]}} {{\[}}[[LOCAL]](unshardable){{\]}} {{\[}}[[SHARDED]]{{\]}}
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %1 = stablehlo.fft %0, type = FFT, length = [4, 8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %1 : tensor<4x8xcomplex<f32>>
}

// -----

// An fft between two pads that leave its dimension device-local: the neighbours
// are already local, so a frontier string dominates what they say. The fft
// takes it without localizing anything else, and its axes are the pads' own,
// cut into digits.
// ON: %[[PADDED:[0-9]+]] = stablehlo.pad %{{[^,]+}}, %[[ZERO:[^,]+]]{{.*}} : {{\[}}{{a[0-9]+}}{{\]}} {{\[}}{{a[0-9]+}}(unshardable){{\]}} {{\[}}[[X:a[0-9]+]](unshardable), [[Y:a[0-9]+]](unshardable), [[Z:a[0-9]+]](unshardable){{\]}}
// ON: %[[FFT:[0-9]+]] = stablehlo.fft %[[PADDED]], type = FFT, length = [8]{{.*}} : {{\[}}{{a[0-9]+}}{{\]}} {{\[}}[[X]](unshardable), [[Y]](unshardable), [[Z]](unshardable){{\]}} {{\[}}[[P:a[0-9]+]](unshardable), [[Q:a[0-9]+]](unshardable){{\]}}
// ON: stablehlo.pad %[[FFT]], %[[ZERO]]{{.*}} : {{\[}}{{a[0-9]+}}{{\]}} {{\[}}[[P]](unshardable), [[Q]](unshardable){{\]}}
func.func @main(%a: tensor<4x10xcomplex<f32>>, %z: tensor<complex<f32>>) -> tensor<4x12xcomplex<f32>> {
  %u = stablehlo.pad %a, %z, low = [0, -1], high = [0, -1], interior = [0, 0] : (tensor<4x10xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4x8xcomplex<f32>>
  %f = stablehlo.fft %u, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %w = stablehlo.pad %f, %z, low = [0, 2], high = [0, 2], interior = [0, 0] : (tensor<4x8xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4x12xcomplex<f32>>
  return %w : tensor<4x12xcomplex<f32>>
}

// -----

// A 2-D fft with one dimension fixed by its upstream: the pad leaves dim 0
// device-local and passes dim 1 through from the argument, a global digit. The
// fft takes a frontier string that dominates what the pad says, the second of
// the frontier: the global digit stays whole and shardable on its input, with
// no new local piece and no break, and on the output only the dimension the
// second pad leaves local is cut.
// ON: %[[PADDED:[0-9]+]] = stablehlo.pad %{{[^,]+}}, %[[ZERO:[^,]+]]{{.*}} : {{\[}}{{a[0-9]+}}(unshardable){{\]}} {{\[}}[[GLOBAL:a[0-9]+]]{{\]}} {{\[}}[[X:a[0-9]+]](unshardable), [[Y:a[0-9]+]](unshardable){{\]}}
// ON: %[[FFT:[0-9]+]] = stablehlo.fft %[[PADDED]], type = FFT, length = [4, 8]{{.*}} : {{\[}}[[X]](unshardable), [[Y]](unshardable){{\]}} {{\[}}[[GLOBAL]]{{\]}} {{\[}}[[OUT:a[0-9]+]]{{\]}} {{\[}}[[P:a[0-9]+]](unshardable), [[Q:a[0-9]+]](unshardable){{\]}}
// ON: stablehlo.pad %[[FFT]], %[[ZERO]]{{.*}} : {{\[}}[[OUT]]{{\]}} {{\[}}[[P]](unshardable), [[Q]](unshardable){{\]}}
func.func @main(%a: tensor<6x8xcomplex<f32>>, %z: tensor<complex<f32>>) -> tensor<4x12xcomplex<f32>> {
  %u = stablehlo.pad %a, %z, low = [-1, 0], high = [-1, 0], interior = [0, 0] : (tensor<6x8xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4x8xcomplex<f32>>
  %f = stablehlo.fft %u, type = FFT, length = [4, 8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %w = stablehlo.pad %f, %z, low = [0, 2], high = [0, 2], interior = [0, 0] : (tensor<4x8xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4x12xcomplex<f32>>
  return %w : tensor<4x12xcomplex<f32>>
}

// -----

// Scoring separates the frontier strings: the input's dim 0 is a global digit
// (from the argument) and dim 1 is device-local, and the output is global on
// both dimensions (through the broadcast). Every string puts one local piece
// on the input and one on the output; the third string puts the input's on
// the already-local dim 1, so it localizes less of the global digits than the
// first, which cuts dim 0, and wins. Its input dim 0 stays whole.
// ON: %[[PADDED:[0-9]+]] = stablehlo.pad %{{[^,]+}}, %[[ZERO:[^,]+]]{{.*}} : {{\[}}[[ROW:a[0-9]+]]{{\]}} {{\[}}{{a[0-9]+}}(unshardable){{\]}} {{\[}}[[X:a[0-9]+]](unshardable), [[Y:a[0-9]+]](unshardable){{\]}}
// ON: stablehlo.fft %[[PADDED]], type = FFT, length = [4, 8]{{.*}} : {{\[}}[[ROW]]{{\]}} {{\[}}[[X]](unshardable), [[Y]](unshardable){{\]}} {{\[}}[[L:a[0-9]+]](unshardable), [[S:a[0-9]+]]{{\]}} {{\[}}[[WHOLE:a[0-9]+]]{{\]}}
// ON: stablehlo.broadcast_in_dim{{.*}} : {{\[}}{{a[0-9]+}}{{\]}} {{\[}}[[L]](unshardable), [[S]]{{\]}} {{\[}}[[WHOLE]]{{\]}}
func.func @main(%a: tensor<4x10xcomplex<f32>>, %z: tensor<complex<f32>>) -> tensor<3x4x8xcomplex<f32>> {
  %u = stablehlo.pad %a, %z, low = [0, -1], high = [0, -1], interior = [0, 0] : (tensor<4x10xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4x8xcomplex<f32>>
  %f = stablehlo.fft %u, type = FFT, length = [4, 8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %w = stablehlo.broadcast_in_dim %f, dims = [1, 2] : (tensor<4x8xcomplex<f32>>) -> tensor<3x4x8xcomplex<f32>>
  return %w : tensor<3x4x8xcomplex<f32>>
}

// -----

// Neighbours that cut one axis incompatibly: an fft's batch dimension of 6
// takes digits 3.2 from its producer (the 6-point fft's first string) and 2.3
// from its consumer (the second 6-point fft). Those cuts don't nest, so the fft
// keeps its axes coarse: its batch axis is a single axis, which resolves to
// the producer's digits, and the analysis completes with the digits staying
// distinct on the consumer side.
// ON: %[[SLICE:[0-9]+]] = stablehlo.slice{{.*}} : {{\[}}[[A:a[0-9]+]](unshardable), [[B:a[0-9]+]]{{\]}}
// ON: stablehlo.fft %[[SLICE]], type = FFT, length = [4]{{.*}} : {{\[}}[[A]](unshardable), [[B]]{{\]}} {{\[}}{{[^]]*}}{{\]}} {{\[}}{{[^]]*}}{{\]}}{{$}}
func.func @main(%x: tensor<8x6xcomplex<f32>>, %z: tensor<complex<f32>>) -> tensor<8x6xcomplex<f32>> {
  %a = stablehlo.fft %x, type = FFT, length = [6] : (tensor<8x6xcomplex<f32>>) -> tensor<8x6xcomplex<f32>>
  %t1 = stablehlo.transpose %a, dims = [1, 0] : (tensor<8x6xcomplex<f32>>) -> tensor<6x8xcomplex<f32>>
  %s = stablehlo.slice %t1 [0:6, 0:4] : (tensor<6x8xcomplex<f32>>) -> tensor<6x4xcomplex<f32>>
  %f = stablehlo.fft %s, type = FFT, length = [4] : (tensor<6x4xcomplex<f32>>) -> tensor<6x4xcomplex<f32>>
  %p = stablehlo.pad %f, %z, low = [0, 2], high = [0, 2], interior = [0, 0] : (tensor<6x4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<6x8xcomplex<f32>>
  %t2 = stablehlo.transpose %p, dims = [1, 0] : (tensor<6x8xcomplex<f32>>) -> tensor<8x6xcomplex<f32>>
  %b = stablehlo.fft %t2, type = FFT, length = [6] : (tensor<8x6xcomplex<f32>>) -> tensor<8x6xcomplex<f32>>
  return %b : tensor<8x6xcomplex<f32>>
}
