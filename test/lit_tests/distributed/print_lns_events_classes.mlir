// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true" %s -o /dev/null 2>&1 | FileCheck %s

// The classes each event can be chunked along (`carries`), with logical
// axis 1's major digit on mesh digit 0 in every case.

// classes_dft_unit: a 64-point fft unit whose input is logical axes 0, 1 and
// 2 major to minor (one bit, four bits, one bit). Its fixed plan transforms
// the bits top down, a dft and a twiddle per bit, with an all-to-all between
// stages that brings the held bit local. Axis 2's bit is a batch digit of
// every stage but the last: the dfts and twiddles carry it, and so do the
// all-to-alls that leave it local, but not the one that moves it onto the
// mesh digit, which carries only digits private to the unit. Nothing carries
// it after that: it stays held until the last dft transforms it.
// CHECK-LABEL: remark: events{{$}}
// CHECK: kernel step 1 term {{[0-9]+}} {{.*}} carries [{{.*}}2@1x2]{{$}}
// CHECK: all-to-all step 1 term {{[0-9]+}} {{.*}} carries [{{.*}}2@1x2]{{$}}
// CHECK: kernel step 1 term {{[0-9]+}} {{.*}} carries [{{.*}}2@1x2]{{$}}
// CHECK: all-to-all step 1 term {{[0-9]+}} {{.*}} carries [{{(u[0-9]+@s1x[0-9]+ ?)+}}]{{$}}
// CHECK-NOT: 2@1x2
// CHECK: remark: events match the sum of parts
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// classes_reduce: a reduce over dimension 1 (logical axis 1, its major digit
// held, so the kernel leaves a partial sum). The kernel carries the kept
// axis 0 but not the reduced axis's local digit, and the all-reduce over the
// mesh digit carries axis 0, which it leaves local on both sides.
// CHECK-LABEL: remark: events{{$}}
// CHECK: kernel step {{[0-9]+}} seconds {{[^ ]+}} bytes {{[1-9][0-9]*}} {{.*}} carries [0@1x4]{{$}}
// CHECK-NEXT: all-reduce step {{[0-9]+}} {{.*}} carries [0@1x4]{{$}}
func.func @main(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %0 = stablehlo.reduce(%a init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// classes_sort: a sort along dimension 1 (logical axis 1). The edge into it
// gathers axis 1's held digit, so it carries only axis 0, and the sort, which
// needs its sorted dimension whole, carries axis 0 but not axis 1.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: all-gather step {{[0-9]+}} {{.*}} carries [0@1x4]{{$}}
// CHECK-NEXT: kernel step {{[0-9]+}} {{.*}} carries [0@1x4]{{$}}
func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = "stablehlo.sort"(%a) ({
  ^bb0(%x: tensor<f32>, %y: tensor<f32>):
    %less = stablehlo.compare LT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %less : tensor<i1>
  }) {dimension = 1 : i64, is_stable = false} : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// classes_rng: a kernel adding random bits from stablehlo.rng_bit_generator
// to its argument. Every chunk would draw from the same state, so the kernel
// carries nothing, though the add alone would carry both axes.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: kernel step {{[0-9]+}} seconds {{[^ ]+}} bytes {{[1-9][0-9]*}} {{.*}} carries []{{$}}
func.func @main(%a: tensor<4x8xf32>, %state: tensor<2xui64>) -> tensor<4x8xf32> {
  %next, %bits = "stablehlo.rng_bit_generator"(%state) {rng_algorithm = #stablehlo<rng_algorithm DEFAULT>} : (tensor<2xui64>) -> (tensor<2xui64>, tensor<4x8xui32>)
  %noise = stablehlo.convert %bits : (tensor<4x8xui32>) -> tensor<4x8xf32>
  %0 = stablehlo.add %a, %noise : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
