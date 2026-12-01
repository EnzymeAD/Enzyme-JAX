// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true chunk-prices=all unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefixes=CHECK,FIXED
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefixes=CHECK,SPARSE

// The digits each event can be chunked along (`carries`), read from the
// event's own axes, with logical axis 1's major digit on mesh digit 0 in
// every case, under a fixed plan (FIXED) and a sparse plan (SPARSE); FIXED
// also prices a chunk along each carried digit, which must complete. A digit
// is named on the tensor the event reads and on the one it writes
// (`<read>><written>`, one name when they are equal): a logical axis and
// stride outside a unit and on its boundary tensors, `s<step>.d<id>` inside.

// term_carries_own_batch: a 2 x 16 fft, logical axis 0 along its first
// dimension and axis 1 (16, its major digit held) along its second. The
// first term transforms the first dimension: it carries axis 1's unheld
// digits and none of axis 0. Under the fixed plan they are one digit of 8;
// the sparse plan cuts them into its three bits. The last term transforms the
// second dimension and carries only the first's, as output axis 2.
// CHECK-LABEL: remark: events{{$}}
// FIXED-NEXT: event 0: kernel step 1 term 0 {{.*}} carries [1@1>s1.d{{[0-9]+}}x8]{{$}}
// SPARSE-NEXT: event 0: kernel step 1 term 1 {{.*}} carries [1@4>s1.d{{[0-9]+}}x2 1@2>s1.d{{[0-9]+}}x2 1@1>s1.d{{[0-9]+}}x2]{{$}}
// SPARSE: event {{[0-9]+}}: kernel step 1 term 3 {{.*}} carries [s1.d{{[0-9]+}}>2@1x2]{{$}}
// CHECK: remark: events match the sum of parts
func.func @main(%a: tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [2, 16] : (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>
  return %0 : tensor<2x16xcomplex<f32>>
}

// -----

// no_carry_transform_axis: a 64-point fft over logical axes 0, 1 and 2 major
// to minor (one bit, four bits, one bit), axis 1's major bit held, so 32
// elements are local. Under the fixed plan its first dft transforms axis 0's
// bit and carries the other 16 (axis 1's eight and axis 2's bit), and the
// twiddle after it, which transforms nothing, carries all 32, reading the
// dft's names for the 16. The sparse plan's one dft transforms every bit and
// carries nothing.
// CHECK-LABEL: remark: events{{$}}
// FIXED-NEXT: event 0: kernel step 1 term 0 {{.*}} carries [1@1>s1.d[[EIGHT:[0-9]+]]x8 2@1>s1.d[[BIT:[0-9]+]]x2]{{$}}
// FIXED-NEXT: event 1: kernel step 1 term 1 {{.*}} carries [s1.d{{[0-9]+}}x2 s1.d[[EIGHT]]x8 s1.d[[BIT]]x2]{{$}}
// SPARSE: event {{[0-9]+}}: kernel step 1 term 1 {{.*}} carries []{{$}}
// CHECK: remark: events match the sum of parts
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// relayout_carries_unmoved: the 2 x 16 fft of term_carries_own_batch. A
// relayout carries each digit it leaves unheld at the same place, read under
// the name of the term before and written under a new one; a digit it
// regroups it doesn't carry. Under the fixed plan the first all-to-all
// regroups every unheld digit, and a later one renames one bit and keeps the
// others' names. The sparse plan's all-gather renames each digit it carries,
// and the term after it reads one of them by its new name.
// CHECK-LABEL: remark: events{{$}}
// FIXED: event 1: all-to-all step 1 term 1 {{.*}} carries []{{$}}
// FIXED: event 6: kernel step 1 term 6 {{.*}} carries [s1.d{{[0-9]+}}x2 s1.d[[RENAMED:[0-9]+]]x2 s1.d[[KEPT:[0-9]+]]x2 s1.d[[OTHER:[0-9]+]]x2]{{$}}
// FIXED-NEXT: event 7: all-to-all step 1 term 7 {{.*}} carries [s1.d[[RENAMED]]>s1.d{{[0-9]+}}x2 s1.d[[KEPT]]x2 s1.d[[OTHER]]x2]{{$}}
// SPARSE: all-gather step 1 term 2 {{.*}} carries [s1.d{{[0-9]+}}>s1.d[[NEW:[0-9]+]]x2 {{.*}}]{{$}}
// SPARSE-NEXT: kernel step 1 term 3 {{.*}} carries [s1.d[[NEW]]>2@1x2]{{$}}
func.func @main(%a: tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [2, 16] : (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>
  return %0 : tensor<2x16xcomplex<f32>>
}

// -----

// sparse_ends_carry: the 64-point fft of no_carry_transform_axis. The sparse
// plan's input end gathers the held bit, and carries the unheld bits it
// leaves in place: by the logical axis of the unit's operand on the tensor it
// reads, and by the plan's digit on the tensor it writes. The operand's top
// bit, which the unit kernel's binding names by no logical axis, is named by
// its place on the operand (position 0, dimension 0, stride 32).
// CHECK-LABEL: remark: events{{$}}
// SPARSE-NEXT: event 0: all-gather step 1 term 0 {{.*}} carries [s1.b0.0@32>s1.d{{[0-9]+}}x2 1@4>s1.d{{[0-9]+}}x2 1@2>s1.d{{[0-9]+}}x2 1@1>s1.d{{[0-9]+}}x2 2@1>s1.d{{[0-9]+}}x2]{{$}}
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// boundary_named_by_binding: a 16-point fft of 4 rows, between two negates;
// logical axis 0 is the rows. The edge into the unit gathers the held digit,
// and the unit's plan is local. Its terms read and write the rows by the
// logical axis the unit kernel's bindings give them, so the names meet those
// of the edge before and the kernel after: one digit of 4 under the fixed
// plan, its two bits under the sparse plan.
// CHECK-LABEL: remark: events{{$}}
// CHECK: all-gather step 1 {{.*}} carries [0@1x4 {{.*}}]{{$}}
// FIXED-NEXT: kernel step 2 term 0 {{.*}} carries [0@1x4]{{$}}
// SPARSE-NEXT: kernel step 2 term 1 {{.*}} carries [0@2x2 0@1x2]{{$}}
// CHECK-NEXT: kernel step 4 {{.*}} carries [0@1x4 {{.*}}]{{$}}
func.func @main(%a: tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>> {
  %n = stablehlo.negate %a : tensor<4x16xcomplex<f32>>
  %0 = stablehlo.fft %n, type = FFT, length = [16] : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  %1 = stablehlo.negate %0 : tensor<4x16xcomplex<f32>>
  return %1 : tensor<4x16xcomplex<f32>>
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
