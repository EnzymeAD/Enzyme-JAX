// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile gradient-grid=2,2,1 gradient-args=0 zeroed-args=0 gradient-constants=2,6,3,6" | FileCheck %s
// RUN: sed 's/cmpi slt/cmpi sle/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tile gradient-grid=2,2,1 gradient-args=0 zeroed-args=0 gradient-constants=2,6,3,5" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile gradient-grid=2,2,1 gradient-args=0 zeroed-args=0 gradient-constants=2,5,3,6" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile gradient-grid=2,2,1 gradient-args=0 zeroed-args=0 gradient-constants=2,6" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/cmpi slt/cmpi sle/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tile gradient-grid=2,2,1 gradient-args=0 zeroed-args=0 gradient-constants=2,6,3,6" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.minsi/arith.maxsi/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tile gradient-grid=2,2,1 gradient-args=0 zeroed-args=0 gradient-constants=2,6,3,6" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.subi/arith.addi/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tile gradient-grid=2,2,1 gradient-args=0 zeroed-args=0 gradient-constants=2,6,3,2147483646" | FileCheck %s --check-prefix=KEEP

// Two four-lane chunks cover one six-element batch row. The last
// two lanes would race the next batch if its clipped mask were ignored.
// Keep the atomic when stride, mask or arithmetic could allow overlap.
// CHECK-LABEL: tt.func @tile(
// CHECK: %[[MASK:.*]] = arith.cmpi
// CHECK-NOT: tt.atomic_rmw
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[MASK]]
// KEEP-LABEL: tt.func @tile(
// KEEP: tt.atomic_rmw
tt.func @tile(%dst: !tt.ptr<f16>, %x: tensor<4xf16>, %stride: i32, %length: i32) {
  %four = arith.constant 4 : i32
  %row = tt.get_program_id x : i32
  %chunk = tt.get_program_id y : i32
  %start = arith.muli %chunk, %four : i32
  %base = arith.muli %row, %stride : i32
  %offset = arith.addi %start, %base : i32
  %ptr = tt.addptr %dst, %offset : !tt.ptr<f16>, i32
  %tile = tt.splat %ptr : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
  %i = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %addresses = tt.addptr %tile, %i : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
  %remaining = arith.subi %length, %start : i32
  %bound = arith.minsi %remaining, %four : i32
  %limits = tt.splat %bound : i32 -> tensor<4xi32>
  %mask = arith.cmpi slt, %i, %limits : tensor<4xi32>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %addresses, %x, %mask : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>, tensor<4xi1>) -> tensor<4xf16>
  tt.return
}
