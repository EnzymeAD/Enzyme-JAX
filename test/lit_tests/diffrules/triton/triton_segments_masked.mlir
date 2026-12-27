// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=ACC --implicit-check-not=tt.atomic_rmw
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=4,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/slt, %%i, %%limit/sgt, %%i, %%limit/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=4,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%dy, %%mask/tt.load %%dy, %%other/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=4,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.andi %%other, %%mask/arith.andi %%other, %%other/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=4,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.andi %%other, %%mask/arith.andi %%mask, %%other/;s/arith.xori %%first, %%ones/arith.xori %%ones, %%first/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=4,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/arith.xori %%first, %%ones/arith.cmpi sge, %%local, %%width/;s/sge, %%local, %%width : tensor<8xi1>/sge, %%local, %%width : tensor<8xi32>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=4,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw

// A power-of-two upper bound can be larger than the launch. Use the
// exact prefix from the mask, capped by runtime program count.
// CHECK-LABEL: tt.func public @mix(
// CHECK-SAME: enzyme.written_elements = 22
// CHECK: tt.get_num_programs x
// CHECK: arith.minsi
// CHECK: arith.remsi
// CHECK: tt.load
// CHECK: tt.store
// ACC-LABEL: tt.func public @mix(
// ACC-NOT: enzyme.written_elements
// ACC: arith.truncf
// ACC: %[[OLD:.*]] = tt.load %[[PTR:[a-zA-Z0-9_]+]], %[[MASK:[a-zA-Z0-9_]+]], %{{.*}} :
// ACC-COUNT-2: tt.elementwise_inline_asm
// ACC: tt.store %[[PTR]], %{{.*}}, %[[MASK]] :
// KEEP-LABEL: tt.func public @mix(
// KEEP-COUNT-2: tt.atomic_rmw
module {
  tt.func public @mix(%output: !tt.ptr<bf16>, %bar: !tt.ptr<bf16>, %weights: !tt.ptr<bf16>) {
    %c8 = arith.constant 8 : i32
    %eight = arith.constant dense<8> : tensor<8xi32>
    %width = arith.constant dense<4> : tensor<8xi32>
    %period = arith.constant dense<12> : tensor<8xi32>
    %ones = arith.constant dense<true> : tensor<8xi1>
    %zero = arith.constant dense<0.0> : tensor<8xf32>
    %pid = tt.get_program_id x : i32
    %tile = arith.muli %pid, %c8 : i32
    %base = tt.splat %tile : i32 -> tensor<8xi32>
    %lane = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %i = arith.addi %base, %lane : tensor<8xi32>
    %local = arith.remsi %i, %period : tensor<8xi32>
    %feature = arith.remsi %local, %width : tensor<8xi32>
    %first = arith.cmpi slt, %local, %width : tensor<8xi32>
    %limit = arith.constant dense<22> : tensor<8xi32>
    %mask = arith.cmpi slt, %i, %limit : tensor<8xi32>
    %other = arith.xori %first, %ones : tensor<8xi1>
    %valid = arith.andi %other, %mask : tensor<8xi1>
    %prev = arith.subi %i, %width : tensor<8xi32>
    %x = tt.splat %output : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %y = tt.splat %bar : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %w = tt.splat %weights : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %dx = tt.addptr %x, %i : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %dy = tt.addptr %y, %i : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %dw = tt.addptr %w, %feature : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %left = tt.addptr %x, %prev : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %pad = arith.constant dense<0.0> : tensor<8xbf16>
    %seed = tt.load %dy, %mask, %pad : tensor<8x!tt.ptr<bf16>>
    %gain = tt.load %dw : tensor<8x!tt.ptr<bf16>>
    %s = arith.extf %seed : tensor<8xbf16> to tensor<8xf32>
    %g = arith.extf %gain : tensor<8xbf16> to tensor<8xf32>
    %mul = arith.mulf %s, %g : tensor<8xf32>
    %v = arith.select %first, %zero, %mul : tensor<8xi1>, tensor<8xf32>
    %term = arith.truncf %v : tensor<8xf32> to tensor<8xbf16>
    %a = tt.atomic_rmw fadd, relaxed, gpu, %left, %term, %valid : (tensor<8x!tt.ptr<bf16>>, tensor<8xbf16>, tensor<8xi1>) -> tensor<8xbf16>
    %b = tt.atomic_rmw fadd, relaxed, gpu, %dx, %seed, %mask : (tensor<8x!tt.ptr<bf16>>, tensor<8xbf16>, tensor<8xi1>) -> tensor<8xbf16>
    tt.return
  }
}
