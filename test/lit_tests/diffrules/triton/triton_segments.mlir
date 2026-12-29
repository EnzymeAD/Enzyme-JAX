// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=GATHER --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/bf16/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=GATHER --implicit-check-not=tt.atomic_rmw
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=ACC --implicit-check-not=tt.atomic_rmw
// RUN: sed -e '/^    %%a = tt.atomic_rmw/{h;d;}' -e '/^    %%b = tt.atomic_rmw/G' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=REVERSE --implicit-check-not=tt.atomic_rmw
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.addptr %w, %feature/tt.addptr %w, %local/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/slt, %local, %width/slt, %local, %eight/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.select %first, %zero, %mul/arith.select %valid, %zero, %mul/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^    tt.return/i\    tt.store %dy, %%seed : tensor<8x!tt.ptr<bf16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.mulf %%s, %%g/arith.mulf %%g, %%s/;s/arith.truncf %%v/arith.truncf %%mul/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=GATHER --implicit-check-not=tt.atomic_rmw
// RUN: sed '/^    tt.return/i\    tt.store %%dw, %%gain : tensor<8x!tt.ptr<bf16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%gain = tt.load %%dw/%%gain = tt.load %%dw, %%valid/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%valid = arith.xori %%first/%%unknown = arith.cmpf oeq, %%zero, %%zero : tensor<8xf32>\n    %%valid = arith.xori %%unknown/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// A disjoint write-only primal is harmless even while its store is live.
// Retain atomics for a possible alias or a write to the coefficient itself.
// RUN: sed '/^    tt.return/i\    tt.store %%out, %%seed : tensor<8x!tt.ptr<bf16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true noalias-args=3 saved-output-args=3" | FileCheck %s --check-prefix=GATHER --implicit-check-not=tt.atomic_rmw
// RUN: sed '/^    tt.return/i\    tt.store %%out, %%seed : tensor<8x!tt.ptr<bf16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true noalias-args=3" | FileCheck %s --check-prefix=GATHER --implicit-check-not=tt.atomic_rmw
// RUN: sed '/^    tt.return/i\    tt.store %%out, %%seed : tensor<8x!tt.ptr<bf16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^    tt.return/i\    tt.store %%dw, %%gain : tensor<8x!tt.ptr<bf16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0,1 gradient-grid=3,1,1 zeroed-args=0 cuda-atomic-add=true noalias-args=2" | FileCheck %s --check-prefix=KEEP

// The first segment ends in the middle of the second program. Gather from
// i+4 only inside a segment and within the runtime launch. Keep separate
// rounding of the product before adding the contribution at the owner.
// GATHER-LABEL: tt.func public @mix(
// GATHER-SAME: enzyme.written_elements = 24
// GATHER: tt.get_num_programs x
// GATHER: arith.remsi
// GATHER: arith.andi
// GATHER: tt.load
// GATHER: arith.mulf
// GATHER: arith.truncf
// GATHER: tt.elementwise_inline_asm
// GATHER: tt.store
// Load the old gradient and round each addition in source order. Skip
// the absent contribution instead of adding zero to a negative zero.
// ACC-LABEL: tt.func public @mix(
// ACC-NOT: enzyme.written_elements
// ACC: %[[SEED:.*]] = tt.load
// ACC: %[[SHIFT:.*]] = arith.truncf
// ACC: %[[OLD:.*]] = tt.load %[[PTR:[a-zA-Z0-9_]+]] :
// ACC: %[[ADD:.*]] = tt.elementwise_inline_asm {{.*}} %[[OLD]], %[[SHIFT]] :
// ACC: %[[NEXT:.*]] = arith.select {{.*}}, %[[ADD]], %[[OLD]] :
// ACC: %[[OUT:.*]] = tt.elementwise_inline_asm {{.*}} %[[NEXT]], %[[SEED]] :
// ACC: tt.store %[[PTR]], %[[OUT]]
// REVERSE-LABEL: tt.func public @mix(
// REVERSE: %[[SEED:.*]] = tt.load
// REVERSE: %[[SHIFT:.*]] = arith.truncf
// REVERSE: %[[OLD:.*]] = tt.load %[[PTR:[a-zA-Z0-9_]+]] :
// REVERSE: %[[HERE:.*]] = tt.elementwise_inline_asm {{.*}} %[[OLD]], %[[SEED]] :
// REVERSE: %[[ADD:.*]] = tt.elementwise_inline_asm {{.*}} %[[HERE]], %[[SHIFT]] :
// REVERSE: %[[OUT:.*]] = arith.select {{.*}}, %[[ADD]], %[[HERE]] :
// REVERSE: tt.store %[[PTR]], %[[OUT]]
// KEEP-LABEL: tt.func public @mix(
// KEEP-COUNT-2: tt.atomic_rmw
module {
  tt.func public @mix(%output: !tt.ptr<bf16>, %bar: !tt.ptr<bf16>, %weights: !tt.ptr<bf16>, %result: !tt.ptr<bf16>) {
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
    %valid = arith.xori %first, %ones : tensor<8xi1>
    %prev = arith.subi %i, %width : tensor<8xi32>
    %x = tt.splat %output : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %y = tt.splat %bar : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %w = tt.splat %weights : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %dx = tt.addptr %x, %i : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %dy = tt.addptr %y, %i : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %dw = tt.addptr %w, %feature : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %r = tt.splat %result : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
    %out = tt.addptr %r, %i : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %left = tt.addptr %x, %prev : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
    %seed = tt.load %dy : tensor<8x!tt.ptr<bf16>>
    %gain = tt.load %dw : tensor<8x!tt.ptr<bf16>>
    %s = arith.extf %seed : tensor<8xbf16> to tensor<8xf32>
    %g = arith.extf %gain : tensor<8xbf16> to tensor<8xf32>
    %mul = arith.mulf %s, %g : tensor<8xf32>
    %v = arith.select %first, %zero, %mul : tensor<8xi1>, tensor<8xf32>
    %term = arith.truncf %v : tensor<8xf32> to tensor<8xbf16>
    %a = tt.atomic_rmw fadd, relaxed, gpu, %left, %term, %valid : (tensor<8x!tt.ptr<bf16>>, tensor<8xbf16>, tensor<8xi1>) -> tensor<8xbf16>
    %b = tt.atomic_rmw fadd, relaxed, gpu, %dx, %seed : (tensor<8x!tt.ptr<bf16>>, tensor<8xbf16>) -> tensor<8xbf16>
    tt.return
  }
}
