// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --implicit-check-not='arith.divf {{.*}} : tensor'
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true zeroed-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%ptr, %%valid, %%pad/tt.load %%ptr/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%logits: !tt.ptr<f32>)/%%logits: !tt.ptr<f32>, %%label: i32, %%inside: i1)/;s/tt.store %%logits, %%total :/%%target = tt.addptr %%src, %%label : !tt.ptr<f32>, i32\n    %%point = tt.load %%target, %%inside : !tt.ptr<f32>\n    %%augmented = arith.addf %%point, %%total : f32\n    tt.store %%logits, %%augmented :/' %s > %t
// RUN: enzymexlamlir-opt %t --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true zeroed-args=0" | FileCheck %s --implicit-check-not='arith.divf {{.*}} : tensor'
// RUN: sed 's/tt.addptr %%src, %%label/tt.addptr %%logits, %%label/' %t | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true zeroed-args=0" | FileCheck %s --check-prefix=KEEP

// Keep the FP32 sum independent. Combining both reductions can change
// the floating-point reduction tree and the value stored to logits.
// CHECK-LABEL: tt.func public @masked(
// CHECK: arith.maxnumf
// CHECK: %[[MASK:.*]] = arith.cmpf oeq
// CHECK: arith.extui %[[MASK]]
// CHECK: arith.addi
// CHECK: %[[COUNT:.*]] = arith.uitofp {{.*}} : i32 to f32
// CHECK: math.exp
// CHECK: arith.addf
// CHECK-COUNT-2: arith.divf {{.*}}, %[[COUNT]] : f32
// CHECK: arith.select %[[MASK]]
// KEEP-LABEL: tt.func public @masked(
// KEEP: arith.divf {{.*}} : tensor<65536xf32>

module {
  tt.func public @masked(%dst: !tt.ptr<f32>, %src: !tt.ptr<f32>, %logits: !tt.ptr<f32>) {
    %lane = tt.make_range {start = 0 : i32, end = 65536 : i32} : tensor<65536xi32>
    %base = tt.splat %src : !tt.ptr<f32> -> tensor<65536x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %lane : tensor<65536x!tt.ptr<f32>>, tensor<65536xi32>
    %bound = arith.constant dense<65535> : tensor<65536xi32>
    %valid = arith.cmpi slt, %lane, %bound : tensor<65536xi32>
    %pad = arith.constant dense<0xFF800000> : tensor<65536xf32>
    %x = tt.load %ptr, %valid, %pad : tensor<65536x!tt.ptr<f32>>
    %top = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.maxnumf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<65536xf32>) -> f32
    %shift = tt.splat %top : f32 -> tensor<65536xf32>
    %center = arith.subf %x, %shift : tensor<65536xf32>
    %exp = math.exp %center : tensor<65536xf32>
    %total = "tt.reduce"(%exp) <{axis = 0 : i32}> ({
    ^bb0(%left: f32, %right: f32):
      %sum = arith.addf %left, %right : f32
      tt.reduce.return %sum : f32
    }) : (tensor<65536xf32>) -> f32
    tt.store %logits, %total : !tt.ptr<f32>
    %mask = arith.cmpf oeq, %x, %shift : tensor<65536xf32>
    %flags = arith.uitofp %mask : tensor<65536xi1> to tensor<65536xf32>
    %count = "tt.reduce"(%flags) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<65536xf32>) -> f32
    %all = tt.splat %count : f32 -> tensor<65536xf32>
    %w = arith.divf %flags, %all : tensor<65536xf32>
    %outbase = tt.splat %dst : !tt.ptr<f32> -> tensor<65536x!tt.ptr<f32>>
    %outptr = tt.addptr %outbase, %lane : tensor<65536x!tt.ptr<f32>>, tensor<65536xi32>
    tt.store %outptr, %w : tensor<65536x!tt.ptr<f32>>
    tt.return
  }
}
