// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/f32/f64/g;s/0xFF800000/0xFFF0000000000000/;s/math.log /math.log2 /;s/math.exp /math.exp2 /;s/%%shift, %%log/%%log, %%shift/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/math.exp /math.exp2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%b, %%shift/%%a, %%shift/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%b, %%shift/%%b, %%a/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%shift/tt.return %%out, %%eb/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%shift/tt.return %%out, %%ab/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/dense<0.0>/dense<1.0>/;s/arith.maxnumf %%a, %%b/arith.maxnumf %%a, %%a/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// Each exponential must use the same shift, log base and max inputs.
// A separately observed shift keeps its derivative.
// CHECK-LABEL: tt.func @pair(
// CHECK: %[[MAX:.*]] = arith.maxnumf
// CHECK: %[[DET:.*]] = enzyme.ignore_derivatives %[[MAX]]
// CHECK: arith.subf %arg0, %[[DET]]
// CHECK: arith.subf %arg1, %[[DET]]
// CHECK: arith.addf {{.*}}%[[DET]]
// CHECK: tt.return {{.*}}, %[[MAX]]
// KEEP-LABEL: tt.func @pair(
// KEEP: tt.return
tt.func @pair(%a: f32, %b: f32) -> (f32, f32) {
  %shift = arith.maxnumf %a, %b : f32
  %da = arith.subf %a, %shift : f32
  %db = arith.subf %b, %shift : f32
  %ea = math.exp %da : f32
  %eb = math.exp %db : f32
  %ab = arith.addf %ea, %eb : f32
  %log = math.log %ab : f32
  %out = arith.addf %shift, %log : f32
  tt.return %out, %shift : f32, f32
}

// CHECK-LABEL: tt.func @triple(
// CHECK: %[[SAFE:.*]] = arith.select
// CHECK: %[[DET:.*]] = enzyme.ignore_derivatives %[[SAFE]]
// CHECK: arith.subf %arg0, %[[DET]]
// CHECK: arith.subf %arg1, %[[DET]]
// CHECK: arith.subf %arg2, %[[DET]]
// CHECK: arith.addf {{.*}}%[[DET]]
// CHECK: tt.return {{.*}}, %[[SAFE]]
// KEEP-LABEL: tt.func @triple(
// KEEP: tt.return
tt.func @triple(%a: tensor<8xf32>, %b: tensor<8xf32>, %c: tensor<8xf32>)
    -> (tensor<8xf32>, tensor<8xf32>) {
  %inf = arith.constant dense<0xFF800000> : tensor<8xf32>
  %zero = arith.constant dense<0.0> : tensor<8xf32>
  %m = arith.maxnumf %a, %b : tensor<8xf32>
  %peak = arith.maxnumf %m, %c : tensor<8xf32>
  %empty = arith.cmpf oeq, %peak, %inf : tensor<8xf32>
  %shift = arith.select %empty, %zero, %peak : tensor<8xi1>, tensor<8xf32>
  %da = arith.subf %a, %shift : tensor<8xf32>
  %db = arith.subf %b, %shift : tensor<8xf32>
  %dc = arith.subf %c, %shift : tensor<8xf32>
  %ea = math.exp %da : tensor<8xf32>
  %eb = math.exp %db : tensor<8xf32>
  %ec = math.exp %dc : tensor<8xf32>
  %ab = arith.addf %ea, %eb : tensor<8xf32>
  %sum = arith.addf %ab, %ec : tensor<8xf32>
  %log = math.log %sum : tensor<8xf32>
  %out = arith.addf %shift, %log : tensor<8xf32>
  tt.return %out, %shift : tensor<8xf32>, tensor<8xf32>
}
