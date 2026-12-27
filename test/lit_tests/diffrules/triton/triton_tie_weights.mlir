// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=ties cuda-atomic-add=true" | FileCheck %s --implicit-check-not='arith.divf {{.*}} : tensor'
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=ties" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/32768/16384/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=ties cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/32768/65536/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=ties cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.cmpf oeq/arith.cmpf olt/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=ties cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.maxnumf/arith.minnumf/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=ties cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/divf %%flags, %%all :/divf %%flags, %%all fastmath<fast> :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=ties cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%sum = "tt.reduce"(%%flags)/%%other = arith.uitofp %%miss : tensor<32768xi1> to tensor<32768xf32>\n    %%sum = "tt.reduce"(%%other)/; /^    %%flags =/i\    %%miss = arith.cmpf olt, %%x, %%peak : tensor<32768xf32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=ties cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/@ties(%%x: tensor<32768xf32>)/@ties(%%ptr: tensor<32768x!tt.ptr<f32>>)/; /^    %%top =/i\    %%x = tt.load %%ptr : tensor<32768x!tt.ptr<f32>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=ties cuda-atomic-add=true" | FileCheck %s --check-prefix=FULL

// Compute the population next to the maximum, before the unrelated
// exponential. If no lane matches, even the false branch must divide
// zero by zero rather than return a constant zero.
// CHECK-LABEL: tt.func @ties(
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: "tt.reduce"
// CHECK: arith.maxnumf
// CHECK: %[[MASK:.*]] = arith.cmpf oeq
// CHECK: arith.extui %[[MASK]]
// CHECK: arith.addi
// CHECK: %[[COUNT:.*]] = arith.uitofp {{.*}} : i32 to f32
// CHECK: math.exp
// CHECK-DAG: %[[T:.*]] = arith.divf %[[ONE]], %[[COUNT]] : f32
// CHECK-DAG: %[[F:.*]] = arith.divf %[[ZERO]], %[[COUNT]] : f32
// CHECK-DAG: %[[YES:.*]] = tt.splat %[[T]]
// CHECK-DAG: %[[NO:.*]] = tt.splat %[[F]]
// CHECK: arith.select %[[MASK]], %[[YES]], %[[NO]]
// FULL-LABEL: tt.func @ties(
// FULL: arith.maxnumf
// FULL: math.exp
// FULL: arith.cmpf oeq
// FULL: arith.extui
// FULL: arith.divf {{.*}} : f32
// FULL: arith.select
// KEEP-LABEL: tt.func @ties(
// KEEP: arith.divf {{.*}} : tensor
module {
  tt.func @ties(%x: tensor<32768xf32>) -> (tensor<32768xf32>, tensor<32768xf32>) {
    %top = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.maxnumf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<32768xf32>) -> f32
    %side = math.exp %x : tensor<32768xf32>
    %peak = tt.splat %top : f32 -> tensor<32768xf32>
    %mask = arith.cmpf oeq, %x, %peak : tensor<32768xf32>
    %flags = arith.uitofp %mask : tensor<32768xi1> to tensor<32768xf32>
    %sum = "tt.reduce"(%flags) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<32768xf32>) -> f32
    %all = tt.splat %sum : f32 -> tensor<32768xf32>
    %w = arith.divf %flags, %all : tensor<32768xf32>
    tt.return %w, %side : tensor<32768xf32>, tensor<32768xf32>
  }
}
