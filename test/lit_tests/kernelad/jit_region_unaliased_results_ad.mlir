// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s

// The adjoint of the result seeds the shadow of its buffer. The buffer caching the
// input of the exponential is a result of the augmented region without an input,
// after that of the primal result.
func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
  %r = "enzymexla.jit_region"(%a) <{
    operand_layouts = [dense<0> : tensor<1xindex>],
    result_layouts = [dense<0> : tensor<1xindex>]
  }> ({
  ^bb0(%m: memref<4xf32>, %out: memref<4xf32>):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c4, %c1, %c1) ({
      scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
        %v = memref.load %m[%i] : memref<4xf32>
        %e = math.exp %v : f32
        memref.store %e, %out[%i] : memref<4xf32>
        scf.reduce
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// CHECK-LABEL: func.func @main
// CHECK-SAME: (%[[A:.+]]: tensor<4xf32>, %[[DR:.+]]: tensor<4xf32>)
// CHECK: %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : tensor<4xf32>
// CHECK: %[[FWD:.+]]:3 = "enzymexla.jit_region"(%[[A]])
// CHECK-SAME: result_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>]
// CHECK-NEXT: ^bb0(%[[M:.+]]: memref<4xf32>, %[[OUT:.+]]: memref<4xf32>, %[[CACHE:.+]]: memref<4xf32, 1>):
// CHECK: %[[V:.+]] = memref.load %[[M]]
// CHECK: memref.store %[[V]], %[[CACHE]]
// CHECK: %[[E:.+]] = math.exp %[[V]]
// CHECK: memref.store %[[E]], %[[OUT]]
// CHECK: %[[REV:.+]]:3 = "enzymexla.jit_region"(%[[ZERO]], %[[DR]], %[[FWD]]#2)
// CHECK-NEXT: ^bb0(%[[DM:.+]]: memref<4xf32>, %[[DOUT:.+]]: memref<4xf32>, %[[CACHED:.+]]: memref<4xf32, 1>):
// CHECK: enzyme.atomic_rmw addf %{{.+}}, %[[DM]]
// CHECK: return %[[REV]]#0
