// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --mlir-print-debuginfo --mlir-print-local-scope | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --mlir-print-debuginfo --mlir-print-local-scope | FileCheck %s --check-prefix=ACCUMULATE

// The adjoint of a jit_region keeps its location, named after the region with
// "/adjoint" appended, so that profiles tell their kernels apart; so do the
// adjoint of each kernel in it, and the ops that accumulate its gradients.

module {
  func.func @main(%arg0: tensor<50xf32>) -> tensor<50xf32> {
    %0 = "enzymexla.jit_region"(%arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> ({
    ^bb0(%m: memref<50xf32>):
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c50 = arith.constant 50 : index
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c50, %c1, %c1) ({
        scf.parallel (%i) = (%c0) to (%c50) step (%c1) {
          %v1 = memref.load %m[%i] : memref<50xf32>
          %v2 = math.exp %v1 : f32
          memref.store %v2, %m[%i] : memref<50xf32>
          scf.reduce
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index loc(fused<"enzymexla.kernel">["gpu__exp!"("kernel.jl":4:0)])
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<50xf32>) -> tensor<50xf32> loc(callsite("kernel"("kernel.jl":3:0) at "main.jl":10:0))
    return %0 : tensor<50xf32>
  }
}

// CHECK-LABEL: func.func @main
// CHECK:         "enzymexla.jit_region"
// CHECK:         }) : (tensor<{{.*}} loc(callsite("kernel"("kernel.jl":3:0) at "main.jl":10:0))
// CHECK:         "enzymexla.jit_region"
// CHECK:           enzyme.atomic_rmw
// CHECK:           }) : (index, index, index, index, index, index) -> index loc("gpu__exp!/adjoint"(fused<"enzymexla.kernel">["gpu__exp!"("kernel.jl":4:0)]))
// CHECK:         }) : (tensor<{{.*}} loc("kernel/adjoint"(callsite("kernel"("kernel.jl":3:0) at "main.jl":10:0)))

// ACCUMULATE-LABEL: func.func @main
// ACCUMULATE:         }) : (tensor<{{.*}} loc("kernel/adjoint"(callsite("kernel"("kernel.jl":3:0) at "main.jl":10:0)))
// ACCUMULATE:         {{arith.addf|stablehlo.add}} {{.*}} loc("kernel/adjoint"(callsite("kernel"("kernel.jl":3:0) at "main.jl":10:0)))
