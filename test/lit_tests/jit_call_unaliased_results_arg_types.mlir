// RUN: enzymexlamlir-opt %s --llvm-to-memref-access | FileCheck %s --check-prefix=MEMREF
// RUN: enzymexlamlir-opt %s --propagate-constant-bounds | FileCheck %s --check-prefix=BOUNDS

// MEMREF: func.func @wrap(%{{.+}}: memref<4xf32, 1>, %{{.+}}: memref<2xf64, 1>)
// BOUNDS: func.func @wrap(%{{.+}}: !llvm.ptr<1> {{{.*}}llvm.dereferenceable = 16 : i64{{.*}}}, %{{.+}}: !llvm.ptr<1> {{{.*}}llvm.dereferenceable = 16 : i64
func.func @wrap(%in: !llvm.ptr<1>, %out: !llvm.ptr<1>) {
  %0 = llvm.load %in : !llvm.ptr<1> -> f32
  %1 = llvm.fpext %0 : f32 to f64
  llvm.store %1, %out : f64, !llvm.ptr<1>
  return
}

func.func @main(%a: tensor<4xf32>) -> tensor<2xf64> {
  %0 = enzymexla.jit_call @wrap (%a) : (tensor<4xf32>) -> tensor<2xf64>
  return %0 : tensor<2xf64>
}
