// RUN: enzymexlamlir-opt --convert-main-to-distributed-function --verify-diagnostics %s
// RUN: enzymexlamlir-opt --shardy-to-distributed-pipeline --verify-diagnostics %s

// The axis analysis reads the mesh primes from the module's PhysicalMesh, so a
// module without one is rejected.
// expected-error @below {{expected exactly one distributed physical mesh in module, found 0}}
module @no_physical_mesh {
  // expected-error @below {{failed to build module-scoped main logical axis analysis}}
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %y = stablehlo.add %x, %x : tensor<8xf32>
    return %y : tensor<8xf32>
  }
}
