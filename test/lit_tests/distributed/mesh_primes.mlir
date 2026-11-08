// RUN: enzymexlamlir-opt --convert-main-to-distributed-function=mesh-primes=2,3 %s | FileCheck %s --check-prefix=ATTR
// RUN: enzymexlamlir-opt --convert-main-to-distributed-function %s | FileCheck %s --check-prefix=DEFAULT

// The mesh primes are recorded on the module for the later axis analyses; the
// default leaves the attribute absent.
// ATTR: module @single_add attributes {{.*}}distributed.mesh_primes = array<i64: 2, 3>
// DEFAULT-NOT: mesh_primes
// DEFAULT: module @single_add
// DEFAULT-NOT: mesh_primes
module @single_add {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %y = stablehlo.add %x, %x : tensor<8xf32>
    return %y : tensor<8xf32>
  }
}
