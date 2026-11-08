// RUN: enzymexlamlir-opt --convert-main-to-distributed-function=mesh-primes=2,4 --verify-diagnostics %s
// RUN: enzymexlamlir-opt --convert-main-to-distributed-function=mesh-primes=1 --verify-diagnostics %s
// RUN: enzymexlamlir-opt --shardy-to-distributed-pipeline=mesh-primes=6 --verify-diagnostics %s

// Each mesh prime must be a prime; the pipeline forwards the option.
// expected-error @below {{is not a prime}}
module @single_add {
  sdy.mesh @mesh = <["a"=4]>
  func.func @main(%x: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) -> tensor<8xf32> {
    %y = stablehlo.add %x, %x : tensor<8xf32>
    return %y : tensor<8xf32>
  }
}
