// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-exported-regions %s -o /dev/null

// distributed-print-exported-regions reads the entry as given, so it rejects
// what the scoring pass's preparation would remove first.

// A call the scoring pass would inline.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func private @layer(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{the entry must have no calls; the scoring pass inlines them first}}
  %a = call @layer(%x) : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

// -----

// An entry of several blocks.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

// expected-error @below {{the entry must be one block}}
func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  cf.br ^next
^next:
  return %x : tensor<4xf32>
}
