// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives %s 2>/dev/null | FileCheck %s

// A top-level op the analysis leaves undescribed (an unknown custom_call, a
// while) has no sharding rule, so every device evaluates it on the whole
// value: a partial sum it reads is reduced and gathered into it. With an add
// also reading the sum, the add reads the reduction in the producer's layout
// and the unruled op a relayout of it; as the only reader, the unruled op gets
// one collective that reduces straight into the whole tensor.

// An unknown custom_call reads a relayout of the reduced sum into the whole tensor.
// CHECK-LABEL: module @unruled_custom_call_reads_whole_sum
// CHECK: stablehlo.dot_general
// CHECK: %[[REDUCE:.+]] = distributed.Collective {{.+}} reduces (%{{.+}})
// CHECK: %[[REDUCED:.+]] = distributed.Await %[[REDUCE]]
// CHECK-NEXT: %[[GLOBAL:.+]] = distributed.CastLocalToGlobal %[[REDUCED]]
// CHECK-NEXT: %[[RELOCAL:.+]] = distributed.CastGlobalToLocal %[[GLOBAL]]
// CHECK-NEXT: %[[GATHER:.+]] = distributed.Collective %[[RELOCAL]] : {{.+}} to tensor<4x4xf32> {{.+}} reduces ()
// CHECK-NEXT: %[[WHOLE:.+]] = distributed.Await %[[GATHER]]
// CHECK-NEXT: %[[READ:.+]] = distributed.AnchorPartitioning %[[WHOLE]]
// CHECK-NEXT: stablehlo.custom_call @opaque(%[[READ]])
module @unruled_custom_call_reads_whole_sum {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %b = stablehlo.custom_call @opaque(%a) : (tensor<4x4xf32>) -> tensor<4x4xf32>
    %c = stablehlo.add %a, %b : tensor<4x4xf32>
    return %c : tensor<4x4xf32>
  }
}

// -----

// A top-level while, the only reader, starts from the sum reduced into the whole tensor.
// CHECK-LABEL: module @unruled_while_reads_whole_sum
// CHECK: %[[PRODUCER:.+]] = stablehlo.dot_general
// CHECK-NEXT: %[[LOCAL:.+]] = distributed.CastGlobalToLocal %[[PRODUCER]]
// CHECK-NEXT: %[[REDUCE:.+]] = distributed.Collective %[[LOCAL]] : {{.+}} to tensor<4x4xf32> {{.+}} reduces (%{{.+}})
// CHECK: %[[WHOLE:.+]] = distributed.Await %[[REDUCE]]
// CHECK: %[[READ:.+]] = distributed.AnchorPartitioning %[[WHOLE]]
// CHECK-NEXT: stablehlo.while({{.+}}, %{{.+}} = %[[READ]])
module @unruled_while_reads_whole_sum {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> tensor<i32> {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %r:2 = stablehlo.while(%i = %zero, %v = %a) : tensor<i32>, tensor<4x4xf32>
    cond {
      %three = stablehlo.constant dense<3> : tensor<i32>
      %lt = stablehlo.compare LT, %i, %three : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %lt : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i32>
      %n = stablehlo.add %i, %one : tensor<i32>
      %e = stablehlo.exponential %v : tensor<4x4xf32>
      stablehlo.return %n, %e : tensor<i32>, tensor<4x4xf32>
    }
    %s = stablehlo.add %r#0, %zero : tensor<i32>
    return %s : tensor<i32>
  }
}
