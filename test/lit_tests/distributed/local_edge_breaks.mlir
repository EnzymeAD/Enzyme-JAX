// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --convert-main-to-distributed-function=derive-operators=false --materialize-distributed-collectives=dump-value-axes=true %s 2>&1 >/dev/null | FileCheck %s --check-prefix=BREAK
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --convert-main-to-distributed-function="local-edge-breaks=false derive-operators=false" --materialize-distributed-collectives=dump-value-axes=true %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SPREAD
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=derive-operators=false %s 2>/dev/null | FileCheck %s --check-prefix=IR --implicit-check-not=distributed.local_edge_breaks
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="local-edge-breaks=false derive-operators=false" %s 2>/dev/null | FileCheck %s --check-prefix=NOBREAK
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --convert-main-to-distributed-function=derive-operators=false %s 2>/dev/null | FileCheck %s --check-prefix=ATTR
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --convert-main-to-distributed-function="local-edge-breaks=false derive-operators=false" %s 2>/dev/null | FileCheck %s --check-prefix=ATTR-OFF

// With local-edge-breaks, a local operator digit stays apart from the sharded
// tensor digit it meets: the tensor keeps its global axis and
// materialization puts a collective on the edge (a gather into the local
// operator, a slice out of it). Without it, the local digit spreads through
// the tensor's whole class, which becomes device-local everywhere.

// Each iota's own dimension is local. With the rule, x stays sharded on both
// dimensions and each iota is sliced into it; without it, both dimensions of
// every value are local.
// BREAK-LABEL: ===== Logical Axes per Value
// BREAK-NEXT: %arg0 : [%[[ROW:[0-9]+]]] [%[[COL:[0-9]+]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [a{{[0-9]+}}(unshardable)]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [a{{[0-9]+}}(unshardable)] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [%[[COL]]]
// SPREAD-LABEL: ===== Logical Axes per Value
// SPREAD-NEXT: %arg0 : [%{{[0-9]+}}(unshardable)] [%{{[0-9]+}}(unshardable)]
// IR-LABEL: module @two_iota
// IR-COUNT-2: distributed.Collective
// IR-NOT: distributed.Collective
// NOBREAK-LABEL: module @two_iota
// NOBREAK-NOT: distributed.Collective
// ATTR: module @two_iota attributes {{{.*}}distributed.local_edge_breaks{{[,}]}}
// ATTR-OFF: module @two_iota
// ATTR-OFF-NOT: distributed.local_edge_breaks
module @two_iota {
  func.func @main(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %i1 = stablehlo.iota dim = 1 : tensor<8x8xf32>
    %y = stablehlo.add %x, %i1 : tensor<8x8xf32>
    %i0 = stablehlo.iota dim = 0 : tensor<8x8xf32>
    %z = stablehlo.add %y, %i0 : tensor<8x8xf32>
    return %z : tensor<8x8xf32>
  }
}

// -----

// The sorted dimension is local. With the rule, it breaks before the sort (a
// gather) and after it (a slice into a fresh global axis); without it, the
// row dimension is local from the argument on.
// BREAK-LABEL: ===== Logical Axes per Value
// BREAK-NEXT: %arg0 : [%[[ROW:[0-9]+]]] [%[[COL:[0-9]+]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [a{{[0-9]+}}(unshardable)] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [%{{[0-9]+}}] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [%{{[0-9]+}}] [%[[COL]]]
// SPREAD-LABEL: ===== Logical Axes per Value
// SPREAD-NEXT: %arg0 : [%{{[0-9]+}}(unshardable)] [%{{[0-9]+}}]
// IR-LABEL: module @sort_dimension
// IR: distributed.Collective
// IR: stablehlo.sort
// IR: distributed.Collective
// NOBREAK-LABEL: module @sort_dimension
// NOBREAK-NOT: distributed.Collective
module @sort_dimension {
  func.func @main(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %e = stablehlo.exponential %x : tensor<8x8xf32>
    %s = "stablehlo.sort"(%e) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) {dimension = 0 : i64} : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %t = stablehlo.exponential %s : tensor<8x8xf32>
    return %t : tensor<8x8xf32>
  }
}

// -----

// The concatenated dimension is local. With the rule, both operands stay
// sharded and are gathered into the concat, whose result is sliced back into
// a global axis; without it, the dimension is local on both arguments.
// BREAK-LABEL: ===== Logical Axes per Value
// BREAK-NEXT: %arg0 : [%[[X:[0-9]+]]] [%[[COL:[0-9]+]]]
// BREAK-NEXT: %arg1 : [%{{[0-9]+}}] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[X]]] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [a{{[0-9]+}}(unshardable)] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [%{{[0-9]+}}] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [%{{[0-9]+}}] [%[[COL]]]
// SPREAD-LABEL: ===== Logical Axes per Value
// SPREAD-NEXT: %arg0 : [%{{[0-9]+}}(unshardable)] [%{{[0-9]+}}]
// SPREAD-NEXT: %arg1 : [%{{[0-9]+}}(unshardable)] [%{{[0-9]+}}]
// IR-LABEL: module @concat_dimension
// IR-COUNT-2: distributed.Collective
// IR: stablehlo.concatenate
// IR: distributed.Collective
// NOBREAK-LABEL: module @concat_dimension
// NOBREAK-NOT: distributed.Collective
module @concat_dimension {
  func.func @main(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>) -> tensor<16x8xf32> {
    %e = stablehlo.exponential %x : tensor<8x8xf32>
    %c = stablehlo.concatenate %e, %y, dim = 0 : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<16x8xf32>
    %t = stablehlo.exponential %c : tensor<16x8xf32>
    return %t : tensor<16x8xf32>
  }
}

// -----

// The fft's transformed dimension is local. With the rule, it is gathered into
// the fft and sliced out of it into a fresh global axis; without it, the
// dimension is local from the argument on. The runs keep
// derive-operators off, so the fft keeps its base string instead of becoming
// a derivation unit.
// BREAK-LABEL: ===== Logical Axes per Value
// BREAK-NEXT: %arg0 : [%[[ROW:[0-9]+]]] [%[[COL:[0-9]+]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [%[[COL]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [a{{[0-9]+}}(unshardable)]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [%{{[0-9]+}}]
// BREAK-NEXT: %{{[0-9]+}} : [%[[ROW]]] [%{{[0-9]+}}]
// SPREAD-LABEL: ===== Logical Axes per Value
// SPREAD-NEXT: %arg0 : [%{{[0-9]+}}] [%{{[0-9]+}}(unshardable)]
// IR-LABEL: module @fft_dimension
// IR: distributed.Collective
// IR: stablehlo.fft
// IR: distributed.Collective
// NOBREAK-LABEL: module @fft_dimension
// NOBREAK-NOT: distributed.Collective
module @fft_dimension {
  func.func @main(%x: tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>> {
    %a = stablehlo.exponential %x : tensor<8x8xcomplex<f32>>
    %f = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
    %b = stablehlo.exponential %f : tensor<8x8xcomplex<f32>>
    return %b : tensor<8x8xcomplex<f32>>
  }
}

// -----

// The sort makes only the minor 8 of the reshaped dimension local. With the
// rule, the dimension splits: the major 8 stays one sharded axis from the
// argument through the sort, and only the minor piece breaks, gathered before
// the sort and sliced into a fresh global axis after it. Without it, the
// minor piece is local from the argument on.
// BREAK-LABEL: ===== Logical Axes per Value
// BREAK-NEXT: %arg0 : [%[[MAJOR:[0-9]+]], %[[MINOR:[0-9]+]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[MAJOR]], %[[MINOR]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[MAJOR]]] [%[[MINOR]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[MAJOR]]] [a{{[0-9]+}}(unshardable)]
// BREAK-NEXT: %{{[0-9]+}} : [%[[MAJOR]], %[[SORTED:[0-9]+]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[MAJOR]], %[[SORTED]]]
// BREAK-NEXT: %{{[0-9]+}} : [%[[MAJOR]], %[[SORTED]]]
// SPREAD-LABEL: ===== Logical Axes per Value
// SPREAD-NEXT: %arg0 : [%{{[0-9]+}}, %{{[0-9]+}}(unshardable)]
// IR-LABEL: module @sort_minor_of_reshaped
// IR: distributed.Collective
// IR: stablehlo.sort
// IR: distributed.Collective
// NOBREAK-LABEL: module @sort_minor_of_reshaped
// NOBREAK-NOT: distributed.Collective
module @sort_minor_of_reshaped {
  func.func @main(%x: tensor<64xf32>) -> tensor<64xf32> {
    %e = stablehlo.exponential %x : tensor<64xf32>
    %r = stablehlo.reshape %e : (tensor<64xf32>) -> tensor<8x8xf32>
    %s = "stablehlo.sort"(%r) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) {dimension = 1 : i64} : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %f = stablehlo.reshape %s : (tensor<8x8xf32>) -> tensor<64xf32>
    %t = stablehlo.exponential %f : tensor<64xf32>
    return %t : tensor<64xf32>
  }
}
