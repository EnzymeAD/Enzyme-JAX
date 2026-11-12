// RUN: enzymexlamlir-opt --verify-each --distributed-print-structure="chains=true" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-structure="chains=true constrain=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=CONSTRAIN

// A dft whose input dimension is two axes of 2 against an output axis of 4:
// the step's relayout pairs each 2 with half of the 4, so the 4 is cut into
// two factors, each in a chain with one of the 2s. Both factors are free, since
// no key edge holds them.
// CHECK-LABEL: remark: chains of dft
// CHECK: chains of block(array<i64: 1, 4>)
// CHECK-NEXT: link {{[0-9]+}}: [[[LEFT:d[0-9]+]]:2] <-> [[[WIDE:d[0-9]+]][2@2]]
// CHECK-NEXT: link {{[0-9]+}}: [[[RIGHT:d[0-9]+]]:2] <-> [[[WIDE]][2@1]]
// CHECK: chain [[[LEFT]]:2 [[WIDE]][2@2]]
// CHECK-NEXT: link {{[0-9]+}}: [[[LEFT]]:2] <-> [[[WIDE]][2@2]]
// CHECK-NEXT: anchor [[LEFT]] in axis 0
// CHECK-NEXT: free [[[WIDE]][2@2]]
// CHECK: chain [[[RIGHT]]:2 [[WIDE]][2@1]]
// CHECK-NEXT: link {{[0-9]+}}: [[[RIGHT]]:2] <-> [[[WIDE]][2@1]]
// CHECK-NEXT: anchor [[RIGHT]] in axis 1
// CHECK-NEXT: free [[[WIDE]][2@1]]
//
// With constrain, the anchored factor holds the key axis it covers and the
// free factor it is linked to stays unset.
// CONSTRAIN-LABEL: remark: chains of dft
// CONSTRAIN: anchor [[LEFT:d[0-9]+]] in axis 0 [[[LEFT_PIECES:.*]]]
// CONSTRAIN: assign [[LEFT]] [[[LEFT_PIECES]]]
// CONSTRAIN-NEXT: assign {{d[0-9]+\[2@2\]}} unset
func.func @term(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<2><2, 1>
  %pi = axis.product(%fi : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %aj = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<2><2, 1>
  %pj = axis.product(%fj : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %am = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %fm = axis.factor %am : !distributed.logical_mesh_axis<4><4, 1>
  %pm = axis.product(%fm : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %an = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %fn = axis.factor %an : !distributed.logical_mesh_axis<4><4, 1>
  %pn = axis.product(%fn : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %ao = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %fo = axis.factor %ao : !distributed.logical_mesh_axis<2><2, 1>
  %po = axis.product(%fo : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %ap = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %fp = axis.factor %ap : !distributed.logical_mesh_axis<2><2, 1>
  %pp = axis.product(%fp : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %x = distributed.Tensor axes(%fi : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %fj : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %fm : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<2>, %pj : !axis.factor_group<2>, %pm : !axis.factor_group<4>, %pn : !axis.factor_group<4>, %po : !axis.factor_group<2>, %pp : !axis.factor_group<2>) roles <([ij, k])->([l, mn]) {i=2, j=2, k=4, l=4, m=2, n=2}> : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fn : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %fo : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %fp : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}
