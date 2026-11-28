// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price holdings=0,1;-,-;0,1 dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRICE
// RUN: ls %t.dir | count 4
// RUN: cat %t.dir/*.mlir | FileCheck %s --check-prefix=MODULES

// A 2-D stencil with both dimensions held on a 2x2 mesh gathers each
// dimension's halos in turn, so its lowering is cut at two collectives into
// four kernel modules (dumped in no fixed order):
// - before the first, the dimension-0 slabs cut from the tile;
// - between them, the dimension-0 halos, which decode the partition id into
//   the dimension-0 coordinate, and the dimension-1 slabs of the grown tile;
// - after the second, the work that reads no gathered halo: the dimension-1
//   halo indices, the reshaped filter and the boundary mask;
// - then the dimension-1 halos and the convolutions.
// Each op joins the latest run its users allow: the dimension-1 coordinate is
// decoded after the second collective, from the converted id the middle run
// passes on, and no constant is passed between runs, each run having its own
// copies.
// PRICE: term 0 stencil cost {{[0-9.]+}}
// PRICE-COUNT-2: part collective
// PRICE: total
// MODULES-DAG: func.func @kernel(%{{.*}}: tensor<8x8xf32>) -> (tensor<1x1x8x8xf32>, tensor<1x4x8xf32>)
// MODULES-DAG: func.func @kernel(%{{.*}}: tensor<2x4x8xf32>, %{{.*}}: tensor<1x1x8x8xf32>, %{{.*}}: tensor<ui32>) -> (tensor<i64>, tensor<1xi64>, tensor<1x1x12x8xf32>, tensor<1x4x12xf32>)
// MODULES-DAG: func.func @kernel(%{{.*}}: tensor<i64>, %{{.*}}: tensor<3x3xf32>, %{{.*}}: tensor<1xi64>) -> (tensor<1x1xi64>, tensor<1x1xi64>, tensor<3x3x1x1xf32>, tensor<1x10x10x1xi1>)
// MODULES-DAG: func.func @kernel(%{{.*}}: tensor<2x4x12xf32>, %{{.*}}: tensor<1x1xi64>, %{{.*}}: tensor<1x1xi64>, %{{.*}}: tensor<1x1x12x8xf32>, %{{.*}}: tensor<3x3x1x1xf32>, %{{.*}}: tensor<1x10x10x1xi1>) -> tensor<8x8xf32>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @stencil_both_held(%a: tensor<16x16xf32>, %k: tensor<3x3xf32>) -> tensor<16x16xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=16, j=16, k=3, l=3}> params {radius = 1, steps = 2} : (tensor<16x16xf32>, tensor<3x3xf32>) -> tensor<16x16xf32>
  return %0 : tensor<16x16xf32>
}
