// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price holdings=1;1 dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRICE
// RUN: ls %t.dir | count 1
// RUN: cat %t.dir/*.mlir | FileCheck %s --check-prefix=MODULE
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price holdings=-;-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOCAL

// A term is priced through its lowering, its local ops as one kernel module:
// a sort of 8 with its flip digit held prices the sort, the reverse of the odd
// rows and the select together, in the one module it dumps.
// PRICE: term 0 sort cost {{[0-9.]+}}
// PRICE-NOT: part collective
// PRICE: total
// MODULE: func.func @kernel(
// MODULE: "stablehlo.sort"
// MODULE: stablehlo.reverse
// MODULE: stablehlo.select
// MODULE-NOT: func.func

// With nothing held, the sort transposes the flip digit ahead of the sorted
// ones and back. The transpose back reads the select (through a reshape) and
// goes to the term's output, so it is fused; the first feeds the sort and
// stays priced.
// LOCAL: term 0 sort cost {{[0-9.]+}} fused transposes 1{{$}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @sort_flip_held(%a: tensor<8x2xf32>) -> tensor<8x2xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i, j])->([i, j]) {i=8, j=2}> params {flip_dimensions = 1} : (tensor<8x2xf32>) -> tensor<8x2xf32>
  return %0 : tensor<8x2xf32>
}
