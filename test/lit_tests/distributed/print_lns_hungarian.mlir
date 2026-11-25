// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=4,1,3;2,0,5;3,2,2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SQUARE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=1,2;2,100" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GREEDY_TRAP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=5,1,4;1,6,2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RECTANGULAR
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=3,1,2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ONE_ROW
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=0,0;0,0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIED
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=1,2;3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RAGGED
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=1;2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TALL
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=1,x" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NOT_NUMBER
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="hungarian=;" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY

// The Hungarian solver on literal matrices; the module only has to build. Each
// RUN line is one case, named by its check prefix.

// hungarian_square: the optimum 1 + 2 + 2, one off each row's own minimum.
// SQUARE: remark: hungarian [1 0 2] total 5

// hungarian_greedy_trap: row 0 taking its cheapest column 0 would leave row 1
// column 1 at 100 (total 101); the optimum gives row 0 its dearer column.
// GREEDY_TRAP: remark: hungarian [1 0] total 4

// hungarian_rectangular: two rows over three columns, column 2 unused.
// RECTANGULAR: remark: hungarian [1 0] total 2

// hungarian_one_row: the row's cheapest column.
// ONE_ROW: remark: hungarian [1] total 1

// hungarian_tied: every assignment costs 0; either order is an optimum, as
// long as the two columns differ.
// TIED: remark: hungarian {{\[0 1\]|\[1 0\]}} total 0

// negative_hungarian_ragged: rows of different lengths.
// RAGGED: error: hungarian's row 1 has 1 entries, row 0 has 2

// negative_hungarian_more_rows: two rows cannot take distinct columns of one.
// TALL: error: hungarian's matrix has 2 rows, more than its 1 columns

// negative_hungarian_not_number: an entry that does not parse.
// NOT_NUMBER: error: hungarian's entry 'x' is not a finite number

// negative_hungarian_empty: a matrix of empty rows (an empty value leaves the
// option unset instead).
// EMPTY: error: hungarian's matrix is empty
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %0 : tensor<1x1xf32>
  }
}
