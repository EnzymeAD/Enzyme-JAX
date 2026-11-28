// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false "--shardy-to-distributed-pipeline=whole-program=true convert-shardy-breaks=true" --cse --canonicalize --distributed-print-plan-digits="schedule=true" %s -o /dev/null 2>&1 | FileCheck %s

// The section schedule's report on the order clustering gives: peak held bytes
// at global sizes, and each candidate edge's head start and tightness. Every
// tensor is 2x2xf32, 16 bytes. The pipeline needs the function to be @main, so
// each case's name is its module's.

// schedule_diamond: kernel 0 feeds the dot (kernel 1) directly and the final
// add (kernel 2) through a reshard of its transposed result. The dot must run
// between them, so that edge has a head start of 1 and is not tight; the dot's
// own reduction into the add is tight.
// CHECK: remark: schedule @main
// CHECK-DAG: edge 0 -> 2: head start 1{{$}}
// CHECK-DAG: edge 1 -> 2: head start 0 tight
module @schedule_diamond {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<2x2xf32>
    %1 = stablehlo.dot_general %0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %2 = stablehlo.transpose %0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
    %3 = stablehlo.reshape %2 : (tensor<2x2xf32>) -> tensor<4xf32>
    %4 = stablehlo.reshape %3 : (tensor<4xf32>) -> tensor<2x2xf32>
    %5 = stablehlo.add %1, %4 : tensor<2x2xf32>
    return %5 : tensor<2x2xf32>
  }
}

// -----

// schedule_chain: each dot reads the previous one's reduction, so no section
// can sit between any producer and its reader.
// CHECK: remark: schedule @main
// CHECK-NEXT: section 0: kernel
// CHECK-NEXT: section 1: kernel
// CHECK-NEXT: section 2: kernel
// CHECK-NEXT: edge 0 -> 1: head start 0 tight
// CHECK-NEXT: edge 1 -> 2: head start 0 tight
module @schedule_chain {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>, %arg2: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = stablehlo.dot_general %0, %arg2, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %2 = stablehlo.dot_general %1, %arg2, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    return %2 : tensor<2x2xf32>
  }
}

// -----

// schedule_two_readers: the add's result is read by the first dot (section 1)
// and the last (section 3), so it is held through section 2. There the
// arguments (32 B), the add's result, the first dot's and the second dot's
// are held: 80 B. Held only to its first reader, the peak would be 64 B.
// CHECK: remark: schedule @main: peak held 80 B
// CHECK-NEXT: section 0: kernel
// CHECK-NEXT: section 1: kernel
// CHECK-NEXT: section 2: kernel
// CHECK-NEXT: section 3: kernel
module @schedule_two_readers {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<2x2xf32>
    %1 = stablehlo.dot_general %0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %2 = stablehlo.dot_general %1, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %3 = stablehlo.dot_general %0, %2, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    return %3 : tensor<2x2xf32>
  }
}

// -----

// schedule_returned_result: the first dot's result is returned as well as read
// by the second, so it is held to the end. At section 2 the arguments (48 B),
// the first dot's result, the second's and the third's are held: 96 B. Held
// only to its last section reader, the peak would be 80 B.
// CHECK: remark: schedule @main: peak held 96 B
// CHECK-NEXT: section 0: kernel
// CHECK-NEXT: section 1: kernel
// CHECK-NEXT: section 2: kernel
module @schedule_returned_result {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>, %arg2: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = stablehlo.dot_general %0, %arg2, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %2 = stablehlo.dot_general %1, %arg2, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    return %2, %0 : tensor<2x2xf32>, tensor<2x2xf32>
  }
}

// -----

// schedule_input_edge: the reshard of %arg0 is a collective on a function
// argument, so its reader (section 1) has an input edge. The independent dot
// (section 0) comes before the reader and could also come after it, so the
// edge has a head start of 1 and is not tight.
// CHECK: remark: schedule @main: peak held 80 B
// CHECK-NEXT: section 0: kernel
// CHECK-NEXT: section 1: kernel
// CHECK-NEXT: edge input -> 1: head start 1{{$}}
module @schedule_input_edge {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%arg0: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %arg1: tensor<2x2xf32>, %arg2: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
    %0 = stablehlo.dot_general %arg1, %arg2, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = sdy.reshard %arg0 <@mesh, [{}, {"x"}]> : tensor<2x2xf32>
    %2 = stablehlo.negate %1 : tensor<2x2xf32>
    return %0, %2 : tensor<2x2xf32>, tensor<2x2xf32>
  }
}

// -----

// schedule_call: each call is a section of main, and a call's result counts
// at the callee's (global) result type. At section 1 the arguments (48 B) and
// both calls' results are held: 80 B.
// CHECK: remark: schedule @main: peak held 80 B
// CHECK-NEXT: section 0: call @layer
// CHECK-NEXT: section 1: call @layer
module @schedule_call {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func private @layer(%h: tensor<2x2xf32>, %w: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.dot_general %h, %w, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = stablehlo.add %h, %0 : tensor<2x2xf32>
    return %1 : tensor<2x2xf32>
  }
  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>, %arg2: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = call @layer(%arg0, %arg1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = call @layer(%0, %arg2) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    return %1 : tensor<2x2xf32>
  }
}
