// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=parallel_while_to_batched_scatter" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --auto-batching="parallel_while_max_nested_batch_size=4 parallel_while_min_chunk_size=2" | FileCheck %s --check-prefix=CHUNKED
// RUN: enzymexlamlir-opt %s --auto-batching="parallel_while_max_nested_batch_size=2 parallel_while_min_chunk_size=4" | FileCheck %s --check-prefix=UNCHUNKED
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=greedy_while_loop_batch_fission;while_elementwise_reduction_to_reduce;parallel_while_to_batched_scatter<2>" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=PRIORITY
// RUN: enzymexlamlir-opt %s --enzyme-hlo-unroll --auto-batching="parallel_while_max_nested_batch_size=4 parallel_while_min_chunk_size=2" | FileCheck %s --check-prefix=GUARDS

// A CSR transpose padded to its longest row: the nested loop runs to a
// trip count read from the data, the same for every row, so it keeps
// running over the batched rows.
// M = max_i off[i+1] - off[i]; for i: acc = 0; for k < M: j = off[i] + k;
// if j < off[i+1]: acc += x[idx[j]]; y[i] = acc
func.func @csr_padded(%off: tensor<9xi32>, %idx: tensor<40xi32>, %x: tensor<40xf64>, %y: tensor<8xf64>) -> tensor<8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %min = stablehlo.constant dense<-2147483648> : tensor<i32>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %lo = stablehlo.slice %off [0:8] : (tensor<9xi32>) -> tensor<8xi32>
  %hi = stablehlo.slice %off [1:9] : (tensor<9xi32>) -> tensor<8xi32>
  %len = stablehlo.subtract %hi, %lo : tensor<8xi32>
  %m = stablehlo.reduce(%len init: %min) applies stablehlo.maximum across dimensions = [0] : (tensor<8xi32>, tensor<i32>) -> tensor<i32>
  %m64 = stablehlo.convert %m : (tensor<i32>) -> tensor<i64>
  %0:2 = stablehlo.while(%i = %c0, %buf = %y) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %l = stablehlo.dynamic_slice %off, %i, sizes = [1] : (tensor<9xi32>, tensor<i64>) -> tensor<1xi32>
    %ls = stablehlo.reshape %l : (tensor<1xi32>) -> tensor<i32>
    %i1 = stablehlo.add %i, %c1 : tensor<i64>
    %h = stablehlo.dynamic_slice %off, %i1, sizes = [1] : (tensor<9xi32>, tensor<i64>) -> tensor<1xi32>
    %hs = stablehlo.reshape %h : (tensor<1xi32>) -> tensor<i32>
    %1:2 = stablehlo.while(%k = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
     cond {
      %c = stablehlo.compare LT, %k, %m64 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %k32 = stablehlo.convert %k : (tensor<i64>) -> tensor<i32>
      %j = stablehlo.add %ls, %k32 : tensor<i32>
      %in = stablehlo.compare LT, %j, %hs, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %j64 = stablehlo.convert %j : (tensor<i32>) -> tensor<i64>
      %jr = stablehlo.reshape %j64 : (tensor<i64>) -> tensor<1xi64>
      %col = "stablehlo.gather"(%idx, %jr) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0]>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<40xi32>, tensor<1xi64>) -> tensor<i32>
      %col64 = stablehlo.convert %col : (tensor<i32>) -> tensor<i64>
      %cr = stablehlo.reshape %col64 : (tensor<i64>) -> tensor<1xi64>
      %v = "stablehlo.gather"(%x, %cr) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0]>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<40xf64>, tensor<1xi64>) -> tensor<f64>
      %vm = stablehlo.select %in, %v, %zero : tensor<i1>, tensor<f64>
      %acc2 = stablehlo.add %acc, %vm : tensor<f64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %acc2 : tensor<i64>, tensor<f64>
    }
    %ir = stablehlo.reshape %i : (tensor<i64>) -> tensor<1xi64>
    %b2 = "stablehlo.scatter"(%buf, %ir, %1#1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
    ^bb0(%p: tensor<f64>, %q: tensor<f64>):
      stablehlo.return %q : tensor<f64>
    }) : (tensor<8xf64>, tensor<1xi64>, tensor<f64>) -> tensor<8xf64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %b2 : tensor<i64>, tensor<8xf64>
  }
  return %0#1 : tensor<8xf64>
}

// CHECK:  func.func @csr_padded(%arg0: tensor<9xi32>, %arg1: tensor<40xi32>, %arg2: tensor<40xf64>, %arg3: tensor<8xf64>) -> tensor<8xf64> {
// CHECK-NEXT:    %c = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT:    %c_1 = stablehlo.constant dense<-2147483648> : tensor<i32>
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [0:8] : (tensor<9xi32>) -> tensor<8xi32>
// CHECK-NEXT:    %1 = stablehlo.slice %arg0 [1:9] : (tensor<9xi32>) -> tensor<8xi32>
// CHECK-NEXT:    %2 = stablehlo.subtract %1, %0 : tensor<8xi32>
// CHECK-NEXT:    %3 = stablehlo.reduce(%2 init: %c_1) applies stablehlo.maximum across dimensions = [0] : (tensor<8xi32>, tensor<i32>) -> tensor<i32>
// CHECK-NEXT:    %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
// CHECK-NEXT:    %5 = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:    %6 = stablehlo.slice %arg0 [0:8] : (tensor<9xi32>) -> tensor<8xi32>
// CHECK-NEXT:    %7 = stablehlo.reshape %6 : (tensor<8xi32>) -> tensor<8x1xi32>
// CHECK-NEXT:    %8 = stablehlo.reshape %7 : (tensor<8x1xi32>) -> tensor<8xi32>
// CHECK-NEXT:    %9 = stablehlo.slice %arg0 [1:9] : (tensor<9xi32>) -> tensor<8xi32>
// CHECK-NEXT:    %10 = stablehlo.reshape %9 : (tensor<8xi32>) -> tensor<8x1xi32>
// CHECK-NEXT:    %11 = stablehlo.reshape %10 : (tensor<8x1xi32>) -> tensor<8xi32>
// CHECK-NEXT:    %12 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<8xf64>
// CHECK-NEXT:    %13:2 = stablehlo.while(%iterArg = %c, %iterArg_2 = %12) : tensor<i64>, tensor<8xf64>
// CHECK-NEXT:    cond {
// CHECK-NEXT:      %16 = stablehlo.compare LT, %iterArg, %4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:      stablehlo.return %16 : tensor<i1>
// CHECK-NEXT:    } do {
// CHECK-NEXT:      %16 = stablehlo.convert %iterArg : (tensor<i64>) -> tensor<i32>
// CHECK-NEXT:      %17 = stablehlo.broadcast_in_dim %16, dims = [] : (tensor<i32>) -> tensor<8xi32>
// CHECK-NEXT:      %18 = stablehlo.add %8, %17 : tensor<8xi32>
// CHECK-NEXT:      %19 = stablehlo.compare LT, %18, %11, SIGNED : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
// CHECK-NEXT:      %20 = stablehlo.convert %18 : (tensor<8xi32>) -> tensor<8xi64>
// CHECK-NEXT:      %21 = stablehlo.reshape %20 : (tensor<8xi64>) -> tensor<8x1xi64>
// CHECK-NEXT:      %22 = "stablehlo.gather"(%arg1, %21) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<40xi32>, tensor<8x1xi64>) -> tensor<8xi32>
// CHECK-NEXT:      %23 = stablehlo.convert %22 : (tensor<8xi32>) -> tensor<8xi64>
// CHECK-NEXT:      %24 = stablehlo.reshape %23 : (tensor<8xi64>) -> tensor<8x1xi64>
// CHECK-NEXT:      %25 = "stablehlo.gather"(%arg2, %24) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<40xf64>, tensor<8x1xi64>) -> tensor<8xf64>
// CHECK-NEXT:      %26 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<8xf64>
// CHECK-NEXT:      %27 = stablehlo.broadcast_in_dim %19, dims = [0] : (tensor<8xi1>) -> tensor<8xi1>
// CHECK-NEXT:      %28 = stablehlo.select %27, %25, %26 : tensor<8xi1>, tensor<8xf64>
// CHECK-NEXT:      %29 = stablehlo.add %iterArg_2, %28 : tensor<8xf64>
// CHECK-NEXT:      %30 = stablehlo.add %iterArg, %c_0 : tensor<i64>
// CHECK-NEXT:      stablehlo.return %30, %29 : tensor<i64>, tensor<8xf64>
// CHECK-NEXT:    }
// CHECK-NEXT:    %14 = stablehlo.reshape %5 : (tensor<8xi64>) -> tensor<8x1xi64>
// CHECK-NEXT:    %15 = "stablehlo.scatter"(%arg3, %14, %13#1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
// CHECK-NEXT:    ^bb0(%arg4: tensor<f64>, %arg5: tensor<f64>):
// CHECK-NEXT:      stablehlo.return %arg5 : tensor<f64>
// CHECK-NEXT:    }) : (tensor<8xf64>, tensor<8x1xi64>, tensor<8xf64>) -> tensor<8xf64>
// CHECK-NEXT:    return %15 : tensor<8xf64>
// CHECK-NEXT:  }

// Nested while loop with a batch-varying trip count (masked with any(cond) and
// select). Under --auto-batching with max_nested_batch_size=4, the 8-iter
// outer parallel loop is strip-mined into chunks of 4.
func.func @nested_data_dependent(%limits: tensor<8xi64>, %table: tensor<16xf64>, %y: tensor<8xf64>) -> tensor<8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %buf = %y) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<8xi64>, tensor<i64>) -> tensor<1xi64>
    %lim = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %1:2 = stablehlo.while(%k = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
     cond {
      %c = stablehlo.compare LT, %k, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %v_s = stablehlo.dynamic_slice %table, %k, sizes = [1] : (tensor<16xf64>, tensor<i64>) -> tensor<1xf64>
      %v = stablehlo.reshape %v_s : (tensor<1xf64>) -> tensor<f64>
      %acc2 = stablehlo.add %acc, %v : tensor<f64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %acc2 : tensor<i64>, tensor<f64>
    }
    %ir = stablehlo.reshape %i : (tensor<i64>) -> tensor<1xi64>
    %b2 = "stablehlo.scatter"(%buf, %ir, %1#1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
    ^bb0(%p: tensor<f64>, %q: tensor<f64>):
      stablehlo.return %q : tensor<f64>
    }) : (tensor<8xf64>, tensor<1xi64>, tensor<f64>) -> tensor<8xf64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %b2 : tensor<i64>, tensor<8xf64>
  }
  return %0#1 : tensor<8xf64>
}

// CHECK-LABEL: func.func @nested_data_dependent(
// CHECK: %[[INIT_MASK:.+]] = stablehlo.compare LT, %{{.+}}, %{{.+}} : (tensor<8xi64>, tensor<8xi64>) -> tensor<8xi1>
// CHECK: stablehlo.while(%[[ITER0:.+]] = %{{.+}}, %[[ITER1:.+]] = %{{.+}}, %[[MASK:.+]] = %[[INIT_MASK]]) : tensor<8xi64>, tensor<8xf64>, tensor<8xi1>
// CHECK-NEXT: cond {
// CHECK-NEXT: %[[ANY:.+]] = stablehlo.reduce(%[[MASK]] init: %{{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<8xi1>, tensor<i1>) -> tensor<i1>
// CHECK-NEXT: stablehlo.return %[[ANY]] : tensor<i1>
// CHECK-NEXT: } do {
// CHECK: stablehlo.select %[[MASK]], %{{.+}}, %[[ITER0]] : tensor<8xi1>, tensor<8xi64>
// CHECK: stablehlo.select %[[MASK]], %{{.+}}, %[[ITER1]] : tensor<8xi1>, tensor<8xf64>
// CHECK: %[[NEXT_MASK:.+]] = stablehlo.compare LT, %{{.+}}, %{{.+}} : (tensor<8xi64>, tensor<8xi64>) -> tensor<8xi1>
// CHECK: stablehlo.return %{{.+}}, %{{.+}}, %[[NEXT_MASK]] : tensor<8xi64>, tensor<8xf64>, tensor<8xi1>

// CHUNKED-LABEL: func.func @nested_data_dependent(
// CHUNKED:       %[[STRIDE4:.+]] = stablehlo.constant dense<4> : tensor<i64>
// CHUNKED:       stablehlo.while(%[[OUTER_IV:.+]] = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<8xf64> attributes {enzymexla.no_loop_materialization}
// CHUNKED:       stablehlo.iota dim = 0 : tensor<4xi64>
// CHUNKED:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<4xi64>, tensor<4xf64>, tensor<4xi1>
// CHUNKED:       stablehlo.add %[[OUTER_IV]], %[[STRIDE4]] : tensor<i64>

// UNCHUNKED-LABEL: func.func @nested_data_dependent(
// UNCHUNKED-NOT:   enzymexla.no_loop_materialization
// UNCHUNKED:       stablehlo.iota dim = 0 : tensor<8xi64>
// UNCHUNKED:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<8xi64>, tensor<8xf64>, tensor<8xi1>

// Doubly-nested masked while loop (activeMask ANDed with inner condition) with
// a rank-2 carried tensor (requiring broadcast_in_dim of the 1D lane mask).
func.func @nested_double_masked_and_rank2(%limits: tensor<4xi64>, %y: tensor<4x2xf64>) -> tensor<4x2xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %ones = stablehlo.constant dense<1.0> : tensor<2xf64>
  %zeros = stablehlo.constant dense<0.0> : tensor<2xf64>
  %0:2 = stablehlo.while(%i = %c0, %buf = %y) : tensor<i64>, tensor<4x2xf64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<4xi64>, tensor<i64>) -> tensor<1xi64>
    %lim = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %1:2 = stablehlo.while(%j = %c0, %vec = %zeros) : tensor<i64>, tensor<2xf64>
     cond {
      %cj = stablehlo.compare LT, %j, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cj : tensor<i1>
    } do {
      %2:2 = stablehlo.while(%k = %c0, %inner = %vec) : tensor<i64>, tensor<2xf64>
       cond {
        %ck = stablehlo.compare LT, %k, %j : (tensor<i64>, tensor<i64>) -> tensor<i1>
        stablehlo.return %ck : tensor<i1>
      } do {
        %inner2 = stablehlo.add %inner, %ones : tensor<2xf64>
        %kn = stablehlo.add %k, %c1 : tensor<i64>
        stablehlo.return %kn, %inner2 : tensor<i64>, tensor<2xf64>
      }
      %jn = stablehlo.add %j, %c1 : tensor<i64>
      stablehlo.return %jn, %2#1 : tensor<i64>, tensor<2xf64>
    }
    %ir = stablehlo.reshape %i : (tensor<i64>) -> tensor<1xi64>
    %b2 = "stablehlo.scatter"(%buf, %ir, %1#1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
    ^bb0(%p: tensor<f64>, %q: tensor<f64>):
      stablehlo.return %q : tensor<f64>
    }) : (tensor<4x2xf64>, tensor<1xi64>, tensor<2xf64>) -> tensor<4x2xf64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %b2 : tensor<i64>, tensor<4x2xf64>
  }
  return %0#1 : tensor<4x2xf64>
}

// CHECK-LABEL: func.func @nested_double_masked_and_rank2(
// CHECK:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<4xi64>, tensor<4x2xf64>, tensor<4xi1>
// CHECK:       stablehlo.and %{{.+}}, %{{.+}} : tensor<4xi1>
// CHECK:       stablehlo.broadcast_in_dim %{{.+}}, dims = [0] : (tensor<4xi1>) -> tensor<4x2xi1>
// CHECK:       stablehlo.select %{{.+}}, %{{.+}}, %{{.+}} : tensor<4x2xi1>, tensor<4x2xf64>

// Prime trip count (7 > maxChunk=4): chunks by 4 and peels the remaining 3
// iterations into a trailing epilogue.
func.func @nested_chunked_prime_remainder(%limits: tensor<7xi64>, %y: tensor<7xf64>) -> tensor<7xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c7 = stablehlo.constant dense<7> : tensor<i64>
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %buf = %y) : tensor<i64>, tensor<7xf64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c7 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<7xi64>, tensor<i64>) -> tensor<1xi64>
    %lim = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %1:2 = stablehlo.while(%k = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
     cond {
      %c = stablehlo.compare LT, %k, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %acc2 = stablehlo.add %acc, %one : tensor<f64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %acc2 : tensor<i64>, tensor<f64>
    }
    %ir = stablehlo.reshape %i : (tensor<i64>) -> tensor<1xi64>
    %b2 = "stablehlo.scatter"(%buf, %ir, %1#1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
    ^bb0(%p: tensor<f64>, %q: tensor<f64>):
      stablehlo.return %q : tensor<f64>
    }) : (tensor<7xf64>, tensor<1xi64>, tensor<f64>) -> tensor<7xf64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %b2 : tensor<i64>, tensor<7xf64>
  }
  return %0#1 : tensor<7xf64>
}

// CHUNKED-LABEL: func.func @nested_chunked_prime_remainder(
// CHUNKED-DAG:   %[[MAIN_LIM:.+]] = stablehlo.constant dense<4> : tensor<i64>
// CHUNKED-DAG:   %[[REM_OFF:.+]] = stablehlo.constant dense<4> : tensor<3xi64>
// CHUNKED:       stablehlo.while(%[[IV:.+]] = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<7xf64> attributes {enzymexla.no_loop_materialization}
// CHUNKED:       cond {
// CHUNKED:         stablehlo.compare LT, %{{.+}}, %[[MAIN_LIM]] : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHUNKED:       } do {
// CHUNKED:         stablehlo.iota dim = 0 : tensor<4xi64>
// CHUNKED:         stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<4xi64>, tensor<4xf64>, tensor<4xi1>
// CHUNKED:         stablehlo.add %[[IV]], %[[MAIN_LIM]] : tensor<i64>
// CHUNKED:       }
// CHUNKED:       %[[REM_IOTA:.+]] = stablehlo.iota dim = 0 : tensor<3xi64>
// CHUNKED:       stablehlo.add %[[REM_IOTA]], %[[REM_OFF]] : tensor<3xi64>
// CHUNKED:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<3xi64>, tensor<3xf64>, tensor<3xi1>

// Chunked reduction with non-zero start (2) and non-unit step (3): 8 iters
// split into chunks of 4 with outer IV stride 12.
func.func @nested_chunked_reduction_strided(%limits: tensor<32xi64>) -> tensor<f64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c26 = stablehlo.constant dense<26> : tensor<i64>
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c2, %sum = %zero) : tensor<i64>, tensor<f64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c26 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<32xi64>, tensor<i64>) -> tensor<1xi64>
    %lim = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %1:2 = stablehlo.while(%k = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
     cond {
      %c = stablehlo.compare LT, %k, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %acc2 = stablehlo.add %acc, %one : tensor<f64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %acc2 : tensor<i64>, tensor<f64>
    }
    %sum2 = stablehlo.add %sum, %1#1 : tensor<f64>
    %in2 = stablehlo.add %i, %c3 : tensor<i64>
    stablehlo.return %in2, %sum2 : tensor<i64>, tensor<f64>
  }
  return %0#1 : tensor<f64>
}

// CHUNKED-LABEL: func.func @nested_chunked_reduction_strided(
// CHUNKED:       %[[STRIDE12:.+]] = stablehlo.constant dense<12> : tensor<i64>
// CHUNKED:       stablehlo.while(%[[IV:.+]] = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<f64> attributes {enzymexla.no_loop_materialization}
// CHUNKED:       stablehlo.iota dim = 0 : tensor<4xi64>
// CHUNKED:       stablehlo.multiply %{{.+}}, %{{.+}} : tensor<4xi64>
// CHUNKED:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<4xi64>, tensor<4xf64>, tensor<4xi1>
// CHUNKED:       stablehlo.reduce(%{{.+}} init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
// CHUNKED:       stablehlo.add %[[IV]], %[[STRIDE12]] : tensor<i64>

// Priority test: pre-loop arithmetic past dynamic_slice/reshape also matches
// GreedyWhileLoopBatchFission, but ParallelWhileToBatchedScatter has higher
// benefit so it eliminates the outer parallel loop in the transform pipeline.
func.func @priority_over_fission(%limits: tensor<8xi64>, %y: tensor<8xf64>) -> tensor<8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %buf = %y) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<8xi64>, tensor<i64>) -> tensor<1xi64>
    %lim_r = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %lim = stablehlo.add %lim_r, %c1 : tensor<i64>
    %1:2 = stablehlo.while(%k = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
     cond {
      %c = stablehlo.compare LT, %k, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %acc2 = stablehlo.add %acc, %one : tensor<f64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %acc2 : tensor<i64>, tensor<f64>
    }
    %ir = stablehlo.reshape %i : (tensor<i64>) -> tensor<1xi64>
    %b2 = "stablehlo.scatter"(%buf, %ir, %1#1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
    ^bb0(%p: tensor<f64>, %q: tensor<f64>):
      stablehlo.return %q : tensor<f64>
    }) : (tensor<8xf64>, tensor<1xi64>, tensor<f64>) -> tensor<8xf64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %b2 : tensor<i64>, tensor<8xf64>
  }
  return %0#1 : tensor<8xf64>
}

// PRIORITY-LABEL: func.func @priority_over_fission(
// PRIORITY-NOT:   enzymexla.parallel
// PRIORITY:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<8xi64>, tensor<8xf64>, tensor<8xi1>

// Negative test + fallback: data-dependent nested while carrying a chainRoot
// buffer is rejected by ParallelWhileToBatchedScatter, allowing
// GreedyWhileLoopBatchFission to still hoist pre-loop arithmetic as fallback.
func.func @nested_masked_reject_chain_root(%limits: tensor<8xi64>, %y: tensor<8xf64>) -> tensor<8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %buf = %y) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<8xi64>, tensor<i64>) -> tensor<1xi64>
    %lim_r = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %lim = stablehlo.add %lim_r, %c1 : tensor<i64>
    %1:2 = stablehlo.while(%k = %c0, %b = %buf) : tensor<i64>, tensor<8xf64>
     cond {
      %c = stablehlo.compare LT, %k, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %kr = stablehlo.reshape %k : (tensor<i64>) -> tensor<1xi64>
      %b2 = "stablehlo.scatter"(%b, %kr, %one) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
      ^bb0(%p: tensor<f64>, %q: tensor<f64>):
        stablehlo.return %q : tensor<f64>
      }) : (tensor<8xf64>, tensor<1xi64>, tensor<f64>) -> tensor<8xf64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %b2 : tensor<i64>, tensor<8xf64>
    }
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %1#1 : tensor<i64>, tensor<8xf64>
  }
  return %0#1 : tensor<8xf64>
}

// CHECK-LABEL: func.func @nested_masked_reject_chain_root(
// CHECK:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}

// PRIORITY-LABEL: func.func @nested_masked_reject_chain_root(
// PRIORITY:       stablehlo.add %{{.+}}, %{{.+}} : tensor<8xi64>
// PRIORITY:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}

// Negative test: data-dependent nested while carrying a dynamically shaped
// tensor is rejected cleanly.
func.func @nested_masked_reject_dynamic_shape(%limits: tensor<4xi64>, %dyn: tensor<?xf64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %0:2 = stablehlo.while(%i = %c0, %buf = %y) : tensor<i64>, tensor<4xf64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<4xi64>, tensor<i64>) -> tensor<1xi64>
    %lim = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %1:2 = stablehlo.while(%k = %c0, %d = %dyn) : tensor<i64>, tensor<?xf64>
     cond {
      %c = stablehlo.compare LT, %k, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %d2 = stablehlo.add %d, %d : tensor<?xf64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %d2 : tensor<i64>, tensor<?xf64>
    }
    %elem_s = stablehlo.dynamic_slice %1#1, %c0, sizes = [1] : (tensor<?xf64>, tensor<i64>) -> tensor<1xf64>
    %elem = stablehlo.reshape %elem_s : (tensor<1xf64>) -> tensor<f64>
    %ir = stablehlo.reshape %i : (tensor<i64>) -> tensor<1xi64>
    %b2 = "stablehlo.scatter"(%buf, %ir, %elem) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
    ^bb0(%p: tensor<f64>, %q: tensor<f64>):
      stablehlo.return %q : tensor<f64>
    }) : (tensor<4xf64>, tensor<1xi64>, tensor<f64>) -> tensor<4xf64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %b2 : tensor<i64>, tensor<4xf64>
  }
  return %0#1 : tensor<4xf64>
}

// CHECK-LABEL: func.func @nested_masked_reject_dynamic_shape(
// CHECK:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<4xf64> attributes {enzymexla.parallel}

// Strided prime-remainder reduction (start=2, step=3, 7 iters, limit=23)
// returning both exit IV and reduced sum. With maxChunk=4: mainLimit=14,
// outer stride=12, remStartOffset=14, epilogue reduction initialized from the
// chunk loop result, and exit IV=23.
func.func @nested_chunked_prime_remainder_reduction_strided(%limits: tensor<32xi64>) -> (tensor<i64>, tensor<f64>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c23 = stablehlo.constant dense<23> : tensor<i64>
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c2, %sum = %zero) : tensor<i64>, tensor<f64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c23 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<32xi64>, tensor<i64>) -> tensor<1xi64>
    %lim = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %1:2 = stablehlo.while(%k = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
     cond {
      %c = stablehlo.compare LT, %k, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %acc2 = stablehlo.add %acc, %one : tensor<f64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %acc2 : tensor<i64>, tensor<f64>
    }
    %sum2 = stablehlo.add %sum, %1#1 : tensor<f64>
    %in2 = stablehlo.add %i, %c3 : tensor<i64>
    stablehlo.return %in2, %sum2 : tensor<i64>, tensor<f64>
  }
  return %0#0, %0#1 : tensor<i64>, tensor<f64>
}

// CHUNKED-LABEL: func.func @nested_chunked_prime_remainder_reduction_strided(
// CHUNKED-DAG:   %[[STEP3_4:.+]] = stablehlo.constant dense<3> : tensor<4xi64>
// CHUNKED-DAG:   %[[STEP3_3:.+]] = stablehlo.constant dense<3> : tensor<3xi64>
// CHUNKED-DAG:   %[[MAIN_LIM14:.+]] = stablehlo.constant dense<14> : tensor<i64>
// CHUNKED-DAG:   %[[STRIDE12:.+]] = stablehlo.constant dense<12> : tensor<i64>
// CHUNKED-DAG:   %[[REM_OFF14:.+]] = stablehlo.constant dense<14> : tensor<3xi64>
// CHUNKED-DAG:   %[[EXIT23:.+]] = stablehlo.constant dense<23> : tensor<i64>
// CHUNKED:       %[[OUTER:.+]]:2 = stablehlo.while(%[[IV:.+]] = %{{.+}}, %[[SUM:.+]] = %{{.+}}) : tensor<i64>, tensor<f64> attributes {enzymexla.no_loop_materialization}
// CHUNKED:       cond {
// CHUNKED:         stablehlo.compare LT, %{{.+}}, %[[MAIN_LIM14]] : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHUNKED:       } do {
// CHUNKED:         %[[IOTA4:.+]] = stablehlo.iota dim = 0 : tensor<4xi64>
// CHUNKED:         stablehlo.multiply %[[IOTA4]], %[[STEP3_4]] : tensor<4xi64>
// CHUNKED:         %[[CHUNK_RED:.+]] = stablehlo.reduce(%{{.+}} init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
// CHUNKED:         stablehlo.add %[[SUM]], %[[CHUNK_RED]] : tensor<f64>
// CHUNKED:         stablehlo.add %[[IV]], %[[STRIDE12]] : tensor<i64>
// CHUNKED:       }
// CHUNKED:       %[[IOTA3:.+]] = stablehlo.iota dim = 0 : tensor<3xi64>
// CHUNKED:       %[[MUL3:.+]] = stablehlo.multiply %[[IOTA3]], %[[STEP3_3]] : tensor<3xi64>
// CHUNKED:       stablehlo.add %[[MUL3]], %[[REM_OFF14]] : tensor<3xi64>
// CHUNKED:       %[[REM_RED:.+]] = stablehlo.reduce(%{{.+}} init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<3xf64>, tensor<f64>) -> tensor<f64>
// CHUNKED:       %[[FINAL_SUM:.+]] = stablehlo.add %[[OUTER]]#1, %[[REM_RED]] : tensor<f64>
// CHUNKED:       return %[[EXIT23]], %[[FINAL_SUM]] : tensor<i64>, tensor<f64>

// Priority test: an elementwise reduction loop tagged enzymexla.parallel also
// matches WhileElementwiseReductionToReduce, but
// ParallelWhileToBatchedScatter<2> runs first in the transform pipeline.
func.func @priority_over_reduction(%x: tensor<8xf64>) -> tensor<f64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %sum = %zero) : tensor<i64>, tensor<f64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %v_s = stablehlo.dynamic_slice %x, %i, sizes = [1] : (tensor<8xf64>, tensor<i64>) -> tensor<1xf64>
    %v = stablehlo.reshape %v_s : (tensor<1xf64>) -> tensor<f64>
    %sum2 = stablehlo.add %sum, %v : tensor<f64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %sum2 : tensor<i64>, tensor<f64>
  }
  return %0#1 : tensor<f64>
}

// PRIORITY-LABEL: func.func @priority_over_reduction(
// PRIORITY-NOT:   stablehlo.while
// PRIORITY:       stablehlo.broadcast_in_dim %{{.+}}, dims = [] : (tensor<f64>) -> tensor<8xf64>
// PRIORITY:       stablehlo.add %{{.+}}, %{{.+}} : tensor<8xf64>
// PRIORITY:       stablehlo.reduce(%{{.+}} init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf64>, tensor<f64>) -> tensor<f64>
// PRIORITY:       return %{{.+}} : tensor<f64>

// Batched capture inside a nested region of condBlock: condBlock.walk must
// detect the batched capture so the nested loop is not misclassified as
// uniform.
func.func @nested_cond_nested_region_capture(%limits: tensor<4xi64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %c0_1d = stablehlo.constant dense<0> : tensor<1xi64>
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %buf = %y) : tensor<i64>, tensor<4xf64> attributes {enzymexla.parallel}
   cond {
    %c = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<4xi64>, tensor<i64>) -> tensor<1xi64>
    %lim = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
    %1:2 = stablehlo.while(%k = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
     cond {
      %red = stablehlo.reduce(%c0_1d init: %c0) across dimensions = [0] : (tensor<1xi64>, tensor<i64>) -> tensor<i64>
       reducer(%a: tensor<i64>, %b: tensor<i64>) {
        %s = stablehlo.add %a, %lim : tensor<i64>
        stablehlo.return %s : tensor<i64>
      }
      %c = stablehlo.compare LT, %k, %red : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %acc2 = stablehlo.add %acc, %one : tensor<f64>
      %kn = stablehlo.add %k, %c1 : tensor<i64>
      stablehlo.return %kn, %acc2 : tensor<i64>, tensor<f64>
    }
    %ir = stablehlo.reshape %i : (tensor<i64>) -> tensor<1xi64>
    %b2 = "stablehlo.scatter"(%buf, %ir, %1#1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
    ^bb0(%p: tensor<f64>, %q: tensor<f64>):
      stablehlo.return %q : tensor<f64>
    }) : (tensor<4xf64>, tensor<1xi64>, tensor<f64>) -> tensor<4xf64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %b2 : tensor<i64>, tensor<4xf64>
  }
  return %0#1 : tensor<4xf64>
}

// CHECK-LABEL: func.func @nested_cond_nested_region_capture(
// CHECK:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<4xf64> attributes {enzymexla.parallel}

// Guard test: EnzymeHLOUnroll, GreedyWhileLoopBatchFission, and
// WhileElementwiseReductionToReduce must skip a loop carrying
// enzymexla.no_loop_materialization.
func.func @guard_no_materialization_direct(%x: tensor<4xf64>) -> tensor<f64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %sum = %zero) : tensor<i64>, tensor<f64> attributes {enzymexla.no_loop_materialization}
   cond {
    %c = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %v_s = stablehlo.dynamic_slice %x, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %v = stablehlo.reshape %v_s : (tensor<1xf64>) -> tensor<f64>
    %v2 = stablehlo.add %v, %v : tensor<f64>
    %sum2 = stablehlo.add %sum, %v2 : tensor<f64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %sum2 : tensor<i64>, tensor<f64>
  }
  return %0#1 : tensor<f64>
}

// GUARDS-LABEL: func.func @guard_no_materialization_direct(
// GUARDS-NOT:   stablehlo.reduce
// GUARDS:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<f64> attributes {enzymexla.no_loop_materialization}

// Guard test: EnzymeHLOUnroll, GreedyWhileLoopBatchFission, and
// WhileElementwiseReductionToReduce must also skip an outer loop enclosing a
// loop marked enzymexla.no_loop_materialization.
func.func @guard_no_materialization_enclosing(%x: tensor<4xf64>) -> tensor<f64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %sum = %zero) : tensor<i64>, tensor<f64>
   cond {
    %c = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %v_s = stablehlo.dynamic_slice %x, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %v = stablehlo.reshape %v_s : (tensor<1xf64>) -> tensor<f64>
    %1:2 = stablehlo.while(%j = %c0, %acc = %zero) : tensor<i64>, tensor<f64> attributes {enzymexla.no_loop_materialization}
     cond {
      %cj = stablehlo.compare LT, %j, %c2 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cj : tensor<i1>
    } do {
      %acc2 = stablehlo.add %acc, %v : tensor<f64>
      %jn = stablehlo.add %j, %c1 : tensor<i64>
      stablehlo.return %jn, %acc2 : tensor<i64>, tensor<f64>
    }
    %sum2 = stablehlo.add %sum, %1#1 : tensor<f64>
    %in2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %in2, %sum2 : tensor<i64>, tensor<f64>
  }
  return %0#1 : tensor<f64>
}

// GUARDS-LABEL: func.func @guard_no_materialization_enclosing(
// GUARDS-NOT:   stablehlo.reduce
// GUARDS:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<f64>
// GUARDS:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<f64> attributes {enzymexla.no_loop_materialization}

// 2D nested parallel loop guard: under bottom-up rewriting with maxChunk=4,
// the inner 8-iter parallel loop strip-mines into chunks of 4 tagged
// enzymexla.no_loop_materialization; the enclosing parallel loop must not
// re-batch across it or strip its guard attribute.
func.func @nested_2d_parallel_chunk_guard(%limits: tensor<8xi64>, %y: tensor<8xf64>) -> tensor<8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %outer:2 = stablehlo.while(%o = %c0, %obuf = %y) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}
   cond {
    %co = stablehlo.compare LT, %o, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %co : tensor<i1>
  } do {
    %inner:2 = stablehlo.while(%i = %c0, %buf = %obuf) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}
     cond {
      %ci = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %ci : tensor<i1>
    } do {
      %lim_s = stablehlo.dynamic_slice %limits, %i, sizes = [1] : (tensor<8xi64>, tensor<i64>) -> tensor<1xi64>
      %lim = stablehlo.reshape %lim_s : (tensor<1xi64>) -> tensor<i64>
      %1:2 = stablehlo.while(%k = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
       cond {
        %ck = stablehlo.compare LT, %k, %lim : (tensor<i64>, tensor<i64>) -> tensor<i1>
        stablehlo.return %ck : tensor<i1>
      } do {
        %acc2 = stablehlo.add %acc, %one : tensor<f64>
        %kn = stablehlo.add %k, %c1 : tensor<i64>
        stablehlo.return %kn, %acc2 : tensor<i64>, tensor<f64>
      }
      %ir = stablehlo.reshape %i : (tensor<i64>) -> tensor<1xi64>
      %b2 = "stablehlo.scatter"(%buf, %ir, %1#1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = true}> ({
      ^bb0(%p: tensor<f64>, %q: tensor<f64>):
        stablehlo.return %q : tensor<f64>
      }) : (tensor<8xf64>, tensor<1xi64>, tensor<f64>) -> tensor<8xf64>
      %in2 = stablehlo.add %i, %c1 : tensor<i64>
      stablehlo.return %in2, %b2 : tensor<i64>, tensor<8xf64>
    }
    %on2 = stablehlo.add %o, %c1 : tensor<i64>
    stablehlo.return %on2, %inner#1 : tensor<i64>, tensor<8xf64>
  }
  return %outer#1 : tensor<8xf64>
}

// CHUNKED-LABEL: func.func @nested_2d_parallel_chunk_guard(
// CHUNKED:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<8xf64> attributes {enzymexla.parallel}
// CHUNKED:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<i64>, tensor<8xf64> attributes {enzymexla.no_loop_materialization}
// CHUNKED:       stablehlo.iota dim = 0 : tensor<4xi64>
// CHUNKED:       stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : tensor<4xi64>, tensor<4xf64>, tensor<4xi1>
