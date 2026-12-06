// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-compute-cost %s -o /dev/null

// distributed-print-compute-cost prices a solver custom call by its routine's
// operation count per problem, times the batch, and 4x on complex elements
// (ComputeCost.h). The mesh's device_flops is 1 flop per ns and its
// device_mem_bandwidth 100 bytes per ns, so every call below is flop-bound and
// its time in ns is its flop count:
//   ssyevd 2x8x8, eigenvectors:     2 * 4 * 8^3            = 4096
//   ssyevd 2x6x6, mode 'N':         2 * 4/3 * 6^3          = 576
//   cheevd 8x8 complex:             4 * 4 * 8^3            = 8192
//   cusolver potrf 2x6x6:           2 * 6^3 / 3            = 144
//   getrf 6x3:                      6 * 3^2 - 3^3 / 3      = 45
//   geqrf 6x3:                      2 * 6 * 3^2 - 2/3 3^3  = 90
//   orgqr 6x3, 3 reflectors:        4*6*3*3 - 2*9*9 + 4/3 27 = 90
//   trsm 2x4x4 against 2x4x3:       24 * 4                 = 96
//   gtsv 2x5 diagonals, 2x5x3 rhs:  8 * 30                 = 240
// A custom call of any other target is priced by its bytes alone, also when
// JAX marks it batched (num_batch_dims).
// Total = 13569, and the unknown call adds 32 bytes at 100 bytes per ns.

// expected-remark @below {{compute cost: total=13569.3 over 1 kernels, 10 ops (unknown: 1, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e11}

  func.func @main(%e: tensor<2x8x8xf32>, %v: tensor<2x6x6xf32>, %h: tensor<8x8xcomplex<f32>>, %r: tensor<6x3xf32>, %t: tensor<2x4x4xf32>, %b: tensor<2x4x3xf32>, %d: tensor<2x5xf32>, %y: tensor<2x5x3xf32>, %u: tensor<4xf32>) -> tensor<2x4x3xf32> {
    %o = distributed.DistributedKernel (%e : tensor<2x8x8xf32>, %v : tensor<2x6x6xf32>, %h : tensor<8x8xcomplex<f32>>, %r : tensor<6x3xf32>, %t : tensor<2x4x4xf32>, %b : tensor<2x4x3xf32>, %d : tensor<2x5xf32>, %y : tensor<2x5x3xf32>, %u : tensor<4xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<2x4x3xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%xe: tensor<2x8x8xf32>, %xv: tensor<2x6x6xf32>, %xh: tensor<8x8xcomplex<f32>>, %xr: tensor<6x3xf32>, %xt: tensor<2x4x4xf32>, %xb: tensor<2x4x3xf32>, %xd: tensor<2x5xf32>, %xy: tensor<2x5x3xf32>, %xu: tensor<4xf32>):
      // expected-remark @below {{flops=4096}}
      %e0:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%xe) {mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x8x8xf32>) -> (tensor<2x8x8xf32>, tensor<2x8xf32>, tensor<2xi32>)
      // expected-remark @below {{flops=576}}
      %v0:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%xv) {mhlo.backend_config = {mode = 78 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x6x6xf32>) -> (tensor<2x6x6xf32>, tensor<2x6xf32>, tensor<2xi32>)
      // expected-remark @below {{flops=8192}}
      %h0:3 = stablehlo.custom_call @lapack_cheevd_ffi(%xh) {mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "0"}} : (tensor<8x8xcomplex<f32>>) -> (tensor<8x8xcomplex<f32>>, tensor<8xf32>, tensor<i32>)
      // expected-remark @below {{flops=144}}
      %p0:2 = stablehlo.custom_call @cusolver_potrf_ffi(%xv) {mhlo.backend_config = {lower = true}, mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x6x6xf32>) -> (tensor<2x6x6xf32>, tensor<2xi32>)
      // expected-remark @below {{flops=45}}
      %l0:3 = stablehlo.custom_call @lapack_sgetrf_ffi(%xr) {mhlo.frontend_attributes = {num_batch_dims = "0"}} : (tensor<6x3xf32>) -> (tensor<6x3xf32>, tensor<3xi32>, tensor<i32>)
      // expected-remark @below {{flops=90}}
      %q0:2 = stablehlo.custom_call @lapack_sgeqrf_ffi(%xr) {mhlo.frontend_attributes = {num_batch_dims = "0"}} : (tensor<6x3xf32>) -> (tensor<6x3xf32>, tensor<3xf32>)
      // expected-remark @below {{flops=90}}
      %g0 = stablehlo.custom_call @lapack_sorgqr_ffi(%q0#0, %q0#1) {mhlo.frontend_attributes = {num_batch_dims = "0"}} : (tensor<6x3xf32>, tensor<3xf32>) -> tensor<6x3xf32>
      // expected-remark @below {{flops=96}}
      %s0 = stablehlo.custom_call @lapack_strsm_ffi(%xt, %xb) {mhlo.backend_config = {diag = 78 : ui8, side = 76 : ui8, trans_x = 78 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x4x4xf32>, tensor<2x4x3xf32>) -> tensor<2x4x3xf32>
      // expected-remark @below {{flops=240}}
      %d0:5 = stablehlo.custom_call @lapack_sgtsv_ffi(%xd, %xd, %xd, %xy) {mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5x3xf32>) -> (tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5x3xf32>, tensor<2xi32>)
      // expected-remark @below {{flops=0 bytes=32 time=0.32}}
      %n0 = stablehlo.custom_call @not_a_solver(%xu) {mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<4xf32>) -> tensor<4xf32>
      distributed.DistributedYield (%s0 : tensor<2x4x3xf32>)
    }
    return %o : tensor<2x4x3xf32>
  }
}

// -----

// enzymexla.linalg.tridiagonal_solve, the tridiagonal kind's base case, is
// priced as the gtsv calls it lowers to, not as an unknown op: complex 2x5
// diagonals against a 2x5x1 right-hand side are 4 * 8 * 10 = 320 flops, and
// the time is flop-bound at 320 ns.
// expected-remark @below {{compute cost: total=320 over 1 kernels, 1 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e11}

  func.func @main(%d: tensor<2x5xcomplex<f32>>, %y: tensor<2x5x1xcomplex<f32>>) -> tensor<2x5x1xcomplex<f32>> {
    %o = distributed.DistributedKernel (%d : tensor<2x5xcomplex<f32>>, %y : tensor<2x5x1xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
      -> (tensor<2x5x1xcomplex<f32>>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%xd: tensor<2x5xcomplex<f32>>, %xy: tensor<2x5x1xcomplex<f32>>):
      // expected-remark @below {{flops=320}}
      %x, %info = enzymexla.linalg.tridiagonal_solve %xd, %xd, %xd, %xy : (tensor<2x5xcomplex<f32>>, tensor<2x5xcomplex<f32>>, tensor<2x5xcomplex<f32>>, tensor<2x5x1xcomplex<f32>>) -> (tensor<2x5x1xcomplex<f32>>, tensor<2xi32>)
      distributed.DistributedYield (%x : tensor<2x5x1xcomplex<f32>>)
    }
    return %o : tensor<2x5x1xcomplex<f32>>
  }
}
