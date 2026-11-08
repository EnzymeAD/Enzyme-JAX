// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function="report-breaks=true local-edge-breaks=false" -o /dev/null %s 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function=report-breaks=true -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=LOCAL
// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=OFF --allow-empty

// Each case checks a report's breaks (reason, edge, tensor, digits) and its
// count; without the option there is no report.
// OFF-NOT: Break report

// x + x.T on a square x: the transposed operand overlaps on both dimensions.
// CHECK-LABEL: ===== Break report: @main
// CHECK-DAG: break reason=overlap func=@main from=stablehlo.transpose#0 to=stablehlo.add(1) tensor=tensor<8x8xf32> dim=0 stride=1 from-digits=8 to-digits=8
// CHECK-DAG: break reason=overlap func=@main from=stablehlo.transpose#0 to=stablehlo.add(1) tensor=tensor<8x8xf32> dim=1 stride=1 from-digits=8 to-digits=8
// CHECK: ===== End break report: 2 breaks =====
// LOCAL-LABEL: ===== Break report: @main
module @x_plus_xt {
  sdy.mesh @mesh = <["a"=4]>
  func.func @main(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x8xf32> {
    %xt = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %sum = stablehlo.add %x, %xt : tensor<8x8xf32>
    return %sum : tensor<8x8xf32>
  }
}

// -----

// Flattened x and x.T lay the same two digits in opposite orders: an order break.
// CHECK-LABEL: ===== Break report: @main
// CHECK-NEXT: break reason=order func=@main from=stablehlo.reshape#0 to=stablehlo.add(1) tensor=tensor<8xf32> dim=0 stride=1 from-digits=2x4 to-digits=4x2
// CHECK-NEXT: ===== End break report: 1 breaks =====
// LOCAL-LABEL: ===== Break report: @main
module @order {
  sdy.mesh @mesh = <["a"=2]>
  func.func @main(%x: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8xf32> {
    %f = stablehlo.reshape %x : (tensor<4x2xf32>) -> tensor<8xf32>
    %xt = stablehlo.transpose %x, dims = [1, 0] : (tensor<4x2xf32>) -> tensor<2x4xf32>
    %g = stablehlo.reshape %xt : (tensor<2x4xf32>) -> tensor<8xf32>
    %s = stablehlo.add %f, %g : tensor<8xf32>
    return %s : tensor<8xf32>
  }
}

// -----

// %y split 6x4 and 4x6 leaves an unaligned 2x3/3x2 stretch above stride 2.
// CHECK-LABEL: ===== Break report: @main
// CHECK-DAG: break reason=unaligned func=@main from=arg#1 to=stablehlo.reshape(0) tensor=tensor<24xf32> dim=0 stride=2 from-digits=2x3 to-digits=3x2
// CHECK-DAG: break reason=order func=@main from=stablehlo.reshape#0 to=stablehlo.add(1)
// CHECK: ===== End break report: 2 breaks =====
// LOCAL-LABEL: ===== Break report: @main
module @unaligned_part {
  sdy.mesh @mesh = <["a"=2]>
  func.func @main(%x: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}, %y: tensor<24xf32>) -> tensor<24xf32> {
    %f = stablehlo.reshape %x : (tensor<4x6xf32>) -> tensor<24xf32>
    %yr = stablehlo.reshape %y : (tensor<24xf32>) -> tensor<6x4xf32>
    %yt = stablehlo.transpose %yr, dims = [1, 0] : (tensor<6x4xf32>) -> tensor<4x6xf32>
    %g = stablehlo.reshape %yt : (tensor<4x6xf32>) -> tensor<24xf32>
    %s = stablehlo.add %f, %g : tensor<24xf32>
    %t = stablehlo.add %s, %y : tensor<24xf32>
    return %t : tensor<24xf32>
  }
}

// -----

// Each iota's local dimension breaks at its edge with local edge breaks, and spreads without.
// CHECK-LABEL: ===== Break report: @main
// CHECK-NEXT: ===== End break report: 0 breaks =====
// LOCAL-LABEL: ===== Break report: @main
// LOCAL-DAG: break reason=local func=@main from=stablehlo.iota#0 to=stablehlo.add(1) tensor=tensor<8x8xf32> dim=1 stride=1 from-digits=8L to-digits=8
// LOCAL-DAG: break reason=local func=@main from=stablehlo.iota#0 to=stablehlo.add(1) tensor=tensor<8x8xf32> dim=0 stride=1 from-digits=8L to-digits=8
// LOCAL: ===== End break report: 2 breaks =====
module @two_iota {
  sdy.mesh @mesh = <["a"=4]>
  func.func @main(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x8xf32> {
    %i1 = stablehlo.iota dim = 1 : tensor<8x8xf32>
    %y = stablehlo.add %x, %i1 : tensor<8x8xf32>
    %i0 = stablehlo.iota dim = 0 : tensor<8x8xf32>
    %z = stablehlo.add %y, %i0 : tensor<8x8xf32>
    return %z : tensor<8x8xf32>
  }
}

// -----

// A callee's sorted dimension breaks at its argument and at the call's result.
// CHECK-LABEL: ===== Break report: @main
// CHECK-NEXT: ===== End break report: 0 breaks =====
// LOCAL-LABEL: ===== Break report: @main
// LOCAL-DAG: break reason=local func=@sort_rows from=arg#0 to=stablehlo.sort(0) tensor=tensor<8x8xf32> dim=0 stride=1 from-digits=8 to-digits=8L
// LOCAL-DAG: break reason=local func=@main from=func.call#0 to=stablehlo.exponential(0) tensor=tensor<8x8xf32> dim=0 stride=1 from-digits=8L to-digits=8
// LOCAL: ===== End break report: 2 breaks =====
module @callee_sort {
  sdy.mesh @mesh = <["a"=4]>
  func.func @main(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x8xf32> {
    %s = func.call @sort_rows(%x) : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %e = stablehlo.exponential %s : tensor<8x8xf32>
    return %e : tensor<8x8xf32>
  }
  func.func private @sort_rows(%a: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %s = "stablehlo.sort"(%a) ({
    ^bb0(%l: tensor<f32>, %r: tensor<f32>):
      %c = stablehlo.compare LT, %l, %r : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) {dimension = 0 : i64} : (tensor<8x8xf32>) -> tensor<8x8xf32>
    return %s : tensor<8x8xf32>
  }
}

// -----

// A reshard point breaks the dimension its rule names (dim 0) only.
// CHECK-LABEL: ===== Break report: @main
// CHECK-NEXT: break reason=reshard-point func=@main from=stablehlo.custom_call(0) to=stablehlo.custom_call#0 tensor=tensor<8x4xf32> dim=0 stride=1 from-digits=8 to-digits=8
// CHECK-NEXT: ===== End break report: 1 breaks =====
// LOCAL-LABEL: ===== Break report: @main
module @reshard_point {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<8x4xf32> {
    %b = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=8, j=4, k=8}, custom>} : (tensor<8x4xf32>) -> tensor<8x4xf32>
    %n = stablehlo.negate %b : tensor<8x4xf32>
    return %n : tensor<8x4xf32>
  }
}

// -----

// A reshard point whose sides the residual add joins again is not a break.
// CHECK-LABEL: ===== Break report: @main
// CHECK-NEXT: ===== End break report: 0 breaks =====
// LOCAL-LABEL: ===== Break report: @main
module @reshard_point_merged_sides {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<8x4xf32> {
    %e = stablehlo.exponential %x : tensor<8x4xf32>
    %b = stablehlo.custom_call @enzymexla_reshard_point(%e) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=8, j=4, k=8}, custom>} : (tensor<8x4xf32>) -> tensor<8x4xf32>
    %n = stablehlo.negate %b : tensor<8x4xf32>
    %s = stablehlo.add %e, %n : tensor<8x4xf32>
    return %s : tensor<8x4xf32>
  }
}

// -----

// An sdy.reshard breaks the dimensions whose sharding it changes (dim 1).
// CHECK-LABEL: ===== Break report: @main
// CHECK-NEXT: break reason=reshard func=@main from=sdy.reshard(0) to=sdy.reshard#0 tensor=tensor<8x4xf32> dim=1 stride=1 from-digits=4 to-digits=4
// CHECK-NEXT: ===== End break report: 1 breaks =====
// LOCAL-LABEL: ===== Break report: @main
module @sdy_reshard {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x4xf32> {
    %r = sdy.reshard %x <@mesh, [{"a"}, {"b"}]> : tensor<8x4xf32>
    %n = stablehlo.negate %r : tensor<8x4xf32>
    return %n : tensor<8x4xf32>
  }
}
