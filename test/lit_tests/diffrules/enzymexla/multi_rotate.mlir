// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --inline --canonicalize --arith-raise | FileCheck %s
// RUN: enzymexlamlir-opt %s --symbol-privatize="exclude=main" --symbol-dce --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-hlo-generate-td="patterns=lower_multirotate;lower_rotate" --transform-interpreter --enzyme-hlo-remove-transform --inline --canonicalize --arith-raise | stablehlo-translate - --interpret

module {
  func.func private @multi_rotate(%x: tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>) {
    %r:4 = "enzymexla.multi_rotate"(%x) <{dimension = 1 : i32, left_amount = 2 : i32, right_amount = 1 : i32}> : (tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>)
    return %r#0, %r#1, %r#2, %r#3 : tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>
  }

  func.func private @first_and_last(%x: tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>) {
    %r:4 = "enzymexla.multi_rotate"(%x) <{dimension = 1 : i32, left_amount = 2 : i32, right_amount = 1 : i32}> : (tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>)
    return %r#0, %r#3 : tensor<3x5xf32>, tensor<3x5xf32>
  }

  // CHECK-LABEL: func.func @fwd(
  // CHECK-SAME: %[[X:.+]]: tensor<3x5xf32>, %[[DX:.+]]: tensor<3x5xf32>)
  // CHECK-NEXT: %[[T:.+]]:4 = "enzymexla.multi_rotate"(%[[DX]]) <{dimension = 1 : i32, left_amount = 2 : i32, right_amount = 1 : i32}> : (tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>)
  // CHECK-NEXT: return %[[T]]#0, %[[T]]#1, %[[T]]#2, %[[T]]#3
  func.func @fwd(%x: tensor<3x5xf32>, %dx: tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>) {
    %res:4 = enzyme.fwddiff @multi_rotate(%x, %dx) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<3x5xf32>, tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>)
    return %res#0, %res#1, %res#2, %res#3 : tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>
  }

  // With several derivative directions, the tangent has a leading dimension.
  // CHECK-LABEL: func.func @fwd_width(
  // CHECK-SAME: %[[X:.+]]: tensor<3x5xf32>, %[[DX:.+]]: tensor<2x3x5xf32>)
  // CHECK-NEXT: %[[T:.+]]:4 = "enzymexla.multi_rotate"(%[[DX]]) <{dimension = 2 : i32, left_amount = 2 : i32, right_amount = 1 : i32}> : (tensor<2x3x5xf32>) -> (tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>)
  // CHECK-NEXT: return %[[T]]#0, %[[T]]#1, %[[T]]#2, %[[T]]#3
  func.func @fwd_width(%x: tensor<3x5xf32>, %dx: tensor<2x3x5xf32>) -> (tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>) {
    %res:4 = enzyme.fwddiff @multi_rotate(%x, %dx) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>],
      width = 2
    }> : (tensor<3x5xf32>, tensor<2x3x5xf32>) -> (tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>)
    return %res#0, %res#1, %res#2, %res#3 : tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>
  }

  // CHECK-LABEL: func.func @fwd_first_and_last(
  // CHECK-SAME: %[[X:.+]]: tensor<3x5xf32>, %[[DX:.+]]: tensor<3x5xf32>)
  // CHECK-NEXT: %[[T:.+]]:4 = "enzymexla.multi_rotate"(%[[DX]]) <{dimension = 1 : i32, left_amount = 2 : i32, right_amount = 1 : i32}>
  // CHECK-NEXT: return %[[T]]#0, %[[T]]#3
  func.func @fwd_first_and_last(%x: tensor<3x5xf32>, %dx: tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>) {
    %res:2 = enzyme.fwddiff @first_and_last(%x, %dx) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<3x5xf32>, tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>)
    return %res#0, %res#1 : tensor<3x5xf32>, tensor<3x5xf32>
  }

  // CHECK-LABEL: func.func @fwd_const(
  // CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<3x5xf32>
  // CHECK-NEXT: return %[[ZERO]], %[[ZERO]]
  func.func @fwd_const(%x: tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>) {
    %res:2 = enzyme.fwddiff @first_and_last(%x) <{
      activity = [#enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>)
    return %res#0, %res#1 : tensor<3x5xf32>, tensor<3x5xf32>
  }

  // Result i is the operand rotated left by 2 - i, which amount 5 - (2 - i)
  // undoes.
  // CHECK-LABEL: func.func @rev(
  // CHECK-SAME: %[[X:.+]]: tensor<3x5xf32>, %[[D0:.+]]: tensor<3x5xf32>, %[[D1:.+]]: tensor<3x5xf32>, %[[D2:.+]]: tensor<3x5xf32>, %[[D3:.+]]: tensor<3x5xf32>)
  // CHECK-NEXT: %[[R0:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 3 : i32, dimension = 1 : i32}> : (tensor<3x5xf32>) -> tensor<3x5xf32>
  // CHECK-NEXT: %[[R1:.+]] = "enzymexla.rotate"(%[[D1]]) <{amount = 4 : i32, dimension = 1 : i32}> : (tensor<3x5xf32>) -> tensor<3x5xf32>
  // CHECK-NEXT: %[[A0:.+]] = stablehlo.add %[[R0]], %[[R1]]
  // CHECK-NEXT: %[[A1:.+]] = stablehlo.add %[[A0]], %[[D2]]
  // CHECK-NEXT: %[[R3:.+]] = "enzymexla.rotate"(%[[D3]]) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<3x5xf32>) -> tensor<3x5xf32>
  // CHECK-NEXT: %[[A2:.+]] = stablehlo.add %[[A1]], %[[R3]]
  // CHECK-NEXT: return %[[A2]]
  func.func @rev(%x: tensor<3x5xf32>, %d0: tensor<3x5xf32>, %d1: tensor<3x5xf32>, %d2: tensor<3x5xf32>, %d3: tensor<3x5xf32>) -> tensor<3x5xf32> {
    %res = enzyme.autodiff @multi_rotate(%x, %d0, %d1, %d2, %d3) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
    return %res : tensor<3x5xf32>
  }

  // CHECK-LABEL: func.func @rev_width(
  // CHECK-SAME: %[[X:.+]]: tensor<3x5xf32>, %[[D0:.+]]: tensor<2x3x5xf32>, %[[D1:.+]]: tensor<2x3x5xf32>, %[[D2:.+]]: tensor<2x3x5xf32>, %[[D3:.+]]: tensor<2x3x5xf32>)
  // CHECK-NEXT: %[[R0:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 3 : i32, dimension = 2 : i32}> : (tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
  // CHECK-NEXT: %[[R1:.+]] = "enzymexla.rotate"(%[[D1]]) <{amount = 4 : i32, dimension = 2 : i32}> : (tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
  // CHECK-NEXT: %[[A0:.+]] = stablehlo.add %[[R0]], %[[R1]]
  // CHECK-NEXT: %[[A1:.+]] = stablehlo.add %[[A0]], %[[D2]]
  // CHECK-NEXT: %[[R3:.+]] = "enzymexla.rotate"(%[[D3]]) <{amount = 1 : i32, dimension = 2 : i32}> : (tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
  // CHECK-NEXT: %[[A2:.+]] = stablehlo.add %[[A1]], %[[R3]]
  // CHECK-NEXT: return %[[A2]]
  func.func @rev_width(%x: tensor<3x5xf32>, %d0: tensor<2x3x5xf32>, %d1: tensor<2x3x5xf32>, %d2: tensor<2x3x5xf32>, %d3: tensor<2x3x5xf32>) -> tensor<2x3x5xf32> {
    %res = enzyme.autodiff @multi_rotate(%x, %d0, %d1, %d2, %d3) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>],
      width = 2
    }> : (tensor<3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
    return %res : tensor<2x3x5xf32>
  }

  // Only the results that are differentiated contribute.
  // CHECK-LABEL: func.func @rev_first_and_last(
  // CHECK-SAME: %[[X:.+]]: tensor<3x5xf32>, %[[D0:.+]]: tensor<3x5xf32>, %[[D3:.+]]: tensor<3x5xf32>)
  // CHECK-NEXT: %[[R0:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 3 : i32, dimension = 1 : i32}> : (tensor<3x5xf32>) -> tensor<3x5xf32>
  // CHECK-NEXT: %[[R3:.+]] = "enzymexla.rotate"(%[[D3]]) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<3x5xf32>) -> tensor<3x5xf32>
  // CHECK-NEXT: %[[A:.+]] = stablehlo.add %[[R0]], %[[R3]]
  // CHECK-NEXT: return %[[A]]
  func.func @rev_first_and_last(%x: tensor<3x5xf32>, %d0: tensor<3x5xf32>, %d3: tensor<3x5xf32>) -> tensor<3x5xf32> {
    %res = enzyme.autodiff @first_and_last(%x, %d0, %d3) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3x5xf32>, tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
    return %res : tensor<3x5xf32>
  }

  // Numerical verification for stablehlo-translate --interpret.
  func.func private @multi_rotate_f64(%x: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>) {
    %r:4 = "enzymexla.multi_rotate"(%x) <{dimension = 0 : i32, left_amount = 2 : i32, right_amount = 1 : i32}> : (tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>)
    return %r#0, %r#1, %r#2, %r#3 : tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>
  }

  func.func private @multi_rotate_2d_f64(%x: tensor<2x3xf64>) -> (tensor<2x3xf64>, tensor<2x3xf64>) {
    %r:2 = "enzymexla.multi_rotate"(%x) <{dimension = 1 : i32, left_amount = 0 : i32, right_amount = 1 : i32}> : (tensor<2x3xf64>) -> (tensor<2x3xf64>, tensor<2x3xf64>)
    return %r#0, %r#1 : tensor<2x3xf64>, tensor<2x3xf64>
  }

  // Three steps of x[j] + x[j + 1], with wrap-around.
  func.func private @loop_f64(%x: tensor<5xf64>) -> tensor<5xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c3 = stablehlo.constant dense<3> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %acc = %x) : tensor<i64>, tensor<5xf64>
     cond {
      %cmp = stablehlo.compare LT, %i, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cmp : tensor<i1>
    } do {
      %m:2 = "enzymexla.multi_rotate"(%acc) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 0 : i32}> : (tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>)
      %next = stablehlo.add %m#0, %m#1 : tensor<5xf64>
      %inext = stablehlo.add %i, %c1 : tensor<i64>
      stablehlo.return %inext, %next : tensor<i64>, tensor<5xf64>
    }
    return %r#1 : tensor<5xf64>
  }

  func.func @main() {
    %x = stablehlo.constant dense<[0.5, -1.5, 2.5, -3.5, 4.5]> : tensor<5xf64>
    %d0 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0]> : tensor<5xf64>
    %d1 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0, 50.0]> : tensor<5xf64>
    %d2 = stablehlo.constant dense<[100.0, 200.0, 300.0, 400.0, 500.0]> : tensor<5xf64>
    %d3 = stablehlo.constant dense<[1000.0, 2000.0, 3000.0, 4000.0, 5000.0]> : tensor<5xf64>

    // Result i holds the operand rotated left by 2 - i.
    %fwd:4 = enzyme.fwddiff @multi_rotate_f64(%x, %d0) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<5xf64>, tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>)
    %fwd0 = stablehlo.constant dense<[3.0, 4.0, 5.0, 1.0, 2.0]> : tensor<5xf64>
    %fwd1 = stablehlo.constant dense<[2.0, 3.0, 4.0, 5.0, 1.0]> : tensor<5xf64>
    %fwd3 = stablehlo.constant dense<[5.0, 1.0, 2.0, 3.0, 4.0]> : tensor<5xf64>
    check.expect_eq %fwd#0, %fwd0 : tensor<5xf64>
    check.expect_eq %fwd#1, %fwd1 : tensor<5xf64>
    check.expect_eq %fwd#2, %d0 : tensor<5xf64>
    check.expect_eq %fwd#3, %fwd3 : tensor<5xf64>

    // Each seed is rotated back: [4, 5, 1, 2, 3] + [50, 10, 20, 30, 40] +
    // [100, 200, 300, 400, 500] + [2000, 3000, 4000, 5000, 1000].
    %rev = enzyme.autodiff @multi_rotate_f64(%x, %d0, %d1, %d2, %d3) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>) -> tensor<5xf64>
    %rev_expected = stablehlo.constant dense<[2154.0, 3215.0, 4321.0, 5432.0, 1543.0]> : tensor<5xf64>
    check.expect_eq %rev, %rev_expected : tensor<5xf64>

    // With two derivative directions, the rotation acts on the dimension after
    // the leading one.
    %x2 = stablehlo.constant dense<[[0.5, -1.5, 2.5], [-3.5, 4.5, -5.5]]> : tensor<2x3xf64>
    %s0 = stablehlo.constant dense<[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]]> : tensor<2x2x3xf64>
    %s1 = stablehlo.constant dense<[[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], [[70.0, 80.0, 90.0], [100.0, 110.0, 120.0]]]> : tensor<2x2x3xf64>
    %fwd2:2 = enzyme.fwddiff @multi_rotate_2d_f64(%x2, %s0) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>, #enzyme.activity<enzyme_dupnoneed>],
      width = 2
    }> : (tensor<2x3xf64>, tensor<2x2x3xf64>) -> (tensor<2x2x3xf64>, tensor<2x2x3xf64>)
    %fwd2_1 = stablehlo.constant dense<[[[3.0, 1.0, 2.0], [6.0, 4.0, 5.0]], [[9.0, 7.0, 8.0], [12.0, 10.0, 11.0]]]> : tensor<2x2x3xf64>
    check.expect_eq %fwd2#0, %s0 : tensor<2x2x3xf64>
    check.expect_eq %fwd2#1, %fwd2_1 : tensor<2x2x3xf64>

    %rev2 = enzyme.autodiff @multi_rotate_2d_f64(%x2, %s0, %s1) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>],
      width = 2
    }> : (tensor<2x3xf64>, tensor<2x2x3xf64>, tensor<2x2x3xf64>) -> tensor<2x2x3xf64>
    %rev2_expected = stablehlo.constant dense<[[[21.0, 32.0, 13.0], [54.0, 65.0, 46.0]], [[87.0, 98.0, 79.0], [120.0, 131.0, 112.0]]]> : tensor<2x2x3xf64>
    check.expect_eq %rev2, %rev2_expected : tensor<2x2x3xf64>

    // In a loop: y[j] = x[j] + 3 x[j + 1] + 3 x[j + 2] + x[j + 3].
    %e0 = stablehlo.constant dense<[1.0, 0.0, 0.0, 0.0, 0.0]> : tensor<5xf64>
    %fwd_loop = enzyme.fwddiff @loop_f64(%x, %e0) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<5xf64>, tensor<5xf64>) -> tensor<5xf64>
    %fwd_loop_expected = stablehlo.constant dense<[1.0, 0.0, 1.0, 3.0, 3.0]> : tensor<5xf64>
    check.expect_eq %fwd_loop, %fwd_loop_expected : tensor<5xf64>

    %rev_loop = enzyme.autodiff @loop_f64(%x, %e0) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<5xf64>, tensor<5xf64>) -> tensor<5xf64>
    %rev_loop_expected = stablehlo.constant dense<[1.0, 3.0, 3.0, 1.0, 0.0]> : tensor<5xf64>
    check.expect_eq %rev_loop, %rev_loop_expected : tensor<5xf64>

    return
  }
}
