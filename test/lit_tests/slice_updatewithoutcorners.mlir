// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=slice_of_updatewithoutcorners" --transform-interpreter --enzyme-hlo-remove-transform %s --split-input-file | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize %s --split-input-file | FileCheck %s --check-prefix=CANON
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=simplify_updatewithoutcorners" --transform-interpreter --enzyme-hlo-remove-transform %s --split-input-file | FileCheck %s --check-prefix=SIMPLIFY
// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s --split-input-file | FileCheck %s --check-prefix=OPT


func.func @t1(%79: tensor<6x6130x12272xf64>, %336: tensor<6x6130x12272xf64>) -> tensor<4x6128x12272xf64> {
  %338 = "enzymexla.update_without_corners"(%79, %336) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 1 : i64, y2 = 6129 : i64}> : (tensor<6x6130x12272xf64>, tensor<6x6130x12272xf64>) -> tensor<6x6130x12272xf64>
  %389 = stablehlo.slice %338 [1:5, 1:6129, 0:12272] : (tensor<6x6130x12272xf64>) -> tensor<4x6128x12272xf64>
  return %389 : tensor<4x6128x12272xf64>
}

// CHECK:  func.func @t1(%arg0: tensor<6x6130x12272xf64>, %arg1: tensor<6x6130x12272xf64>) -> tensor<4x6128x12272xf64> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg1 [1:5, 1:6129, 0:12272] : (tensor<6x6130x12272xf64>) -> tensor<4x6128x12272xf64>
// CHECK-NEXT:    return %0 : tensor<4x6128x12272xf64>
// CHECK-NEXT:  }

func.func @t2(%79: tensor<6x6130x12272xf64>, %336: tensor<6x6130x12272xf64>) -> tensor<1x1x12272xf64> {
  %338 = "enzymexla.update_without_corners"(%79, %336) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 1 : i64, y2 = 6129 : i64}> : (tensor<6x6130x12272xf64>, tensor<6x6130x12272xf64>) -> tensor<6x6130x12272xf64>
  %1288 = stablehlo.slice %338 [5:6, 0:1, 0:12272] : (tensor<6x6130x12272xf64>) -> tensor<1x1x12272xf64>
  return %1288 : tensor<1x1x12272xf64>
}

// CHECK:  func.func @t2(%arg0: tensor<6x6130x12272xf64>, %arg1: tensor<6x6130x12272xf64>) -> tensor<1x1x12272xf64> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [5:6, 0:1, 0:12272] : (tensor<6x6130x12272xf64>) -> tensor<1x1x12272xf64>
// CHECK-NEXT:    return %0 : tensor<1x1x12272xf64>
// CHECK-NEXT:  }

func.func @t3(%79: tensor<6x6130x12272xf64>, %336: tensor<6x6130x12272xf64>) -> tensor<1x1x12272xf64> {
  %338 = "enzymexla.update_without_corners"(%79, %336) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 1 : i64, y2 = 6129 : i64}> : (tensor<6x6130x12272xf64>, tensor<6x6130x12272xf64>) -> tensor<6x6130x12272xf64>
  %1289 = stablehlo.slice %338 [5:6, 6129:6130, 0:12272] : (tensor<6x6130x12272xf64>) -> tensor<1x1x12272xf64>
  return %1289 : tensor<1x1x12272xf64>
}

// CHECK:  func.func @t3(%arg0: tensor<6x6130x12272xf64>, %arg1: tensor<6x6130x12272xf64>) -> tensor<1x1x12272xf64> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [5:6, 6129:6130, 0:12272] : (tensor<6x6130x12272xf64>) -> tensor<1x1x12272xf64>
// CHECK-NEXT:    return %0 : tensor<1x1x12272xf64>
// CHECK-NEXT:  }

// Slice inside [x1, x2) along dimensionX (extending into y halos) avoids all corners and takes update.
func.func @t_in_x_only(%base: tensor<6x114x112xf32>, %upd: tensor<6x114x112xf32>) -> tensor<4x114x112xf32> {
  %u = "enzymexla.update_without_corners"(%base, %upd) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 1 : i64, y2 = 113 : i64}> : (tensor<6x114x112xf32>, tensor<6x114x112xf32>) -> tensor<6x114x112xf32>
  %s = stablehlo.slice %u [1:5, 0:114, 0:112] : (tensor<6x114x112xf32>) -> tensor<4x114x112xf32>
  return %s : tensor<4x114x112xf32>
}

// CHECK-LABEL: func.func @t_in_x_only(
// CHECK-SAME:    %[[BASE:.+]]: tensor<6x114x112xf32>, %[[UPD:.+]]: tensor<6x114x112xf32>)
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %[[UPD]] [1:5, 0:114, 0:112]
// CHECK-NEXT:    return %[[S]]

// Slice inside [y1, y2) along dimensionY (extending into x halos) avoids all corners and takes update.
func.func @t_in_y_only(%base: tensor<6x114x112xf32>, %upd: tensor<6x114x112xf32>) -> tensor<1x112x112xf32> {
  %u = "enzymexla.update_without_corners"(%base, %upd) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 1 : i64, y2 = 113 : i64}> : (tensor<6x114x112xf32>, tensor<6x114x112xf32>) -> tensor<6x114x112xf32>
  %s = stablehlo.slice %u [0:1, 1:113, 0:112] : (tensor<6x114x112xf32>) -> tensor<1x112x112xf32>
  return %s : tensor<1x112x112xf32>
}

// CHECK-LABEL: func.func @t_in_y_only(
// CHECK-SAME:    %[[BASE:.+]]: tensor<6x114x112xf32>, %[[UPD:.+]]: tensor<6x114x112xf32>)
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %[[UPD]] [0:1, 1:113, 0:112]
// CHECK-NEXT:    return %[[S]]

// Strided slices inside [x1, x2) or strictly inside a corner still rewrite.
func.func @t_strided(%base: tensor<8x8xf32>, %upd: tensor<8x8xf32>) -> (tensor<2x4xf32>, tensor<1x1xf32>) {
  %u = "enzymexla.update_without_corners"(%base, %upd) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %s_upd = stablehlo.slice %u [2:6:2, 0:8:2] : (tensor<8x8xf32>) -> tensor<2x4xf32>
  %s_old = stablehlo.slice %u [0:2:2, 6:8:2] : (tensor<8x8xf32>) -> tensor<1x1xf32>
  return %s_upd, %s_old : tensor<2x4xf32>, tensor<1x1xf32>
}

// CHECK-LABEL: func.func @t_strided(
// CHECK-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[UPD:.+]]: tensor<8x8xf32>)
// CHECK-NEXT:    %[[SU:.+]] = stablehlo.slice %[[UPD]] [2:6:2, 0:8:2]
// CHECK-NEXT:    %[[SO:.+]] = stablehlo.slice %[[BASE]] [0:2:2, 6:8:2]
// CHECK-NEXT:    return %[[SU]], %[[SO]]

// Negative: slice overlaps both a corner and the non-corner region.
func.func @t_negative_overlap_corner(%base: tensor<6x10xf32>, %upd: tensor<6x10xf32>) -> tensor<2x2xf32> {
  %u = "enzymexla.update_without_corners"(%base, %upd) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 1 : i64, y2 = 9 : i64}> : (tensor<6x10xf32>, tensor<6x10xf32>) -> tensor<6x10xf32>
  %s = stablehlo.slice %u [0:2, 0:2] : (tensor<6x10xf32>) -> tensor<2x2xf32>
  return %s : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @t_negative_overlap_corner(
// CHECK-NEXT:    %[[U:.+]] = "enzymexla.update_without_corners"
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %[[U]] [0:2, 0:2]
// CHECK-NEXT:    return %[[S]]

// Negative: mismatched sdy.sharding prevents bypassing update_without_corners.
sdy.mesh @slice_mesh = <["x"=2, "y"=2]>
func.func @t_negative_sharding_mismatch(
    %base: tensor<6x10xf32> {sdy.sharding = #sdy.sharding<@slice_mesh, [{"x"}, {}]>},
    %upd: tensor<6x10xf32> {sdy.sharding = #sdy.sharding<@slice_mesh, [{"x"}, {}]>})
    -> (tensor<4x10xf32>, tensor<1x1xf32>) {
  %u = "enzymexla.update_without_corners"(%base, %upd) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 1 : i64, y2 = 9 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@slice_mesh, [{"x"}, {"y"}]>]>} : (tensor<6x10xf32>, tensor<6x10xf32>) -> tensor<6x10xf32>
  %s1 = stablehlo.slice %u [1:5, 0:10] : (tensor<6x10xf32>) -> tensor<4x10xf32>
  %s2 = stablehlo.slice %u [0:1, 0:1] : (tensor<6x10xf32>) -> tensor<1x1xf32>
  return %s1, %s2 : tensor<4x10xf32>, tensor<1x1xf32>
}

// CHECK-LABEL: func.func @t_negative_sharding_mismatch(
// CHECK-NEXT:    %[[U:.+]] = "enzymexla.update_without_corners"
// CHECK-NEXT:    %[[S1:.+]] = stablehlo.slice %[[U]] [1:5, 0:10]
// CHECK-NEXT:    %[[S2:.+]] = stablehlo.slice %[[U]] [0:1, 0:1]
// CHECK-NEXT:    return %[[S1]], %[[S2]]

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func private @two_tensors() -> (tensor<8x8xf32>, tensor<8x8xf32>)

// Identity update_without_corners(x, x) folds to x in canonicalize, isolated
// transform, and enzyme-hlo-opt when unannotated or with compatible sharding.
func.func @uwc_identity_fold(
    %base: tensor<8x8xf32>,
    %base_sdy: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
    %base_mhlo: tensor<8x8xf32> {mhlo.sharding = "{replicated}"})
    -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  %idem = "enzymexla.update_without_corners"(%base, %base) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %idem_sdy = "enzymexla.update_without_corners"(%base_sdy, %base_sdy) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %idem_mhlo = "enzymexla.update_without_corners"(%base_mhlo, %base_mhlo) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %idem, %idem_sdy, %idem_mhlo : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// CANON-LABEL: func.func @uwc_identity_fold(
// CANON-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[BSDY:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %[[BMHLO:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"})
// CANON-NOT:     enzymexla.update_without_corners
// CANON:         return %[[BASE]], %[[BSDY]], %[[BMHLO]]
// SIMPLIFY-LABEL: func.func @uwc_identity_fold(
// SIMPLIFY-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[BSDY:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %[[BMHLO:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"})
// SIMPLIFY-NOT:     enzymexla.update_without_corners
// SIMPLIFY:         return %[[BASE]], %[[BSDY]], %[[BMHLO]]
// OPT-LABEL: func.func @uwc_identity_fold(
// OPT-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[BSDY:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %[[BMHLO:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"})
// OPT-NOT:     enzymexla.update_without_corners
// OPT:         return %[[BASE]], %[[BSDY]], %[[BMHLO]]

// Nested single-use subsumed UpdateWithoutCornersOp stays intact under
// --canonicalize and is bypassed and erased by SimplifyUpdateWithoutCorners
// (including with compatible sdy.sharding and mhlo.sharding).
func.func @uwc_subsumed_nested(
    %base: tensor<8x8xf32>,
    %base_sdy: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
    %base_mhlo: tensor<8x8xf32> {mhlo.sharding = "{replicated}"},
    %u1: tensor<8x8xf32>, %u2: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  %inner = "enzymexla.update_without_corners"(%base, %u1) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %outer = "enzymexla.update_without_corners"(%inner, %u2) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 7 : i64, y1 = 1 : i64, y2 = 7 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>

  %inner_sdy = "enzymexla.update_without_corners"(%base_sdy, %u1) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %outer_sdy = "enzymexla.update_without_corners"(%inner_sdy, %u2) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 7 : i64, y1 = 1 : i64, y2 = 7 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>

  %inner_mhlo = "enzymexla.update_without_corners"(%base_mhlo, %u1) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %outer_mhlo = "enzymexla.update_without_corners"(%inner_mhlo, %u2) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 7 : i64, y1 = 1 : i64, y2 = 7 : i64}> {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>

  return %outer, %outer_sdy, %outer_mhlo : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// CANON-LABEL: func.func @uwc_subsumed_nested(
// CANON-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[BSDY:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %[[BMHLO:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"}, %[[U1:.+]]: tensor<8x8xf32>, %[[U2:.+]]: tensor<8x8xf32>)
// CANON:         %[[I1:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[U1]])
// CANON:         %[[O1:.+]] = "enzymexla.update_without_corners"(%[[I1]], %[[U2]])
// CANON:         %[[I2:.+]] = "enzymexla.update_without_corners"(%[[BSDY]], %[[U1]])
// CANON:         %[[O2:.+]] = "enzymexla.update_without_corners"(%[[I2]], %[[U2]])
// CANON:         %[[I3:.+]] = "enzymexla.update_without_corners"(%[[BMHLO]], %[[U1]])
// CANON:         %[[O3:.+]] = "enzymexla.update_without_corners"(%[[I3]], %[[U2]])
// CANON:         return %[[O1]], %[[O2]], %[[O3]]
// SIMPLIFY-LABEL: func.func @uwc_subsumed_nested(
// SIMPLIFY-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[BSDY:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %[[BMHLO:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"}, %[[U1:.+]]: tensor<8x8xf32>, %[[U2:.+]]: tensor<8x8xf32>)
// SIMPLIFY:         %[[O1:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[U2]])
// SIMPLIFY:         %[[O2:.+]] = "enzymexla.update_without_corners"(%[[BSDY]], %[[U2]])
// SIMPLIFY:         %[[O3:.+]] = "enzymexla.update_without_corners"(%[[BMHLO]], %[[U2]])
// SIMPLIFY-NOT:     enzymexla.update_without_corners
// SIMPLIFY:         return %[[O1]], %[[O2]], %[[O3]]
// OPT-LABEL: func.func @uwc_subsumed_nested(
// OPT-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[BSDY:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %[[BMHLO:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"}, %[[U1:.+]]: tensor<8x8xf32>, %[[U2:.+]]: tensor<8x8xf32>)
// OPT:         %[[O1:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[U2]])
// OPT:         %[[O2:.+]] = "enzymexla.update_without_corners"(%[[BSDY]], %[[U2]])
// OPT:         %[[O3:.+]] = "enzymexla.update_without_corners"(%[[BMHLO]], %[[U2]])
// OPT-NOT:     enzymexla.update_without_corners
// OPT:         return %[[O1]], %[[O2]], %[[O3]]

// Negative: mismatched sdy.sharding, mhlo.sharding, and multi-result
// mhlo.sharding prevent folding and nested simplification.
func.func @negative_uwc_sharding_mismatch(
    %base_sdy: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %base_mhlo: tensor<8x8xf32> {mhlo.sharding = "{replicated}"},
    %u1: tensor<8x8xf32>, %u2: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  %idem_sdy = "enzymexla.update_without_corners"(%base_sdy, %base_sdy) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %idem_mhlo = "enzymexla.update_without_corners"(%base_mhlo, %base_mhlo) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {mhlo.sharding = "{devices=[2,2]<=[4]}"} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %pair:2 = func.call @two_tensors() {mhlo.sharding = "{{devices=[2,2]<=[4]}, {replicated}}"} : () -> (tensor<8x8xf32>, tensor<8x8xf32>)
  %idem_tuple_mismatch = "enzymexla.update_without_corners"(%pair#0, %pair#0) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %inner = "enzymexla.update_without_corners"(%base_sdy, %u1) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %outer = "enzymexla.update_without_corners"(%inner, %u2) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 7 : i64, y1 = 1 : i64, y2 = 7 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %idem_sdy, %idem_mhlo, %idem_tuple_mismatch, %outer : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// SIMPLIFY-LABEL: func.func @negative_uwc_sharding_mismatch(
// SIMPLIFY-SAME:    %[[BSDY:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %[[BMHLO:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"}, %[[U1:.+]]: tensor<8x8xf32>, %[[U2:.+]]: tensor<8x8xf32>)
// SIMPLIFY:         %[[ISDY:.+]] = "enzymexla.update_without_corners"(%[[BSDY]], %[[BSDY]])
// SIMPLIFY:         %[[IMHLO:.+]] = "enzymexla.update_without_corners"(%[[BMHLO]], %[[BMHLO]])
// SIMPLIFY:         %[[PAIR:.+]]:2 = call @two_tensors()
// SIMPLIFY:         %[[ITUP:.+]] = "enzymexla.update_without_corners"(%[[PAIR]]#0, %[[PAIR]]#0)
// SIMPLIFY:         %[[INNER:.+]] = "enzymexla.update_without_corners"(%[[BSDY]], %[[U1]])
// SIMPLIFY:         %[[OUTER:.+]] = "enzymexla.update_without_corners"(%[[INNER]], %[[U2]])
// SIMPLIFY:         return %[[ISDY]], %[[IMHLO]], %[[ITUP]], %[[OUTER]]

// Negative: non-entry block arguments (both index < numArguments and
// index >= numArguments) must neither crash nor inherit entry arg sharding.
func.func @negative_uwc_non_entry_block_arg(
    %a0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>, mhlo.sharding = "{replicated}"},
    %a1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>, mhlo.sharding = "{devices=[2,2]<=[4]}"},
    %cond: i1)
    -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  cf.cond_br %cond, ^bb1(%a1, %a0, %a0, %a1 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>), ^bb1(%a0, %a1, %a1, %a0 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>)
^bb1(%b0: tensor<8x8xf32>, %b1: tensor<8x8xf32>, %b2: tensor<8x8xf32>, %b3: tensor<8x8xf32>):
  %r0 = "enzymexla.update_without_corners"(%b0, %b0) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %r3 = "enzymexla.update_without_corners"(%b3, %b3) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %r0, %b1, %b2, %r3 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// SIMPLIFY-LABEL: func.func @negative_uwc_non_entry_block_arg(
// SIMPLIFY:       ^{{.+}}(%[[B0:.+]]: tensor<8x8xf32>, %[[B1:.+]]: tensor<8x8xf32>, %[[B2:.+]]: tensor<8x8xf32>, %[[B3:.+]]: tensor<8x8xf32>):
// SIMPLIFY:         %[[R0:.+]] = "enzymexla.update_without_corners"(%[[B0]], %[[B0]])
// SIMPLIFY:         %[[R3:.+]] = "enzymexla.update_without_corners"(%[[B3]], %[[B3]])
// SIMPLIFY:         return %[[R0]], %[[B1]], %[[B2]], %[[R3]]

// Negative: multi-use inner UpdateWithoutCornersOp must not be bypassed
// (both escaped alongside outer and used as both operand and update of outer).
func.func @negative_uwc_multi_use_inner(
    %base: tensor<8x8xf32>, %u1: tensor<8x8xf32>, %u2: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  %inner = "enzymexla.update_without_corners"(%base, %u1) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %outer = "enzymexla.update_without_corners"(%inner, %u2) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 7 : i64, y1 = 1 : i64, y2 = 7 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %inner2 = "enzymexla.update_without_corners"(%base, %u2) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %outer2 = "enzymexla.update_without_corners"(%inner2, %inner2) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 7 : i64, y1 = 1 : i64, y2 = 7 : i64}> {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %inner, %outer, %outer2 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// SIMPLIFY-LABEL: func.func @negative_uwc_multi_use_inner(
// SIMPLIFY-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<8x8xf32>, %[[U2:.+]]: tensor<8x8xf32>)
// SIMPLIFY:         %[[INNER:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[U1]])
// SIMPLIFY:         %[[OUTER:.+]] = "enzymexla.update_without_corners"(%[[INNER]], %[[U2]])
// SIMPLIFY:         %[[INNER2:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[U2]])
// SIMPLIFY:         %[[OUTER2:.+]] = "enzymexla.update_without_corners"(%[[INNER2]], %[[INNER2]])
// SIMPLIFY:         return %[[INNER]], %[[OUTER]], %[[OUTER2]]

// Negative: outer UpdateWithoutCornersOp does not subsume inner bounds.
func.func @negative_uwc_not_subsumed(
    %base: tensor<8x8xf32>, %u1: tensor<8x8xf32>, %u2: tensor<8x8xf32>)
    -> tensor<8x8xf32> {
  %inner = "enzymexla.update_without_corners"(%base, %u1) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %outer = "enzymexla.update_without_corners"(%inner, %u2) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 7 : i64, y1 = 1 : i64, y2 = 7 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %outer : tensor<8x8xf32>
}

// SIMPLIFY-LABEL: func.func @negative_uwc_not_subsumed(
// SIMPLIFY-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<8x8xf32>, %[[U2:.+]]: tensor<8x8xf32>)
// SIMPLIFY:         %[[INNER:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[U1]])
// SIMPLIFY:         %[[OUTER:.+]] = "enzymexla.update_without_corners"(%[[INNER]], %[[U2]])
// SIMPLIFY:         return %[[OUTER]]

// Negative: mismatched dimensionX/dimensionY must not be simplified.
func.func @negative_uwc_mismatched_dimensions(
    %base: tensor<8x8x8xf32>, %u1: tensor<8x8x8xf32>, %u2: tensor<8x8x8xf32>)
    -> tensor<8x8x8xf32> {
  %inner = "enzymexla.update_without_corners"(%base, %u1) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8x8xf32>, tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
  %outer = "enzymexla.update_without_corners"(%inner, %u2) <{dimensionX = 0 : i64, dimensionY = 2 : i64, x1 = 1 : i64, x2 = 7 : i64, y1 = 1 : i64, y2 = 7 : i64}> : (tensor<8x8x8xf32>, tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
  return %outer : tensor<8x8x8xf32>
}

// SIMPLIFY-LABEL: func.func @negative_uwc_mismatched_dimensions(
// SIMPLIFY-SAME:    %[[BASE:.+]]: tensor<8x8x8xf32>, %[[U1:.+]]: tensor<8x8x8xf32>, %[[U2:.+]]: tensor<8x8x8xf32>)
// SIMPLIFY:         %[[INNER:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[U1]])
// SIMPLIFY:         %[[OUTER:.+]] = "enzymexla.update_without_corners"(%[[INNER]], %[[U2]])
// SIMPLIFY:         return %[[OUTER]]
