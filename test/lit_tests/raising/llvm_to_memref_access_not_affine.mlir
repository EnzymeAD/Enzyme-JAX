// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(llvm-to-affine-access,canonicalize)" --split-input-file | FileCheck %s

#tbaa_root = #llvm.tbaa_root<id = "custom_tbaa">
#tbaa_type_desc = #llvm.tbaa_type_desc<id = "custom_tbaa_addrspace(1)", members = {<#tbaa_root, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_type_desc, access_type = #tbaa_type_desc, offset = 0>
module {

  func.func private @"##call__Z43gpu__interpolate_primary_atmospheric_state_16CompilerMetadataI16OffsetStaticSizeI13_0_181__0_86_E12DynamicCheckvv7NDRangeILi2E10StaticSizeI7_12__6_ES4_I8_16__16_E5TupleI5Int64S8_E13KernelOffsetsIS9_EEE10NamedTupleI35__u___v___T___p___q___Qs___Q____Mp_S7_I11OffsetArrayI7Float64Li3E13CuTracedArrayISG_Li3ELi1E12_194__99__1_EESJ_SJ_SJ_SJ_SJ_SJ_SJ_EESE_I8__i___j_S7_I5FieldI6CenterSN_vvvvSJ_SG_vvvESO_EE16TimeInterpolatorISG_S8_S8_S8_E20ImmersedBoundaryGridISG_8Periodic14RightConnected7Bounded28OrthogonalSphericalShellGridISG_SU_SV_SW_28StaticVerticalDiscretizationISF_ISG_Li1ESH_ISG_Li1ELi1E5_35__EESF_ISG_Li1ESH_ISG_Li1ELi1E5_34__EES10_S12_E8TripolarIS8_S8_S8_ESF_ISG_Li2ESH_ISG_Li2ELi1E9_194__99_EES17_S17_S17_vE16GridFittedBottomISO_23CenterImmersedConditionEvvvESE_I8__u___v_S7_ISF_ISG_Li4ESH_ISG_Li4ELi1E17_366__186__1__24_EES1E_EESE_I8__T___q_S1F_ES1E_SE_I23__shortwave___longwave_S1F_ESE_I14__rain___snow_S1F_E8InMemoryIvE5Clamp#1087$par58"(%arg0: memref<1x99x194xf64, 1>, %arg1: memref<1x99x194xf64, 1>, %arg2: memref<1x99x194xf64, 1>, %arg3: memref<1x99x194xf64, 1>, %arg4: memref<1x99x194xf64, 1>, %arg5: memref<1x99x194xf64, 1>, %arg6: memref<1x99x194xf64, 1>, %arg7: memref<1x99x194xf64, 1>, %arg8: memref<1x99x194xf64, 1>, %arg9: memref<1x99x194xf64, 1>, %arg10: memref<99x194xf64, 1>, %arg11: memref<99x194xf64, 1>, %arg12: memref<99x194xf64, 1>, %arg13: memref<24x1x186x366xf64, 1>, %arg14: memref<24x1x186x366xf64, 1>, %arg15: memref<24x1x186x366xf64, 1>, %arg16: memref<24x1x186x366xf64, 1>, %arg17: memref<24x1x186x366xf64, 1>, %arg18: memref<24x1x186x366xf64, 1>, %arg19: memref<24x1x186x366xf64, 1>, %arg20: memref<24x1x186x366xf64, 1>, %arg21: memref<24x1x186x366xf64, 1>) {
    %c68079_i64 = arith.constant 68079 : i64
    %c68078_i64 = arith.constant 68078 : i64
    %c3_i64 = arith.constant 3 : i64
    %cst = arith.constant 1.000000e+00 : f64
    %cst_0 = arith.constant 0.000000e+00 : f64
    %c2_i64 = arith.constant 2 : i64
    %c366_i64 = arith.constant 366 : i64
    %cst_1 = arith.constant 0.31944444444444442 : f64
    %cst_2 = arith.constant 0.68055555555555558 : f64
    %cst_3 = arith.constant 0.017453292519943295 : f64
    %cst_4 = arith.constant 2.000000e+00 : f64
    %0 = "enzymexla.memref2pointer"(%arg13) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    %1 = "enzymexla.memref2pointer"(%arg14) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    %2 = "enzymexla.memref2pointer"(%arg15) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    %3 = "enzymexla.memref2pointer"(%arg16) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    %4 = "enzymexla.memref2pointer"(%arg17) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    %5 = "enzymexla.memref2pointer"(%arg18) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    %6 = "enzymexla.memref2pointer"(%arg19) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    %7 = "enzymexla.memref2pointer"(%arg20) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    %8 = "enzymexla.memref2pointer"(%arg21) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
    affine.parallel (%arg22, %arg23) = (0, 0) to (87, 182) {
      %9 = affine.load %arg8[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      %10 = affine.load %arg9[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      %11 = arith.fptosi %9 : f64 to i64
      %12 = arith.remf %9, %cst : f64
      %13 = arith.cmpf oeq, %12, %cst_0 : f64
      %14 = math.copysign %12, %cst : f64
      %15 = arith.cmpf olt, %cst_0, %12 : f64
      %16 = arith.addf %12, %cst : f64
      %17 = arith.select %15, %12, %16 {fastmathFlags = #llvm.fastmath<none>} : f64
      %18 = arith.select %13, %14, %17 : f64
      %19 = arith.fptosi %10 : f64 to i64
      %20 = arith.remf %10, %cst : f64
      %21 = arith.cmpf oeq, %20, %cst_0 : f64
      %22 = math.copysign %20, %cst : f64
      %23 = arith.cmpf olt, %cst_0, %20 : f64
      %24 = arith.addf %20, %cst : f64
      %25 = arith.select %23, %20, %24 {fastmathFlags = #llvm.fastmath<none>} : f64
      %26 = arith.select %21, %22, %25 : f64
      %27 = arith.subf %cst, %18 : f64
      %28 = arith.subf %cst, %26 : f64
      %29 = arith.mulf %27, %28 : f64
      %30 = arith.addi %19, %c2_i64 : i64
      %31 = arith.muli %30, %c366_i64 : i64
      %32 = arith.addi %31, %11 : i64
      %33 = arith.addi %32, %c2_i64 : i64
      %34 = llvm.getelementptr inbounds %0[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %35 = llvm.load %34 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %36 = arith.mulf %29, %35 : f64
      %37 = arith.mulf %29, %cst_0 : f64
      %38 = arith.mulf %37, %35 : f64
      %39 = arith.mulf %27, %26 : f64
      %40 = arith.addi %19, %c3_i64 : i64
      %41 = arith.muli %40, %c366_i64 : i64
      %42 = arith.addi %41, %11 : i64
      %43 = arith.addi %42, %c2_i64 : i64
      %44 = llvm.getelementptr inbounds %0[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %45 = llvm.load %44 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %46 = arith.mulf %39, %45 : f64
      %47 = arith.mulf %39, %cst_0 : f64
      %48 = arith.mulf %47, %45 : f64
      %49 = arith.mulf %18, %28 : f64
      %50 = arith.addi %32, %c3_i64 : i64
      %51 = llvm.getelementptr inbounds %0[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %52 = llvm.load %51 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %53 = arith.mulf %49, %52 : f64
      %54 = arith.mulf %49, %cst_0 : f64
      %55 = arith.mulf %54, %52 : f64
      %56 = arith.mulf %18, %26 : f64
      %57 = arith.addi %42, %c3_i64 : i64
      %58 = llvm.getelementptr inbounds %0[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %59 = llvm.load %58 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %60 = arith.mulf %56, %59 : f64
      %61 = arith.mulf %56, %cst_0 : f64
      %62 = arith.mulf %61, %59 : f64
      %63 = arith.addf %36, %38 : f64
      %64 = arith.addf %63, %46 : f64
      %65 = arith.addf %64, %48 : f64
      %66 = arith.addf %65, %53 : f64
      %67 = arith.addf %66, %55 : f64
      %68 = arith.addf %67, %60 : f64
      %69 = arith.addf %68, %62 : f64
      %70 = arith.addi %32, %c68078_i64 : i64
      %71 = llvm.getelementptr inbounds %0[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %72 = llvm.load %71 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %73 = arith.mulf %29, %72 : f64
      %74 = arith.mulf %37, %72 : f64
      %75 = arith.addi %42, %c68078_i64 : i64
      %76 = llvm.getelementptr inbounds %0[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %77 = llvm.load %76 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %78 = arith.mulf %39, %77 : f64
      %79 = arith.mulf %47, %77 : f64
      %80 = arith.addi %32, %c68079_i64 : i64
      %81 = llvm.getelementptr inbounds %0[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %82 = llvm.load %81 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %83 = arith.mulf %49, %82 : f64
      %84 = arith.mulf %54, %82 : f64
      %85 = arith.addi %42, %c68079_i64 : i64
      %86 = llvm.getelementptr inbounds %0[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %87 = llvm.load %86 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %88 = arith.mulf %56, %87 : f64
      %89 = arith.mulf %61, %87 : f64
      %90 = arith.addf %73, %74 : f64
      %91 = arith.addf %90, %78 : f64
      %92 = arith.addf %91, %79 : f64
      %93 = arith.addf %92, %83 : f64
      %94 = arith.addf %93, %84 : f64
      %95 = arith.addf %94, %88 : f64
      %96 = arith.addf %95, %89 : f64
      %97 = arith.mulf %96, %cst_1 : f64
      %98 = arith.mulf %69, %cst_2 : f64
      %99 = arith.addf %97, %98 : f64
      %100 = llvm.getelementptr inbounds %1[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %101 = llvm.load %100 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %102 = arith.mulf %29, %101 : f64
      %103 = arith.mulf %37, %101 : f64
      %104 = llvm.getelementptr inbounds %1[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %105 = llvm.load %104 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %106 = arith.mulf %39, %105 : f64
      %107 = arith.mulf %47, %105 : f64
      %108 = llvm.getelementptr inbounds %1[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %109 = llvm.load %108 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %110 = arith.mulf %49, %109 : f64
      %111 = arith.mulf %54, %109 : f64
      %112 = llvm.getelementptr inbounds %1[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %113 = llvm.load %112 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %114 = arith.mulf %56, %113 : f64
      %115 = arith.mulf %61, %113 : f64
      %116 = arith.addf %102, %103 : f64
      %117 = arith.addf %116, %106 : f64
      %118 = arith.addf %117, %107 : f64
      %119 = arith.addf %118, %110 : f64
      %120 = arith.addf %119, %111 : f64
      %121 = arith.addf %120, %114 : f64
      %122 = arith.addf %121, %115 : f64
      %123 = llvm.getelementptr inbounds %1[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %124 = llvm.load %123 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %125 = arith.mulf %29, %124 : f64
      %126 = arith.mulf %37, %124 : f64
      %127 = llvm.getelementptr inbounds %1[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %128 = llvm.load %127 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %129 = arith.mulf %39, %128 : f64
      %130 = arith.mulf %47, %128 : f64
      %131 = llvm.getelementptr inbounds %1[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %132 = llvm.load %131 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %133 = arith.mulf %49, %132 : f64
      %134 = arith.mulf %54, %132 : f64
      %135 = llvm.getelementptr inbounds %1[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %136 = llvm.load %135 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %137 = arith.mulf %56, %136 : f64
      %138 = arith.mulf %61, %136 : f64
      %139 = arith.addf %125, %126 : f64
      %140 = arith.addf %139, %129 : f64
      %141 = arith.addf %140, %130 : f64
      %142 = arith.addf %141, %133 : f64
      %143 = arith.addf %142, %134 : f64
      %144 = arith.addf %143, %137 : f64
      %145 = arith.addf %144, %138 : f64
      %146 = arith.mulf %145, %cst_1 : f64
      %147 = arith.mulf %122, %cst_2 : f64
      %148 = arith.addf %146, %147 : f64
      %149 = llvm.getelementptr inbounds %2[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %150 = llvm.load %149 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %151 = arith.mulf %29, %150 : f64
      %152 = arith.mulf %37, %150 : f64
      %153 = llvm.getelementptr inbounds %2[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %154 = llvm.load %153 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %155 = arith.mulf %39, %154 : f64
      %156 = arith.mulf %47, %154 : f64
      %157 = llvm.getelementptr inbounds %2[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %158 = llvm.load %157 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %159 = arith.mulf %49, %158 : f64
      %160 = arith.mulf %54, %158 : f64
      %161 = llvm.getelementptr inbounds %2[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %162 = llvm.load %161 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %163 = arith.mulf %56, %162 : f64
      %164 = arith.mulf %61, %162 : f64
      %165 = arith.addf %151, %152 : f64
      %166 = arith.addf %165, %155 : f64
      %167 = arith.addf %166, %156 : f64
      %168 = arith.addf %167, %159 : f64
      %169 = arith.addf %168, %160 : f64
      %170 = arith.addf %169, %163 : f64
      %171 = arith.addf %170, %164 : f64
      %172 = llvm.getelementptr inbounds %2[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %173 = llvm.load %172 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %174 = arith.mulf %29, %173 : f64
      %175 = arith.mulf %37, %173 : f64
      %176 = llvm.getelementptr inbounds %2[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %177 = llvm.load %176 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %178 = arith.mulf %39, %177 : f64
      %179 = arith.mulf %47, %177 : f64
      %180 = llvm.getelementptr inbounds %2[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %181 = llvm.load %180 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %182 = arith.mulf %49, %181 : f64
      %183 = arith.mulf %54, %181 : f64
      %184 = llvm.getelementptr inbounds %2[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %185 = llvm.load %184 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %186 = arith.mulf %56, %185 : f64
      %187 = arith.mulf %61, %185 : f64
      %188 = arith.addf %174, %175 : f64
      %189 = arith.addf %188, %178 : f64
      %190 = arith.addf %189, %179 : f64
      %191 = arith.addf %190, %182 : f64
      %192 = arith.addf %191, %183 : f64
      %193 = arith.addf %192, %186 : f64
      %194 = arith.addf %193, %187 : f64
      %195 = arith.mulf %194, %cst_1 : f64
      %196 = arith.mulf %171, %cst_2 : f64
      %197 = arith.addf %195, %196 : f64
      %198 = llvm.getelementptr inbounds %3[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %199 = llvm.load %198 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %200 = arith.mulf %29, %199 : f64
      %201 = arith.mulf %37, %199 : f64
      %202 = llvm.getelementptr inbounds %3[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %203 = llvm.load %202 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %204 = arith.mulf %39, %203 : f64
      %205 = arith.mulf %47, %203 : f64
      %206 = llvm.getelementptr inbounds %3[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %207 = llvm.load %206 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %208 = arith.mulf %49, %207 : f64
      %209 = arith.mulf %54, %207 : f64
      %210 = llvm.getelementptr inbounds %3[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %211 = llvm.load %210 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %212 = arith.mulf %56, %211 : f64
      %213 = arith.mulf %61, %211 : f64
      %214 = arith.addf %200, %201 : f64
      %215 = arith.addf %214, %204 : f64
      %216 = arith.addf %215, %205 : f64
      %217 = arith.addf %216, %208 : f64
      %218 = arith.addf %217, %209 : f64
      %219 = arith.addf %218, %212 : f64
      %220 = arith.addf %219, %213 : f64
      %221 = llvm.getelementptr inbounds %3[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %222 = llvm.load %221 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %223 = arith.mulf %29, %222 : f64
      %224 = arith.mulf %37, %222 : f64
      %225 = llvm.getelementptr inbounds %3[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %226 = llvm.load %225 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %227 = arith.mulf %39, %226 : f64
      %228 = arith.mulf %47, %226 : f64
      %229 = llvm.getelementptr inbounds %3[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %230 = llvm.load %229 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %231 = arith.mulf %49, %230 : f64
      %232 = arith.mulf %54, %230 : f64
      %233 = llvm.getelementptr inbounds %3[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %234 = llvm.load %233 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %235 = arith.mulf %56, %234 : f64
      %236 = arith.mulf %61, %234 : f64
      %237 = arith.addf %223, %224 : f64
      %238 = arith.addf %237, %227 : f64
      %239 = arith.addf %238, %228 : f64
      %240 = arith.addf %239, %231 : f64
      %241 = arith.addf %240, %232 : f64
      %242 = arith.addf %241, %235 : f64
      %243 = arith.addf %242, %236 : f64
      %244 = arith.mulf %243, %cst_1 : f64
      %245 = arith.mulf %220, %cst_2 : f64
      %246 = arith.addf %244, %245 : f64
      %247 = llvm.getelementptr inbounds %4[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %248 = llvm.load %247 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %249 = arith.mulf %29, %248 : f64
      %250 = arith.mulf %37, %248 : f64
      %251 = llvm.getelementptr inbounds %4[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %252 = llvm.load %251 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %253 = arith.mulf %39, %252 : f64
      %254 = arith.mulf %47, %252 : f64
      %255 = llvm.getelementptr inbounds %4[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %256 = llvm.load %255 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %257 = arith.mulf %49, %256 : f64
      %258 = arith.mulf %54, %256 : f64
      %259 = llvm.getelementptr inbounds %4[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %260 = llvm.load %259 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %261 = arith.mulf %56, %260 : f64
      %262 = arith.mulf %61, %260 : f64
      %263 = arith.addf %249, %250 : f64
      %264 = arith.addf %263, %253 : f64
      %265 = arith.addf %264, %254 : f64
      %266 = arith.addf %265, %257 : f64
      %267 = arith.addf %266, %258 : f64
      %268 = arith.addf %267, %261 : f64
      %269 = arith.addf %268, %262 : f64
      %270 = llvm.getelementptr inbounds %4[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %271 = llvm.load %270 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %272 = arith.mulf %29, %271 : f64
      %273 = arith.mulf %37, %271 : f64
      %274 = llvm.getelementptr inbounds %4[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %275 = llvm.load %274 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %276 = arith.mulf %39, %275 : f64
      %277 = arith.mulf %47, %275 : f64
      %278 = llvm.getelementptr inbounds %4[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %279 = llvm.load %278 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %280 = arith.mulf %49, %279 : f64
      %281 = arith.mulf %54, %279 : f64
      %282 = llvm.getelementptr inbounds %4[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %283 = llvm.load %282 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %284 = arith.mulf %56, %283 : f64
      %285 = arith.mulf %61, %283 : f64
      %286 = arith.addf %272, %273 : f64
      %287 = arith.addf %286, %276 : f64
      %288 = arith.addf %287, %277 : f64
      %289 = arith.addf %288, %280 : f64
      %290 = arith.addf %289, %281 : f64
      %291 = arith.addf %290, %284 : f64
      %292 = arith.addf %291, %285 : f64
      %293 = arith.mulf %292, %cst_1 : f64
      %294 = arith.mulf %269, %cst_2 : f64
      %295 = arith.addf %293, %294 : f64
      %296 = llvm.getelementptr inbounds %5[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %297 = llvm.load %296 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %298 = arith.mulf %29, %297 : f64
      %299 = arith.mulf %37, %297 : f64
      %300 = llvm.getelementptr inbounds %5[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %301 = llvm.load %300 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %302 = arith.mulf %39, %301 : f64
      %303 = arith.mulf %47, %301 : f64
      %304 = llvm.getelementptr inbounds %5[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %305 = llvm.load %304 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %306 = arith.mulf %49, %305 : f64
      %307 = arith.mulf %54, %305 : f64
      %308 = llvm.getelementptr inbounds %5[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %309 = llvm.load %308 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %310 = arith.mulf %56, %309 : f64
      %311 = arith.mulf %61, %309 : f64
      %312 = arith.addf %298, %299 : f64
      %313 = arith.addf %312, %302 : f64
      %314 = arith.addf %313, %303 : f64
      %315 = arith.addf %314, %306 : f64
      %316 = arith.addf %315, %307 : f64
      %317 = arith.addf %316, %310 : f64
      %318 = arith.addf %317, %311 : f64
      %319 = llvm.getelementptr inbounds %5[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %320 = llvm.load %319 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %321 = arith.mulf %29, %320 : f64
      %322 = arith.mulf %37, %320 : f64
      %323 = llvm.getelementptr inbounds %5[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %324 = llvm.load %323 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %325 = arith.mulf %39, %324 : f64
      %326 = arith.mulf %47, %324 : f64
      %327 = llvm.getelementptr inbounds %5[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %328 = llvm.load %327 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %329 = arith.mulf %49, %328 : f64
      %330 = arith.mulf %54, %328 : f64
      %331 = llvm.getelementptr inbounds %5[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %332 = llvm.load %331 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %333 = arith.mulf %56, %332 : f64
      %334 = arith.mulf %61, %332 : f64
      %335 = arith.addf %321, %322 : f64
      %336 = arith.addf %335, %325 : f64
      %337 = arith.addf %336, %326 : f64
      %338 = arith.addf %337, %329 : f64
      %339 = arith.addf %338, %330 : f64
      %340 = arith.addf %339, %333 : f64
      %341 = arith.addf %340, %334 : f64
      %342 = arith.mulf %341, %cst_1 : f64
      %343 = arith.mulf %318, %cst_2 : f64
      %344 = arith.addf %342, %343 : f64
      %345 = llvm.getelementptr inbounds %6[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %346 = llvm.load %345 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %347 = arith.mulf %29, %346 : f64
      %348 = arith.mulf %37, %346 : f64
      %349 = llvm.getelementptr inbounds %6[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %350 = llvm.load %349 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %351 = arith.mulf %39, %350 : f64
      %352 = arith.mulf %47, %350 : f64
      %353 = llvm.getelementptr inbounds %6[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %354 = llvm.load %353 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %355 = arith.mulf %49, %354 : f64
      %356 = arith.mulf %54, %354 : f64
      %357 = llvm.getelementptr inbounds %6[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %358 = llvm.load %357 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %359 = arith.mulf %56, %358 : f64
      %360 = arith.mulf %61, %358 : f64
      %361 = arith.addf %347, %348 : f64
      %362 = arith.addf %361, %351 : f64
      %363 = arith.addf %362, %352 : f64
      %364 = arith.addf %363, %355 : f64
      %365 = arith.addf %364, %356 : f64
      %366 = arith.addf %365, %359 : f64
      %367 = arith.addf %366, %360 : f64
      %368 = llvm.getelementptr inbounds %6[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %369 = llvm.load %368 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %370 = arith.mulf %29, %369 : f64
      %371 = arith.mulf %37, %369 : f64
      %372 = llvm.getelementptr inbounds %6[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %373 = llvm.load %372 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %374 = arith.mulf %39, %373 : f64
      %375 = arith.mulf %47, %373 : f64
      %376 = llvm.getelementptr inbounds %6[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %377 = llvm.load %376 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %378 = arith.mulf %49, %377 : f64
      %379 = arith.mulf %54, %377 : f64
      %380 = llvm.getelementptr inbounds %6[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %381 = llvm.load %380 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %382 = arith.mulf %56, %381 : f64
      %383 = arith.mulf %61, %381 : f64
      %384 = arith.addf %370, %371 : f64
      %385 = arith.addf %384, %374 : f64
      %386 = arith.addf %385, %375 : f64
      %387 = arith.addf %386, %378 : f64
      %388 = arith.addf %387, %379 : f64
      %389 = arith.addf %388, %382 : f64
      %390 = arith.addf %389, %383 : f64
      %391 = arith.mulf %390, %cst_1 : f64
      %392 = arith.mulf %367, %cst_2 : f64
      %393 = arith.addf %391, %392 : f64
      %394 = llvm.getelementptr inbounds %7[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %395 = llvm.load %394 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %396 = arith.mulf %29, %395 : f64
      %397 = arith.mulf %37, %395 : f64
      %398 = llvm.getelementptr inbounds %7[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %399 = llvm.load %398 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %400 = arith.mulf %39, %399 : f64
      %401 = arith.mulf %47, %399 : f64
      %402 = llvm.getelementptr inbounds %7[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %403 = llvm.load %402 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %404 = arith.mulf %49, %403 : f64
      %405 = arith.mulf %54, %403 : f64
      %406 = llvm.getelementptr inbounds %7[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %407 = llvm.load %406 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %408 = arith.mulf %56, %407 : f64
      %409 = arith.mulf %61, %407 : f64
      %410 = arith.addf %396, %397 : f64
      %411 = arith.addf %410, %400 : f64
      %412 = arith.addf %411, %401 : f64
      %413 = arith.addf %412, %404 : f64
      %414 = arith.addf %413, %405 : f64
      %415 = arith.addf %414, %408 : f64
      %416 = arith.addf %415, %409 : f64
      %417 = llvm.getelementptr inbounds %7[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %418 = llvm.load %417 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %419 = arith.mulf %29, %418 : f64
      %420 = arith.mulf %37, %418 : f64
      %421 = llvm.getelementptr inbounds %7[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %422 = llvm.load %421 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %423 = arith.mulf %39, %422 : f64
      %424 = arith.mulf %47, %422 : f64
      %425 = llvm.getelementptr inbounds %7[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %426 = llvm.load %425 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %427 = arith.mulf %49, %426 : f64
      %428 = arith.mulf %54, %426 : f64
      %429 = llvm.getelementptr inbounds %7[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %430 = llvm.load %429 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %431 = arith.mulf %56, %430 : f64
      %432 = arith.mulf %61, %430 : f64
      %433 = arith.addf %419, %420 : f64
      %434 = arith.addf %433, %423 : f64
      %435 = arith.addf %434, %424 : f64
      %436 = arith.addf %435, %427 : f64
      %437 = arith.addf %436, %428 : f64
      %438 = arith.addf %437, %431 : f64
      %439 = arith.addf %438, %432 : f64
      %440 = arith.mulf %439, %cst_1 : f64
      %441 = arith.mulf %416, %cst_2 : f64
      %442 = arith.addf %440, %441 : f64
      %443 = llvm.getelementptr inbounds %8[%33] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %444 = llvm.load %443 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %445 = arith.mulf %29, %444 : f64
      %446 = arith.mulf %37, %444 : f64
      %447 = llvm.getelementptr inbounds %8[%43] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %448 = llvm.load %447 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %449 = arith.mulf %39, %448 : f64
      %450 = arith.mulf %47, %448 : f64
      %451 = llvm.getelementptr inbounds %8[%50] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %452 = llvm.load %451 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %453 = arith.mulf %49, %452 : f64
      %454 = arith.mulf %54, %452 : f64
      %455 = llvm.getelementptr inbounds %8[%57] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %456 = llvm.load %455 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %457 = arith.mulf %56, %456 : f64
      %458 = arith.mulf %61, %456 : f64
      %459 = arith.addf %445, %446 : f64
      %460 = arith.addf %459, %449 : f64
      %461 = arith.addf %460, %450 : f64
      %462 = arith.addf %461, %453 : f64
      %463 = arith.addf %462, %454 : f64
      %464 = arith.addf %463, %457 : f64
      %465 = arith.addf %464, %458 : f64
      %466 = llvm.getelementptr inbounds %8[%70] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %467 = llvm.load %466 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %468 = arith.mulf %29, %467 : f64
      %469 = arith.mulf %37, %467 : f64
      %470 = llvm.getelementptr inbounds %8[%75] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %471 = llvm.load %470 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %472 = arith.mulf %39, %471 : f64
      %473 = arith.mulf %47, %471 : f64
      %474 = llvm.getelementptr inbounds %8[%80] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %475 = llvm.load %474 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %476 = arith.mulf %49, %475 : f64
      %477 = arith.mulf %54, %475 : f64
      %478 = llvm.getelementptr inbounds %8[%85] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
      %479 = llvm.load %478 <alignment = 8, tbaa = [#tbaa_tag]> : !llvm.ptr<1> -> f64
      %480 = arith.mulf %56, %479 : f64
      %481 = arith.mulf %61, %479 : f64
      %482 = arith.addf %468, %469 : f64
      %483 = arith.addf %482, %472 : f64
      %484 = arith.addf %483, %473 : f64
      %485 = arith.addf %484, %476 : f64
      %486 = arith.addf %485, %477 : f64
      %487 = arith.addf %486, %480 : f64
      %488 = arith.addf %487, %481 : f64
      %489 = arith.mulf %488, %cst_1 : f64
      %490 = arith.mulf %465, %cst_2 : f64
      %491 = arith.addf %489, %490 : f64
      %492 = arith.addf %442, %491 : f64
      %493 = affine.load %arg10[%arg22 + 7, %arg23 + 7] : memref<99x194xf64, 1>
      %494 = affine.load %arg10[%arg22 + 6, %arg23 + 7] : memref<99x194xf64, 1>
      %495 = affine.load %arg10[%arg22 + 7, %arg23 + 6] : memref<99x194xf64, 1>
      %496 = affine.load %arg10[%arg22 + 6, %arg23 + 6] : memref<99x194xf64, 1>
      %497 = affine.load %arg12[%arg22 + 6, %arg23 + 7] : memref<99x194xf64, 1>
      %498 = affine.load %arg12[%arg22 + 6, %arg23 + 6] : memref<99x194xf64, 1>
      %499 = affine.load %arg11[%arg22 + 7, %arg23 + 6] : memref<99x194xf64, 1>
      %500 = affine.load %arg11[%arg22 + 6, %arg23 + 6] : memref<99x194xf64, 1>
      %501 = arith.subf %493, %494 : f64
      %502 = arith.mulf %501, %cst_3 : f64
      %503 = arith.divf %502, %497 : f64
      %504 = arith.subf %495, %496 : f64
      %505 = arith.mulf %504, %cst_3 : f64
      %506 = arith.divf %505, %498 : f64
      %507 = arith.addf %503, %506 : f64
      %508 = arith.divf %507, %cst_4 : f64
      %509 = arith.subf %493, %495 : f64
      %510 = arith.mulf %509, %cst_3 : f64
      %511 = arith.divf %510, %499 : f64
      %512 = arith.subf %494, %496 : f64
      %513 = arith.mulf %512, %cst_3 : f64
      %514 = arith.divf %513, %500 : f64
      %515 = arith.addf %511, %514 : f64
      %516 = arith.negf %515 : f64
      %517 = arith.divf %516, %cst_4 : f64
      %518 = arith.mulf %508, %508 : f64
      %519 = arith.mulf %517, %517 : f64
      %520 = arith.addf %518, %519 : f64
      %521 = math.sqrt %520 : f64
      %522 = arith.divf %508, %521 : f64
      %523 = arith.divf %517, %521 : f64
      %524 = arith.mulf %99, %522 : f64
      %525 = arith.mulf %148, %523 : f64
      %526 = arith.addf %524, %525 : f64
      %527 = arith.negf %99 : f64
      %528 = arith.mulf %527, %523 : f64
      %529 = arith.mulf %148, %522 : f64
      %530 = arith.addf %529, %528 : f64
      affine.store %526, %arg0[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      affine.store %530, %arg1[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      affine.store %197, %arg2[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      affine.store %295, %arg3[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      affine.store %246, %arg4[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      affine.store %344, %arg5[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      affine.store %393, %arg6[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
      affine.store %492, %arg7[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
    }
    return
  }
}


// CHECK:  func.func private @"##call__Z43gpu__interpolate_primary_atmospheric_state_16CompilerMetadataI16OffsetStaticSizeI13_0_181__0_86_E12DynamicCheckvv7NDRangeILi2E10StaticSizeI7_12__6_ES4_I8_16__16_E5TupleI5Int64S8_E13KernelOffsetsIS9_EEE10NamedTupleI35__u___v___T___p___q___Qs___Q____Mp_S7_I11OffsetArrayI7Float64Li3E13CuTracedArrayISG_Li3ELi1E12_194__99__1_EESJ_SJ_SJ_SJ_SJ_SJ_SJ_EESE_I8__i___j_S7_I5FieldI6CenterSN_vvvvSJ_SG_vvvESO_EE16TimeInterpolatorISG_S8_S8_S8_E20ImmersedBoundaryGridISG_8Periodic14RightConnected7Bounded28OrthogonalSphericalShellGridISG_SU_SV_SW_28StaticVerticalDiscretizationISF_ISG_Li1ESH_ISG_Li1ELi1E5_35__EESF_ISG_Li1ESH_ISG_Li1ELi1E5_34__EES10_S12_E8TripolarIS8_S8_S8_ESF_ISG_Li2ESH_ISG_Li2ELi1E9_194__99_EES17_S17_S17_vE16GridFittedBottomISO_23CenterImmersedConditionEvvvESE_I8__u___v_S7_ISF_ISG_Li4ESH_ISG_Li4ELi1E17_366__186__1__24_EES1E_EESE_I8__T___q_S1F_ES1E_SE_I23__shortwave___longwave_S1F_ESE_I14__rain___snow_S1F_E8InMemoryIvE5Clamp#1087$par58"(%arg0: memref<1x99x194xf64, 1>, %arg1: memref<1x99x194xf64, 1>, %arg2: memref<1x99x194xf64, 1>, %arg3: memref<1x99x194xf64, 1>, %arg4: memref<1x99x194xf64, 1>, %arg5: memref<1x99x194xf64, 1>, %arg6: memref<1x99x194xf64, 1>, %arg7: memref<1x99x194xf64, 1>, %arg8: memref<1x99x194xf64, 1>, %arg9: memref<1x99x194xf64, 1>, %arg10: memref<99x194xf64, 1>, %arg11: memref<99x194xf64, 1>, %arg12: memref<99x194xf64, 1>, %arg13: memref<24x1x186x366xf64, 1>, %arg14: memref<24x1x186x366xf64, 1>, %arg15: memref<24x1x186x366xf64, 1>, %arg16: memref<24x1x186x366xf64, 1>, %arg17: memref<24x1x186x366xf64, 1>, %arg18: memref<24x1x186x366xf64, 1>, %arg19: memref<24x1x186x366xf64, 1>, %arg20: memref<24x1x186x366xf64, 1>, %arg21: memref<24x1x186x366xf64, 1>) {
// CHECK-NEXT:    %c68079 = arith.constant 68079 : index
// CHECK-NEXT:    %c68078 = arith.constant 68078 : index
// CHECK-NEXT:    %c3 = arith.constant 3 : index
// CHECK-NEXT:    %c2 = arith.constant 2 : index
// CHECK-NEXT:    %c3_i64 = arith.constant 3 : i64
// CHECK-NEXT:    %cst = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:    %cst_0 = arith.constant 0.000000e+00 : f64
// CHECK-NEXT:    %c2_i64 = arith.constant 2 : i64
// CHECK-NEXT:    %c366_i64 = arith.constant 366 : i64
// CHECK-NEXT:    %cst_1 = arith.constant 0.31944444444444442 : f64
// CHECK-NEXT:    %cst_2 = arith.constant 0.68055555555555558 : f64
// CHECK-NEXT:    %cst_3 = arith.constant 0.017453292519943295 : f64
// CHECK-NEXT:    %cst_4 = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:    %0 = "enzymexla.memref2pointer"(%arg13) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    %1 = "enzymexla.memref2pointer"(%arg14) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    %2 = "enzymexla.memref2pointer"(%arg15) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    %3 = "enzymexla.memref2pointer"(%arg16) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    %4 = "enzymexla.memref2pointer"(%arg17) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    %5 = "enzymexla.memref2pointer"(%arg18) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    %6 = "enzymexla.memref2pointer"(%arg19) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    %7 = "enzymexla.memref2pointer"(%arg20) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    %8 = "enzymexla.memref2pointer"(%arg21) : (memref<24x1x186x366xf64, 1>) -> !llvm.ptr<1>
// CHECK-NEXT:    affine.parallel (%arg22, %arg23) = (0, 0) to (87, 182) {
// CHECK-NEXT:      %9 = affine.load %arg8[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      %10 = affine.load %arg9[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      %11 = arith.fptosi %9 : f64 to i64
// CHECK-NEXT:      %12 = arith.remf %9, %cst : f64
// CHECK-NEXT:      %13 = arith.cmpf oeq, %12, %cst_0 : f64
// CHECK-NEXT:      %14 = math.copysign %12, %cst : f64
// CHECK-NEXT:      %15 = arith.cmpf olt, %cst_0, %12 : f64
// CHECK-NEXT:      %16 = arith.addf %12, %cst : f64
// CHECK-NEXT:      %17 = arith.select %15, %12, %16 {fastmathFlags = #llvm.fastmath<none>} : f64
// CHECK-NEXT:      %18 = arith.select %13, %14, %17 : f64
// CHECK-NEXT:      %19 = arith.fptosi %10 : f64 to i64
// CHECK-NEXT:      %20 = arith.remf %10, %cst : f64
// CHECK-NEXT:      %21 = arith.cmpf oeq, %20, %cst_0 : f64
// CHECK-NEXT:      %22 = math.copysign %20, %cst : f64
// CHECK-NEXT:      %23 = arith.cmpf olt, %cst_0, %20 : f64
// CHECK-NEXT:      %24 = arith.addf %20, %cst : f64
// CHECK-NEXT:      %25 = arith.select %23, %20, %24 {fastmathFlags = #llvm.fastmath<none>} : f64
// CHECK-NEXT:      %26 = arith.select %21, %22, %25 : f64
// CHECK-NEXT:      %27 = arith.subf %cst, %18 : f64
// CHECK-NEXT:      %28 = arith.subf %cst, %26 : f64
// CHECK-NEXT:      %29 = arith.mulf %27, %28 : f64
// CHECK-NEXT:      %30 = arith.addi %19, %c2_i64 : i64
// CHECK-NEXT:      %31 = arith.muli %30, %c366_i64 : i64
// CHECK-NEXT:      %32 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %33 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %34 = arith.addi %32, %33 : index
// CHECK-NEXT:      %35 = "enzymexla.pointer2memref"(%0) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %36 = arith.addi %34, %c2 : index
// CHECK-NEXT:      %37 = memref.load %35[%36] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %38 = arith.mulf %29, %37 : f64
// CHECK-NEXT:      %39 = arith.mulf %29, %cst_0 : f64
// CHECK-NEXT:      %40 = arith.mulf %39, %37 : f64
// CHECK-NEXT:      %41 = arith.mulf %27, %26 : f64
// CHECK-NEXT:      %42 = arith.addi %19, %c3_i64 : i64
// CHECK-NEXT:      %43 = arith.muli %42, %c366_i64 : i64
// CHECK-NEXT:      %44 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %45 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %46 = arith.addi %44, %45 : index
// CHECK-NEXT:      %47 = "enzymexla.pointer2memref"(%0) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %48 = arith.addi %46, %c2 : index
// CHECK-NEXT:      %49 = memref.load %47[%48] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %50 = arith.mulf %41, %49 : f64
// CHECK-NEXT:      %51 = arith.mulf %41, %cst_0 : f64
// CHECK-NEXT:      %52 = arith.mulf %51, %49 : f64
// CHECK-NEXT:      %53 = arith.mulf %18, %28 : f64
// CHECK-NEXT:      %54 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %55 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %56 = arith.addi %54, %55 : index
// CHECK-NEXT:      %57 = "enzymexla.pointer2memref"(%0) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %58 = arith.addi %56, %c3 : index
// CHECK-NEXT:      %59 = memref.load %57[%58] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %60 = arith.mulf %53, %59 : f64
// CHECK-NEXT:      %61 = arith.mulf %53, %cst_0 : f64
// CHECK-NEXT:      %62 = arith.mulf %61, %59 : f64
// CHECK-NEXT:      %63 = arith.mulf %18, %26 : f64
// CHECK-NEXT:      %64 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %65 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %66 = arith.addi %64, %65 : index
// CHECK-NEXT:      %67 = "enzymexla.pointer2memref"(%0) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %68 = arith.addi %66, %c3 : index
// CHECK-NEXT:      %69 = memref.load %67[%68] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %70 = arith.mulf %63, %69 : f64
// CHECK-NEXT:      %71 = arith.mulf %63, %cst_0 : f64
// CHECK-NEXT:      %72 = arith.mulf %71, %69 : f64
// CHECK-NEXT:      %73 = arith.addf %38, %40 : f64
// CHECK-NEXT:      %74 = arith.addf %73, %50 : f64
// CHECK-NEXT:      %75 = arith.addf %74, %52 : f64
// CHECK-NEXT:      %76 = arith.addf %75, %60 : f64
// CHECK-NEXT:      %77 = arith.addf %76, %62 : f64
// CHECK-NEXT:      %78 = arith.addf %77, %70 : f64
// CHECK-NEXT:      %79 = arith.addf %78, %72 : f64
// CHECK-NEXT:      %80 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %81 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %82 = arith.addi %80, %81 : index
// CHECK-NEXT:      %83 = "enzymexla.pointer2memref"(%0) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %84 = arith.addi %82, %c68078 : index
// CHECK-NEXT:      %85 = memref.load %83[%84] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %86 = arith.mulf %29, %85 : f64
// CHECK-NEXT:      %87 = arith.mulf %39, %85 : f64
// CHECK-NEXT:      %88 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %89 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %90 = arith.addi %88, %89 : index
// CHECK-NEXT:      %91 = "enzymexla.pointer2memref"(%0) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %92 = arith.addi %90, %c68078 : index
// CHECK-NEXT:      %93 = memref.load %91[%92] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %94 = arith.mulf %41, %93 : f64
// CHECK-NEXT:      %95 = arith.mulf %51, %93 : f64
// CHECK-NEXT:      %96 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %97 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %98 = arith.addi %96, %97 : index
// CHECK-NEXT:      %99 = "enzymexla.pointer2memref"(%0) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %100 = arith.addi %98, %c68079 : index
// CHECK-NEXT:      %101 = memref.load %99[%100] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %102 = arith.mulf %53, %101 : f64
// CHECK-NEXT:      %103 = arith.mulf %61, %101 : f64
// CHECK-NEXT:      %104 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %105 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %106 = arith.addi %104, %105 : index
// CHECK-NEXT:      %107 = "enzymexla.pointer2memref"(%0) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %108 = arith.addi %106, %c68079 : index
// CHECK-NEXT:      %109 = memref.load %107[%108] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %110 = arith.mulf %63, %109 : f64
// CHECK-NEXT:      %111 = arith.mulf %71, %109 : f64
// CHECK-NEXT:      %112 = arith.addf %86, %87 : f64
// CHECK-NEXT:      %113 = arith.addf %112, %94 : f64
// CHECK-NEXT:      %114 = arith.addf %113, %95 : f64
// CHECK-NEXT:      %115 = arith.addf %114, %102 : f64
// CHECK-NEXT:      %116 = arith.addf %115, %103 : f64
// CHECK-NEXT:      %117 = arith.addf %116, %110 : f64
// CHECK-NEXT:      %118 = arith.addf %117, %111 : f64
// CHECK-NEXT:      %119 = arith.mulf %118, %cst_1 : f64
// CHECK-NEXT:      %120 = arith.mulf %79, %cst_2 : f64
// CHECK-NEXT:      %121 = arith.addf %119, %120 : f64
// CHECK-NEXT:      %122 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %123 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %124 = arith.addi %122, %123 : index
// CHECK-NEXT:      %125 = "enzymexla.pointer2memref"(%1) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %126 = arith.addi %124, %c2 : index
// CHECK-NEXT:      %127 = memref.load %125[%126] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %128 = arith.mulf %29, %127 : f64
// CHECK-NEXT:      %129 = arith.mulf %39, %127 : f64
// CHECK-NEXT:      %130 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %131 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %132 = arith.addi %130, %131 : index
// CHECK-NEXT:      %133 = "enzymexla.pointer2memref"(%1) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %134 = arith.addi %132, %c2 : index
// CHECK-NEXT:      %135 = memref.load %133[%134] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %136 = arith.mulf %41, %135 : f64
// CHECK-NEXT:      %137 = arith.mulf %51, %135 : f64
// CHECK-NEXT:      %138 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %139 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %140 = arith.addi %138, %139 : index
// CHECK-NEXT:      %141 = "enzymexla.pointer2memref"(%1) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %142 = arith.addi %140, %c3 : index
// CHECK-NEXT:      %143 = memref.load %141[%142] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %144 = arith.mulf %53, %143 : f64
// CHECK-NEXT:      %145 = arith.mulf %61, %143 : f64
// CHECK-NEXT:      %146 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %147 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %148 = arith.addi %146, %147 : index
// CHECK-NEXT:      %149 = "enzymexla.pointer2memref"(%1) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %150 = arith.addi %148, %c3 : index
// CHECK-NEXT:      %151 = memref.load %149[%150] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %152 = arith.mulf %63, %151 : f64
// CHECK-NEXT:      %153 = arith.mulf %71, %151 : f64
// CHECK-NEXT:      %154 = arith.addf %128, %129 : f64
// CHECK-NEXT:      %155 = arith.addf %154, %136 : f64
// CHECK-NEXT:      %156 = arith.addf %155, %137 : f64
// CHECK-NEXT:      %157 = arith.addf %156, %144 : f64
// CHECK-NEXT:      %158 = arith.addf %157, %145 : f64
// CHECK-NEXT:      %159 = arith.addf %158, %152 : f64
// CHECK-NEXT:      %160 = arith.addf %159, %153 : f64
// CHECK-NEXT:      %161 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %162 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %163 = arith.addi %161, %162 : index
// CHECK-NEXT:      %164 = "enzymexla.pointer2memref"(%1) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %165 = arith.addi %163, %c68078 : index
// CHECK-NEXT:      %166 = memref.load %164[%165] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %167 = arith.mulf %29, %166 : f64
// CHECK-NEXT:      %168 = arith.mulf %39, %166 : f64
// CHECK-NEXT:      %169 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %170 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %171 = arith.addi %169, %170 : index
// CHECK-NEXT:      %172 = "enzymexla.pointer2memref"(%1) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %173 = arith.addi %171, %c68078 : index
// CHECK-NEXT:      %174 = memref.load %172[%173] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %175 = arith.mulf %41, %174 : f64
// CHECK-NEXT:      %176 = arith.mulf %51, %174 : f64
// CHECK-NEXT:      %177 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %178 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %179 = arith.addi %177, %178 : index
// CHECK-NEXT:      %180 = "enzymexla.pointer2memref"(%1) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %181 = arith.addi %179, %c68079 : index
// CHECK-NEXT:      %182 = memref.load %180[%181] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %183 = arith.mulf %53, %182 : f64
// CHECK-NEXT:      %184 = arith.mulf %61, %182 : f64
// CHECK-NEXT:      %185 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %186 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %187 = arith.addi %185, %186 : index
// CHECK-NEXT:      %188 = "enzymexla.pointer2memref"(%1) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %189 = arith.addi %187, %c68079 : index
// CHECK-NEXT:      %190 = memref.load %188[%189] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %191 = arith.mulf %63, %190 : f64
// CHECK-NEXT:      %192 = arith.mulf %71, %190 : f64
// CHECK-NEXT:      %193 = arith.addf %167, %168 : f64
// CHECK-NEXT:      %194 = arith.addf %193, %175 : f64
// CHECK-NEXT:      %195 = arith.addf %194, %176 : f64
// CHECK-NEXT:      %196 = arith.addf %195, %183 : f64
// CHECK-NEXT:      %197 = arith.addf %196, %184 : f64
// CHECK-NEXT:      %198 = arith.addf %197, %191 : f64
// CHECK-NEXT:      %199 = arith.addf %198, %192 : f64
// CHECK-NEXT:      %200 = arith.mulf %199, %cst_1 : f64
// CHECK-NEXT:      %201 = arith.mulf %160, %cst_2 : f64
// CHECK-NEXT:      %202 = arith.addf %200, %201 : f64
// CHECK-NEXT:      %203 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %204 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %205 = arith.addi %203, %204 : index
// CHECK-NEXT:      %206 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %207 = arith.addi %205, %c2 : index
// CHECK-NEXT:      %208 = memref.load %206[%207] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %209 = arith.mulf %29, %208 : f64
// CHECK-NEXT:      %210 = arith.mulf %39, %208 : f64
// CHECK-NEXT:      %211 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %212 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %213 = arith.addi %211, %212 : index
// CHECK-NEXT:      %214 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %215 = arith.addi %213, %c2 : index
// CHECK-NEXT:      %216 = memref.load %214[%215] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %217 = arith.mulf %41, %216 : f64
// CHECK-NEXT:      %218 = arith.mulf %51, %216 : f64
// CHECK-NEXT:      %219 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %220 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %221 = arith.addi %219, %220 : index
// CHECK-NEXT:      %222 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %223 = arith.addi %221, %c3 : index
// CHECK-NEXT:      %224 = memref.load %222[%223] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %225 = arith.mulf %53, %224 : f64
// CHECK-NEXT:      %226 = arith.mulf %61, %224 : f64
// CHECK-NEXT:      %227 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %228 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %229 = arith.addi %227, %228 : index
// CHECK-NEXT:      %230 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %231 = arith.addi %229, %c3 : index
// CHECK-NEXT:      %232 = memref.load %230[%231] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %233 = arith.mulf %63, %232 : f64
// CHECK-NEXT:      %234 = arith.mulf %71, %232 : f64
// CHECK-NEXT:      %235 = arith.addf %209, %210 : f64
// CHECK-NEXT:      %236 = arith.addf %235, %217 : f64
// CHECK-NEXT:      %237 = arith.addf %236, %218 : f64
// CHECK-NEXT:      %238 = arith.addf %237, %225 : f64
// CHECK-NEXT:      %239 = arith.addf %238, %226 : f64
// CHECK-NEXT:      %240 = arith.addf %239, %233 : f64
// CHECK-NEXT:      %241 = arith.addf %240, %234 : f64
// CHECK-NEXT:      %242 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %243 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %244 = arith.addi %242, %243 : index
// CHECK-NEXT:      %245 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %246 = arith.addi %244, %c68078 : index
// CHECK-NEXT:      %247 = memref.load %245[%246] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %248 = arith.mulf %29, %247 : f64
// CHECK-NEXT:      %249 = arith.mulf %39, %247 : f64
// CHECK-NEXT:      %250 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %251 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %252 = arith.addi %250, %251 : index
// CHECK-NEXT:      %253 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %254 = arith.addi %252, %c68078 : index
// CHECK-NEXT:      %255 = memref.load %253[%254] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %256 = arith.mulf %41, %255 : f64
// CHECK-NEXT:      %257 = arith.mulf %51, %255 : f64
// CHECK-NEXT:      %258 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %259 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %260 = arith.addi %258, %259 : index
// CHECK-NEXT:      %261 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %262 = arith.addi %260, %c68079 : index
// CHECK-NEXT:      %263 = memref.load %261[%262] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %264 = arith.mulf %53, %263 : f64
// CHECK-NEXT:      %265 = arith.mulf %61, %263 : f64
// CHECK-NEXT:      %266 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %267 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %268 = arith.addi %266, %267 : index
// CHECK-NEXT:      %269 = "enzymexla.pointer2memref"(%2) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %270 = arith.addi %268, %c68079 : index
// CHECK-NEXT:      %271 = memref.load %269[%270] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %272 = arith.mulf %63, %271 : f64
// CHECK-NEXT:      %273 = arith.mulf %71, %271 : f64
// CHECK-NEXT:      %274 = arith.addf %248, %249 : f64
// CHECK-NEXT:      %275 = arith.addf %274, %256 : f64
// CHECK-NEXT:      %276 = arith.addf %275, %257 : f64
// CHECK-NEXT:      %277 = arith.addf %276, %264 : f64
// CHECK-NEXT:      %278 = arith.addf %277, %265 : f64
// CHECK-NEXT:      %279 = arith.addf %278, %272 : f64
// CHECK-NEXT:      %280 = arith.addf %279, %273 : f64
// CHECK-NEXT:      %281 = arith.mulf %280, %cst_1 : f64
// CHECK-NEXT:      %282 = arith.mulf %241, %cst_2 : f64
// CHECK-NEXT:      %283 = arith.addf %281, %282 : f64
// CHECK-NEXT:      %284 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %285 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %286 = arith.addi %284, %285 : index
// CHECK-NEXT:      %287 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %288 = arith.addi %286, %c2 : index
// CHECK-NEXT:      %289 = memref.load %287[%288] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %290 = arith.mulf %29, %289 : f64
// CHECK-NEXT:      %291 = arith.mulf %39, %289 : f64
// CHECK-NEXT:      %292 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %293 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %294 = arith.addi %292, %293 : index
// CHECK-NEXT:      %295 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %296 = arith.addi %294, %c2 : index
// CHECK-NEXT:      %297 = memref.load %295[%296] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %298 = arith.mulf %41, %297 : f64
// CHECK-NEXT:      %299 = arith.mulf %51, %297 : f64
// CHECK-NEXT:      %300 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %301 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %302 = arith.addi %300, %301 : index
// CHECK-NEXT:      %303 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %304 = arith.addi %302, %c3 : index
// CHECK-NEXT:      %305 = memref.load %303[%304] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %306 = arith.mulf %53, %305 : f64
// CHECK-NEXT:      %307 = arith.mulf %61, %305 : f64
// CHECK-NEXT:      %308 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %309 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %310 = arith.addi %308, %309 : index
// CHECK-NEXT:      %311 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %312 = arith.addi %310, %c3 : index
// CHECK-NEXT:      %313 = memref.load %311[%312] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %314 = arith.mulf %63, %313 : f64
// CHECK-NEXT:      %315 = arith.mulf %71, %313 : f64
// CHECK-NEXT:      %316 = arith.addf %290, %291 : f64
// CHECK-NEXT:      %317 = arith.addf %316, %298 : f64
// CHECK-NEXT:      %318 = arith.addf %317, %299 : f64
// CHECK-NEXT:      %319 = arith.addf %318, %306 : f64
// CHECK-NEXT:      %320 = arith.addf %319, %307 : f64
// CHECK-NEXT:      %321 = arith.addf %320, %314 : f64
// CHECK-NEXT:      %322 = arith.addf %321, %315 : f64
// CHECK-NEXT:      %323 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %324 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %325 = arith.addi %323, %324 : index
// CHECK-NEXT:      %326 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %327 = arith.addi %325, %c68078 : index
// CHECK-NEXT:      %328 = memref.load %326[%327] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %329 = arith.mulf %29, %328 : f64
// CHECK-NEXT:      %330 = arith.mulf %39, %328 : f64
// CHECK-NEXT:      %331 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %332 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %333 = arith.addi %331, %332 : index
// CHECK-NEXT:      %334 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %335 = arith.addi %333, %c68078 : index
// CHECK-NEXT:      %336 = memref.load %334[%335] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %337 = arith.mulf %41, %336 : f64
// CHECK-NEXT:      %338 = arith.mulf %51, %336 : f64
// CHECK-NEXT:      %339 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %340 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %341 = arith.addi %339, %340 : index
// CHECK-NEXT:      %342 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %343 = arith.addi %341, %c68079 : index
// CHECK-NEXT:      %344 = memref.load %342[%343] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %345 = arith.mulf %53, %344 : f64
// CHECK-NEXT:      %346 = arith.mulf %61, %344 : f64
// CHECK-NEXT:      %347 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %348 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %349 = arith.addi %347, %348 : index
// CHECK-NEXT:      %350 = "enzymexla.pointer2memref"(%3) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %351 = arith.addi %349, %c68079 : index
// CHECK-NEXT:      %352 = memref.load %350[%351] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %353 = arith.mulf %63, %352 : f64
// CHECK-NEXT:      %354 = arith.mulf %71, %352 : f64
// CHECK-NEXT:      %355 = arith.addf %329, %330 : f64
// CHECK-NEXT:      %356 = arith.addf %355, %337 : f64
// CHECK-NEXT:      %357 = arith.addf %356, %338 : f64
// CHECK-NEXT:      %358 = arith.addf %357, %345 : f64
// CHECK-NEXT:      %359 = arith.addf %358, %346 : f64
// CHECK-NEXT:      %360 = arith.addf %359, %353 : f64
// CHECK-NEXT:      %361 = arith.addf %360, %354 : f64
// CHECK-NEXT:      %362 = arith.mulf %361, %cst_1 : f64
// CHECK-NEXT:      %363 = arith.mulf %322, %cst_2 : f64
// CHECK-NEXT:      %364 = arith.addf %362, %363 : f64
// CHECK-NEXT:      %365 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %366 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %367 = arith.addi %365, %366 : index
// CHECK-NEXT:      %368 = "enzymexla.pointer2memref"(%4) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %369 = arith.addi %367, %c2 : index
// CHECK-NEXT:      %370 = memref.load %368[%369] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %371 = arith.mulf %29, %370 : f64
// CHECK-NEXT:      %372 = arith.mulf %39, %370 : f64
// CHECK-NEXT:      %373 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %374 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %375 = arith.addi %373, %374 : index
// CHECK-NEXT:      %376 = "enzymexla.pointer2memref"(%4) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %377 = arith.addi %375, %c2 : index
// CHECK-NEXT:      %378 = memref.load %376[%377] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %379 = arith.mulf %41, %378 : f64
// CHECK-NEXT:      %380 = arith.mulf %51, %378 : f64
// CHECK-NEXT:      %381 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %382 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %383 = arith.addi %381, %382 : index
// CHECK-NEXT:      %384 = "enzymexla.pointer2memref"(%4) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %385 = arith.addi %383, %c3 : index
// CHECK-NEXT:      %386 = memref.load %384[%385] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %387 = arith.mulf %53, %386 : f64
// CHECK-NEXT:      %388 = arith.mulf %61, %386 : f64
// CHECK-NEXT:      %389 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %390 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %391 = arith.addi %389, %390 : index
// CHECK-NEXT:      %392 = "enzymexla.pointer2memref"(%4) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %393 = arith.addi %391, %c3 : index
// CHECK-NEXT:      %394 = memref.load %392[%393] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %395 = arith.mulf %63, %394 : f64
// CHECK-NEXT:      %396 = arith.mulf %71, %394 : f64
// CHECK-NEXT:      %397 = arith.addf %371, %372 : f64
// CHECK-NEXT:      %398 = arith.addf %397, %379 : f64
// CHECK-NEXT:      %399 = arith.addf %398, %380 : f64
// CHECK-NEXT:      %400 = arith.addf %399, %387 : f64
// CHECK-NEXT:      %401 = arith.addf %400, %388 : f64
// CHECK-NEXT:      %402 = arith.addf %401, %395 : f64
// CHECK-NEXT:      %403 = arith.addf %402, %396 : f64
// CHECK-NEXT:      %404 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %405 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %406 = arith.addi %404, %405 : index
// CHECK-NEXT:      %407 = "enzymexla.pointer2memref"(%4) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %408 = arith.addi %406, %c68078 : index
// CHECK-NEXT:      %409 = memref.load %407[%408] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %410 = arith.mulf %29, %409 : f64
// CHECK-NEXT:      %411 = arith.mulf %39, %409 : f64
// CHECK-NEXT:      %412 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %413 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %414 = arith.addi %412, %413 : index
// CHECK-NEXT:      %415 = "enzymexla.pointer2memref"(%4) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %416 = arith.addi %414, %c68078 : index
// CHECK-NEXT:      %417 = memref.load %415[%416] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %418 = arith.mulf %41, %417 : f64
// CHECK-NEXT:      %419 = arith.mulf %51, %417 : f64
// CHECK-NEXT:      %420 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %421 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %422 = arith.addi %420, %421 : index
// CHECK-NEXT:      %423 = "enzymexla.pointer2memref"(%4) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %424 = arith.addi %422, %c68079 : index
// CHECK-NEXT:      %425 = memref.load %423[%424] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %426 = arith.mulf %53, %425 : f64
// CHECK-NEXT:      %427 = arith.mulf %61, %425 : f64
// CHECK-NEXT:      %428 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %429 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %430 = arith.addi %428, %429 : index
// CHECK-NEXT:      %431 = "enzymexla.pointer2memref"(%4) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %432 = arith.addi %430, %c68079 : index
// CHECK-NEXT:      %433 = memref.load %431[%432] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %434 = arith.mulf %63, %433 : f64
// CHECK-NEXT:      %435 = arith.mulf %71, %433 : f64
// CHECK-NEXT:      %436 = arith.addf %410, %411 : f64
// CHECK-NEXT:      %437 = arith.addf %436, %418 : f64
// CHECK-NEXT:      %438 = arith.addf %437, %419 : f64
// CHECK-NEXT:      %439 = arith.addf %438, %426 : f64
// CHECK-NEXT:      %440 = arith.addf %439, %427 : f64
// CHECK-NEXT:      %441 = arith.addf %440, %434 : f64
// CHECK-NEXT:      %442 = arith.addf %441, %435 : f64
// CHECK-NEXT:      %443 = arith.mulf %442, %cst_1 : f64
// CHECK-NEXT:      %444 = arith.mulf %403, %cst_2 : f64
// CHECK-NEXT:      %445 = arith.addf %443, %444 : f64
// CHECK-NEXT:      %446 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %447 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %448 = arith.addi %446, %447 : index
// CHECK-NEXT:      %449 = "enzymexla.pointer2memref"(%5) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %450 = arith.addi %448, %c2 : index
// CHECK-NEXT:      %451 = memref.load %449[%450] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %452 = arith.mulf %29, %451 : f64
// CHECK-NEXT:      %453 = arith.mulf %39, %451 : f64
// CHECK-NEXT:      %454 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %455 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %456 = arith.addi %454, %455 : index
// CHECK-NEXT:      %457 = "enzymexla.pointer2memref"(%5) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %458 = arith.addi %456, %c2 : index
// CHECK-NEXT:      %459 = memref.load %457[%458] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %460 = arith.mulf %41, %459 : f64
// CHECK-NEXT:      %461 = arith.mulf %51, %459 : f64
// CHECK-NEXT:      %462 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %463 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %464 = arith.addi %462, %463 : index
// CHECK-NEXT:      %465 = "enzymexla.pointer2memref"(%5) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %466 = arith.addi %464, %c3 : index
// CHECK-NEXT:      %467 = memref.load %465[%466] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %468 = arith.mulf %53, %467 : f64
// CHECK-NEXT:      %469 = arith.mulf %61, %467 : f64
// CHECK-NEXT:      %470 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %471 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %472 = arith.addi %470, %471 : index
// CHECK-NEXT:      %473 = "enzymexla.pointer2memref"(%5) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %474 = arith.addi %472, %c3 : index
// CHECK-NEXT:      %475 = memref.load %473[%474] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %476 = arith.mulf %63, %475 : f64
// CHECK-NEXT:      %477 = arith.mulf %71, %475 : f64
// CHECK-NEXT:      %478 = arith.addf %452, %453 : f64
// CHECK-NEXT:      %479 = arith.addf %478, %460 : f64
// CHECK-NEXT:      %480 = arith.addf %479, %461 : f64
// CHECK-NEXT:      %481 = arith.addf %480, %468 : f64
// CHECK-NEXT:      %482 = arith.addf %481, %469 : f64
// CHECK-NEXT:      %483 = arith.addf %482, %476 : f64
// CHECK-NEXT:      %484 = arith.addf %483, %477 : f64
// CHECK-NEXT:      %485 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %486 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %487 = arith.addi %485, %486 : index
// CHECK-NEXT:      %488 = "enzymexla.pointer2memref"(%5) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %489 = arith.addi %487, %c68078 : index
// CHECK-NEXT:      %490 = memref.load %488[%489] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %491 = arith.mulf %29, %490 : f64
// CHECK-NEXT:      %492 = arith.mulf %39, %490 : f64
// CHECK-NEXT:      %493 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %494 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %495 = arith.addi %493, %494 : index
// CHECK-NEXT:      %496 = "enzymexla.pointer2memref"(%5) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %497 = arith.addi %495, %c68078 : index
// CHECK-NEXT:      %498 = memref.load %496[%497] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %499 = arith.mulf %41, %498 : f64
// CHECK-NEXT:      %500 = arith.mulf %51, %498 : f64
// CHECK-NEXT:      %501 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %502 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %503 = arith.addi %501, %502 : index
// CHECK-NEXT:      %504 = "enzymexla.pointer2memref"(%5) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %505 = arith.addi %503, %c68079 : index
// CHECK-NEXT:      %506 = memref.load %504[%505] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %507 = arith.mulf %53, %506 : f64
// CHECK-NEXT:      %508 = arith.mulf %61, %506 : f64
// CHECK-NEXT:      %509 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %510 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %511 = arith.addi %509, %510 : index
// CHECK-NEXT:      %512 = "enzymexla.pointer2memref"(%5) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %513 = arith.addi %511, %c68079 : index
// CHECK-NEXT:      %514 = memref.load %512[%513] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %515 = arith.mulf %63, %514 : f64
// CHECK-NEXT:      %516 = arith.mulf %71, %514 : f64
// CHECK-NEXT:      %517 = arith.addf %491, %492 : f64
// CHECK-NEXT:      %518 = arith.addf %517, %499 : f64
// CHECK-NEXT:      %519 = arith.addf %518, %500 : f64
// CHECK-NEXT:      %520 = arith.addf %519, %507 : f64
// CHECK-NEXT:      %521 = arith.addf %520, %508 : f64
// CHECK-NEXT:      %522 = arith.addf %521, %515 : f64
// CHECK-NEXT:      %523 = arith.addf %522, %516 : f64
// CHECK-NEXT:      %524 = arith.mulf %523, %cst_1 : f64
// CHECK-NEXT:      %525 = arith.mulf %484, %cst_2 : f64
// CHECK-NEXT:      %526 = arith.addf %524, %525 : f64
// CHECK-NEXT:      %527 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %528 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %529 = arith.addi %527, %528 : index
// CHECK-NEXT:      %530 = "enzymexla.pointer2memref"(%6) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %531 = arith.addi %529, %c2 : index
// CHECK-NEXT:      %532 = memref.load %530[%531] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %533 = arith.mulf %29, %532 : f64
// CHECK-NEXT:      %534 = arith.mulf %39, %532 : f64
// CHECK-NEXT:      %535 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %536 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %537 = arith.addi %535, %536 : index
// CHECK-NEXT:      %538 = "enzymexla.pointer2memref"(%6) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %539 = arith.addi %537, %c2 : index
// CHECK-NEXT:      %540 = memref.load %538[%539] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %541 = arith.mulf %41, %540 : f64
// CHECK-NEXT:      %542 = arith.mulf %51, %540 : f64
// CHECK-NEXT:      %543 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %544 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %545 = arith.addi %543, %544 : index
// CHECK-NEXT:      %546 = "enzymexla.pointer2memref"(%6) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %547 = arith.addi %545, %c3 : index
// CHECK-NEXT:      %548 = memref.load %546[%547] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %549 = arith.mulf %53, %548 : f64
// CHECK-NEXT:      %550 = arith.mulf %61, %548 : f64
// CHECK-NEXT:      %551 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %552 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %553 = arith.addi %551, %552 : index
// CHECK-NEXT:      %554 = "enzymexla.pointer2memref"(%6) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %555 = arith.addi %553, %c3 : index
// CHECK-NEXT:      %556 = memref.load %554[%555] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %557 = arith.mulf %63, %556 : f64
// CHECK-NEXT:      %558 = arith.mulf %71, %556 : f64
// CHECK-NEXT:      %559 = arith.addf %533, %534 : f64
// CHECK-NEXT:      %560 = arith.addf %559, %541 : f64
// CHECK-NEXT:      %561 = arith.addf %560, %542 : f64
// CHECK-NEXT:      %562 = arith.addf %561, %549 : f64
// CHECK-NEXT:      %563 = arith.addf %562, %550 : f64
// CHECK-NEXT:      %564 = arith.addf %563, %557 : f64
// CHECK-NEXT:      %565 = arith.addf %564, %558 : f64
// CHECK-NEXT:      %566 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %567 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %568 = arith.addi %566, %567 : index
// CHECK-NEXT:      %569 = "enzymexla.pointer2memref"(%6) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %570 = arith.addi %568, %c68078 : index
// CHECK-NEXT:      %571 = memref.load %569[%570] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %572 = arith.mulf %29, %571 : f64
// CHECK-NEXT:      %573 = arith.mulf %39, %571 : f64
// CHECK-NEXT:      %574 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %575 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %576 = arith.addi %574, %575 : index
// CHECK-NEXT:      %577 = "enzymexla.pointer2memref"(%6) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %578 = arith.addi %576, %c68078 : index
// CHECK-NEXT:      %579 = memref.load %577[%578] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %580 = arith.mulf %41, %579 : f64
// CHECK-NEXT:      %581 = arith.mulf %51, %579 : f64
// CHECK-NEXT:      %582 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %583 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %584 = arith.addi %582, %583 : index
// CHECK-NEXT:      %585 = "enzymexla.pointer2memref"(%6) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %586 = arith.addi %584, %c68079 : index
// CHECK-NEXT:      %587 = memref.load %585[%586] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %588 = arith.mulf %53, %587 : f64
// CHECK-NEXT:      %589 = arith.mulf %61, %587 : f64
// CHECK-NEXT:      %590 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %591 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %592 = arith.addi %590, %591 : index
// CHECK-NEXT:      %593 = "enzymexla.pointer2memref"(%6) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %594 = arith.addi %592, %c68079 : index
// CHECK-NEXT:      %595 = memref.load %593[%594] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %596 = arith.mulf %63, %595 : f64
// CHECK-NEXT:      %597 = arith.mulf %71, %595 : f64
// CHECK-NEXT:      %598 = arith.addf %572, %573 : f64
// CHECK-NEXT:      %599 = arith.addf %598, %580 : f64
// CHECK-NEXT:      %600 = arith.addf %599, %581 : f64
// CHECK-NEXT:      %601 = arith.addf %600, %588 : f64
// CHECK-NEXT:      %602 = arith.addf %601, %589 : f64
// CHECK-NEXT:      %603 = arith.addf %602, %596 : f64
// CHECK-NEXT:      %604 = arith.addf %603, %597 : f64
// CHECK-NEXT:      %605 = arith.mulf %604, %cst_1 : f64
// CHECK-NEXT:      %606 = arith.mulf %565, %cst_2 : f64
// CHECK-NEXT:      %607 = arith.addf %605, %606 : f64
// CHECK-NEXT:      %608 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %609 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %610 = arith.addi %608, %609 : index
// CHECK-NEXT:      %611 = "enzymexla.pointer2memref"(%7) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %612 = arith.addi %610, %c2 : index
// CHECK-NEXT:      %613 = memref.load %611[%612] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %614 = arith.mulf %29, %613 : f64
// CHECK-NEXT:      %615 = arith.mulf %39, %613 : f64
// CHECK-NEXT:      %616 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %617 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %618 = arith.addi %616, %617 : index
// CHECK-NEXT:      %619 = "enzymexla.pointer2memref"(%7) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %620 = arith.addi %618, %c2 : index
// CHECK-NEXT:      %621 = memref.load %619[%620] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %622 = arith.mulf %41, %621 : f64
// CHECK-NEXT:      %623 = arith.mulf %51, %621 : f64
// CHECK-NEXT:      %624 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %625 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %626 = arith.addi %624, %625 : index
// CHECK-NEXT:      %627 = "enzymexla.pointer2memref"(%7) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %628 = arith.addi %626, %c3 : index
// CHECK-NEXT:      %629 = memref.load %627[%628] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %630 = arith.mulf %53, %629 : f64
// CHECK-NEXT:      %631 = arith.mulf %61, %629 : f64
// CHECK-NEXT:      %632 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %633 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %634 = arith.addi %632, %633 : index
// CHECK-NEXT:      %635 = "enzymexla.pointer2memref"(%7) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %636 = arith.addi %634, %c3 : index
// CHECK-NEXT:      %637 = memref.load %635[%636] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %638 = arith.mulf %63, %637 : f64
// CHECK-NEXT:      %639 = arith.mulf %71, %637 : f64
// CHECK-NEXT:      %640 = arith.addf %614, %615 : f64
// CHECK-NEXT:      %641 = arith.addf %640, %622 : f64
// CHECK-NEXT:      %642 = arith.addf %641, %623 : f64
// CHECK-NEXT:      %643 = arith.addf %642, %630 : f64
// CHECK-NEXT:      %644 = arith.addf %643, %631 : f64
// CHECK-NEXT:      %645 = arith.addf %644, %638 : f64
// CHECK-NEXT:      %646 = arith.addf %645, %639 : f64
// CHECK-NEXT:      %647 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %648 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %649 = arith.addi %647, %648 : index
// CHECK-NEXT:      %650 = "enzymexla.pointer2memref"(%7) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %651 = arith.addi %649, %c68078 : index
// CHECK-NEXT:      %652 = memref.load %650[%651] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %653 = arith.mulf %29, %652 : f64
// CHECK-NEXT:      %654 = arith.mulf %39, %652 : f64
// CHECK-NEXT:      %655 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %656 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %657 = arith.addi %655, %656 : index
// CHECK-NEXT:      %658 = "enzymexla.pointer2memref"(%7) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %659 = arith.addi %657, %c68078 : index
// CHECK-NEXT:      %660 = memref.load %658[%659] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %661 = arith.mulf %41, %660 : f64
// CHECK-NEXT:      %662 = arith.mulf %51, %660 : f64
// CHECK-NEXT:      %663 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %664 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %665 = arith.addi %663, %664 : index
// CHECK-NEXT:      %666 = "enzymexla.pointer2memref"(%7) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %667 = arith.addi %665, %c68079 : index
// CHECK-NEXT:      %668 = memref.load %666[%667] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %669 = arith.mulf %53, %668 : f64
// CHECK-NEXT:      %670 = arith.mulf %61, %668 : f64
// CHECK-NEXT:      %671 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %672 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %673 = arith.addi %671, %672 : index
// CHECK-NEXT:      %674 = "enzymexla.pointer2memref"(%7) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %675 = arith.addi %673, %c68079 : index
// CHECK-NEXT:      %676 = memref.load %674[%675] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %677 = arith.mulf %63, %676 : f64
// CHECK-NEXT:      %678 = arith.mulf %71, %676 : f64
// CHECK-NEXT:      %679 = arith.addf %653, %654 : f64
// CHECK-NEXT:      %680 = arith.addf %679, %661 : f64
// CHECK-NEXT:      %681 = arith.addf %680, %662 : f64
// CHECK-NEXT:      %682 = arith.addf %681, %669 : f64
// CHECK-NEXT:      %683 = arith.addf %682, %670 : f64
// CHECK-NEXT:      %684 = arith.addf %683, %677 : f64
// CHECK-NEXT:      %685 = arith.addf %684, %678 : f64
// CHECK-NEXT:      %686 = arith.mulf %685, %cst_1 : f64
// CHECK-NEXT:      %687 = arith.mulf %646, %cst_2 : f64
// CHECK-NEXT:      %688 = arith.addf %686, %687 : f64
// CHECK-NEXT:      %689 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %690 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %691 = arith.addi %689, %690 : index
// CHECK-NEXT:      %692 = "enzymexla.pointer2memref"(%8) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %693 = arith.addi %691, %c2 : index
// CHECK-NEXT:      %694 = memref.load %692[%693] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %695 = arith.mulf %29, %694 : f64
// CHECK-NEXT:      %696 = arith.mulf %39, %694 : f64
// CHECK-NEXT:      %697 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %698 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %699 = arith.addi %697, %698 : index
// CHECK-NEXT:      %700 = "enzymexla.pointer2memref"(%8) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %701 = arith.addi %699, %c2 : index
// CHECK-NEXT:      %702 = memref.load %700[%701] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %703 = arith.mulf %41, %702 : f64
// CHECK-NEXT:      %704 = arith.mulf %51, %702 : f64
// CHECK-NEXT:      %705 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %706 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %707 = arith.addi %705, %706 : index
// CHECK-NEXT:      %708 = "enzymexla.pointer2memref"(%8) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %709 = arith.addi %707, %c3 : index
// CHECK-NEXT:      %710 = memref.load %708[%709] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %711 = arith.mulf %53, %710 : f64
// CHECK-NEXT:      %712 = arith.mulf %61, %710 : f64
// CHECK-NEXT:      %713 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %714 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %715 = arith.addi %713, %714 : index
// CHECK-NEXT:      %716 = "enzymexla.pointer2memref"(%8) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %717 = arith.addi %715, %c3 : index
// CHECK-NEXT:      %718 = memref.load %716[%717] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %719 = arith.mulf %63, %718 : f64
// CHECK-NEXT:      %720 = arith.mulf %71, %718 : f64
// CHECK-NEXT:      %721 = arith.addf %695, %696 : f64
// CHECK-NEXT:      %722 = arith.addf %721, %703 : f64
// CHECK-NEXT:      %723 = arith.addf %722, %704 : f64
// CHECK-NEXT:      %724 = arith.addf %723, %711 : f64
// CHECK-NEXT:      %725 = arith.addf %724, %712 : f64
// CHECK-NEXT:      %726 = arith.addf %725, %719 : f64
// CHECK-NEXT:      %727 = arith.addf %726, %720 : f64
// CHECK-NEXT:      %728 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %729 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %730 = arith.addi %728, %729 : index
// CHECK-NEXT:      %731 = "enzymexla.pointer2memref"(%8) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %732 = arith.addi %730, %c68078 : index
// CHECK-NEXT:      %733 = memref.load %731[%732] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %734 = arith.mulf %29, %733 : f64
// CHECK-NEXT:      %735 = arith.mulf %39, %733 : f64
// CHECK-NEXT:      %736 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %737 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %738 = arith.addi %736, %737 : index
// CHECK-NEXT:      %739 = "enzymexla.pointer2memref"(%8) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %740 = arith.addi %738, %c68078 : index
// CHECK-NEXT:      %741 = memref.load %739[%740] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %742 = arith.mulf %41, %741 : f64
// CHECK-NEXT:      %743 = arith.mulf %51, %741 : f64
// CHECK-NEXT:      %744 = arith.index_cast %31 : i64 to index
// CHECK-NEXT:      %745 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %746 = arith.addi %744, %745 : index
// CHECK-NEXT:      %747 = "enzymexla.pointer2memref"(%8) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %748 = arith.addi %746, %c68079 : index
// CHECK-NEXT:      %749 = memref.load %747[%748] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %750 = arith.mulf %53, %749 : f64
// CHECK-NEXT:      %751 = arith.mulf %61, %749 : f64
// CHECK-NEXT:      %752 = arith.index_cast %43 : i64 to index
// CHECK-NEXT:      %753 = arith.index_cast %11 : i64 to index
// CHECK-NEXT:      %754 = arith.addi %752, %753 : index
// CHECK-NEXT:      %755 = "enzymexla.pointer2memref"(%8) : (!llvm.ptr<1>) -> memref<?xf64, 1 : index>
// CHECK-NEXT:      %756 = arith.addi %754, %c68079 : index
// CHECK-NEXT:      %757 = memref.load %755[%756] alignment(8) {ordering = 0 : i64, tbaa = [#tbaa_tag]} : memref<?xf64, 1 : index>
// CHECK-NEXT:      %758 = arith.mulf %63, %757 : f64
// CHECK-NEXT:      %759 = arith.mulf %71, %757 : f64
// CHECK-NEXT:      %760 = arith.addf %734, %735 : f64
// CHECK-NEXT:      %761 = arith.addf %760, %742 : f64
// CHECK-NEXT:      %762 = arith.addf %761, %743 : f64
// CHECK-NEXT:      %763 = arith.addf %762, %750 : f64
// CHECK-NEXT:      %764 = arith.addf %763, %751 : f64
// CHECK-NEXT:      %765 = arith.addf %764, %758 : f64
// CHECK-NEXT:      %766 = arith.addf %765, %759 : f64
// CHECK-NEXT:      %767 = arith.mulf %766, %cst_1 : f64
// CHECK-NEXT:      %768 = arith.mulf %727, %cst_2 : f64
// CHECK-NEXT:      %769 = arith.addf %767, %768 : f64
// CHECK-NEXT:      %770 = arith.addf %688, %769 : f64
// CHECK-NEXT:      %771 = affine.load %arg10[%arg22 + 7, %arg23 + 7] : memref<99x194xf64, 1>
// CHECK-NEXT:      %772 = affine.load %arg10[%arg22 + 6, %arg23 + 7] : memref<99x194xf64, 1>
// CHECK-NEXT:      %773 = affine.load %arg10[%arg22 + 7, %arg23 + 6] : memref<99x194xf64, 1>
// CHECK-NEXT:      %774 = affine.load %arg10[%arg22 + 6, %arg23 + 6] : memref<99x194xf64, 1>
// CHECK-NEXT:      %775 = affine.load %arg12[%arg22 + 6, %arg23 + 7] : memref<99x194xf64, 1>
// CHECK-NEXT:      %776 = affine.load %arg12[%arg22 + 6, %arg23 + 6] : memref<99x194xf64, 1>
// CHECK-NEXT:      %777 = affine.load %arg11[%arg22 + 7, %arg23 + 6] : memref<99x194xf64, 1>
// CHECK-NEXT:      %778 = affine.load %arg11[%arg22 + 6, %arg23 + 6] : memref<99x194xf64, 1>
// CHECK-NEXT:      %779 = arith.subf %771, %772 : f64
// CHECK-NEXT:      %780 = arith.mulf %779, %cst_3 : f64
// CHECK-NEXT:      %781 = arith.divf %780, %775 : f64
// CHECK-NEXT:      %782 = arith.subf %773, %774 : f64
// CHECK-NEXT:      %783 = arith.mulf %782, %cst_3 : f64
// CHECK-NEXT:      %784 = arith.divf %783, %776 : f64
// CHECK-NEXT:      %785 = arith.addf %781, %784 : f64
// CHECK-NEXT:      %786 = arith.divf %785, %cst_4 : f64
// CHECK-NEXT:      %787 = arith.subf %771, %773 : f64
// CHECK-NEXT:      %788 = arith.mulf %787, %cst_3 : f64
// CHECK-NEXT:      %789 = arith.divf %788, %777 : f64
// CHECK-NEXT:      %790 = arith.subf %772, %774 : f64
// CHECK-NEXT:      %791 = arith.mulf %790, %cst_3 : f64
// CHECK-NEXT:      %792 = arith.divf %791, %778 : f64
// CHECK-NEXT:      %793 = arith.addf %789, %792 : f64
// CHECK-NEXT:      %794 = arith.negf %793 : f64
// CHECK-NEXT:      %795 = arith.divf %794, %cst_4 : f64
// CHECK-NEXT:      %796 = arith.mulf %786, %786 : f64
// CHECK-NEXT:      %797 = arith.mulf %795, %795 : f64
// CHECK-NEXT:      %798 = arith.addf %796, %797 : f64
// CHECK-NEXT:      %799 = math.sqrt %798 : f64
// CHECK-NEXT:      %800 = arith.divf %786, %799 : f64
// CHECK-NEXT:      %801 = arith.divf %795, %799 : f64
// CHECK-NEXT:      %802 = arith.mulf %121, %800 : f64
// CHECK-NEXT:      %803 = arith.mulf %202, %801 : f64
// CHECK-NEXT:      %804 = arith.addf %802, %803 : f64
// CHECK-NEXT:      %805 = arith.negf %121 : f64
// CHECK-NEXT:      %806 = arith.mulf %805, %801 : f64
// CHECK-NEXT:      %807 = arith.mulf %202, %800 : f64
// CHECK-NEXT:      %808 = arith.addf %807, %806 : f64
// CHECK-NEXT:      affine.store %804, %arg0[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      affine.store %808, %arg1[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      affine.store %283, %arg2[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      affine.store %445, %arg3[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      affine.store %364, %arg4[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      affine.store %526, %arg5[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      affine.store %607, %arg6[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:      affine.store %770, %arg7[0, %arg22 + 6, %arg23 + 6] : memref<1x99x194xf64, 1>
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
