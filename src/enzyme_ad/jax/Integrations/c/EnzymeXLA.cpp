#include "EnzymeXLA.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"

#include "src/enzyme_ad/jax/Dialect/Comm/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Comm/Ops.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"

MlirAttribute enzymexlaLapackLayoutAttrGet(MlirContext ctx,
                                           EnzymeXlaLapackLayout layout) {
  mlir::enzymexla::LapackLayout l;
  switch (layout) {
  case ENZYMEXLA_LAPACK_LAYOUT_COLUMN_MAJOR:
    l = mlir::enzymexla::LapackLayout::col_major;
    break;
  case ENZYMEXLA_LAPACK_LAYOUT_ROW_MAJOR:
    l = mlir::enzymexla::LapackLayout::row_major;
    break;
  }
  return wrap(mlir::enzymexla::LapackLayoutAttr::get(unwrap(ctx), l));
}

MlirAttribute
enzymexlaLapackTransposeAttrGet(MlirContext ctx,
                                EnzymeXlaLapackTranspose transpose) {
  mlir::enzymexla::LapackTranspose trans;
  switch (transpose) {
  case ENZYMEXLA_LAPACK_TRANSPOSE_NONE:
    trans = mlir::enzymexla::LapackTranspose::none;
    break;
  case ENZYMEXLA_LAPACK_TRANSPOSE_TRANSPOSE:
    trans = mlir::enzymexla::LapackTranspose::transpose;
    break;
  case ENZYMEXLA_LAPACK_TRANSPOSE_CONJUGATE_TRANSPOSE:
    trans = mlir::enzymexla::LapackTranspose::adjoint;
    break;
  }
  return wrap(mlir::enzymexla::LapackTransposeAttr::get(unwrap(ctx), trans));
}

MlirAttribute enzymexlaLapackSideAttrGet(MlirContext ctx,
                                         EnzymeXlaLapackSide side) {
  mlir::enzymexla::LapackSide s;
  switch (side) {
  case ENZYMEXLA_LAPACK_SIDE_LEFT:
    s = mlir::enzymexla::LapackSide::left;
    break;
  case ENZYMEXLA_LAPACK_SIDE_RIGHT:
    s = mlir::enzymexla::LapackSide::right;
    break;
  }
  return wrap(mlir::enzymexla::LapackSideAttr::get(unwrap(ctx), s));
}

MlirAttribute enzymexlaLapackUploAttrGet(MlirContext ctx,
                                         EnzymeXlaLapackUplo uplo) {
  mlir::enzymexla::LapackUplo l;
  switch (uplo) {
  case ENZYMEXLA_LAPACK_UPLO_UPPER:
    l = mlir::enzymexla::LapackUplo::U;
    break;
  case ENZYMEXLA_LAPACK_UPLO_LOWER:
    l = mlir::enzymexla::LapackUplo::L;
    break;
  case ENZYMEXLA_LAPACK_UPLO_FULL:
    l = mlir::enzymexla::LapackUplo::F;
    break;
  }
  return wrap(mlir::enzymexla::LapackUploAttr::get(unwrap(ctx), l));
}

MlirAttribute enzymexlaQRAlgorithmAttrGet(MlirContext ctx,
                                          EnzymeXlaQRAlgorithm algorithm) {
  mlir::enzymexla::QrAlgorithm a;
  switch (algorithm) {
  case ENZYMEXLA_QR_ALGORITHM_NONE:
    a = mlir::enzymexla::QrAlgorithm::geqrf;
    break;
  case ENZYMEXLA_QR_ALGORITHM_HOUSEHOLDER:
    a = mlir::enzymexla::QrAlgorithm::geqrt;
    break;
  }
  return wrap(mlir::enzymexla::QrAlgorithmAttr::get(unwrap(ctx), a));
}

MlirAttribute enzymexlaSVDAlgorithmAttrGet(MlirContext ctx,
                                           EnzymeXlaSVDAlgorithm algorithm) {
  mlir::enzymexla::SVDAlgorithm a;
  switch (algorithm) {
  case ENZYMEXLA_SVD_ALGORITHM_NONE:
    a = mlir::enzymexla::SVDAlgorithm::DEFAULT;
    break;
  case ENZYMEXLA_SVD_ALGORITHM_QRITERATION:
    a = mlir::enzymexla::SVDAlgorithm::QRIteration;
    break;
  case ENZYMEXLA_SVD_ALGORITHM_DIVIDEANDCONQUER:
    a = mlir::enzymexla::SVDAlgorithm::DivideAndConquer;
    break;
  case ENZYMEXLA_SVD_ALGORITHM_JACOBI:
    a = mlir::enzymexla::SVDAlgorithm::Jacobi;
    break;
  }
  return wrap(mlir::enzymexla::SVDAlgorithmAttr::get(unwrap(ctx), a));
}

MlirAttribute
enzymexlaGeluApproximationAttrGet(MlirContext ctx,
                                  EnzymeXlaGeluApproximation approximation) {
  mlir::enzymexla::GeluApproximation a;
  switch (approximation) {
  case ENZYMEXLA_GELU_APPROXIMATION_NONE:
    a = mlir::enzymexla::GeluApproximation::NONE;
    break;
  case ENZYMEXLA_GELU_APPROXIMATION_TANH:
    a = mlir::enzymexla::GeluApproximation::TANH;
    break;
  case ENZYMEXLA_GELU_APPROXIMATION_SIGMOID:
    a = mlir::enzymexla::GeluApproximation::SIGMOID;
    break;
  }
  return wrap(mlir::enzymexla::GeluApproximationAttr::get(unwrap(ctx), a));
}

MlirAttribute enzymexlaGuaranteedAnalysisResultAttrGet(
    MlirContext ctx, EnzymeXlaGuaranteedAnalysisResult result) {
  mlir::enzymexla::GuaranteedAnalysisResult analysis;
  switch (result) {
  case ENZYMEXLA_GUARANTEED_ANALYSIS_RESULT_GUARANTEED:
    analysis = mlir::enzymexla::GuaranteedAnalysisResult::GUARANTEED;
    break;
  case ENZYMEXLA_GUARANTEED_ANALYSIS_RESULT_NOTGUARANTEED:
    analysis = mlir::enzymexla::GuaranteedAnalysisResult::NOTGUARANTEED;
    break;
  case ENZYMEXLA_GUARANTEED_ANALYSIS_RESULT_UNKNOWN:
    analysis = mlir::enzymexla::GuaranteedAnalysisResult::UNKNOWN;
    break;
  }
  return wrap(mlir::enzymexla::GuaranteedAnalysisResultAttr::get(unwrap(ctx),
                                                                 analysis));
}

MlirAttribute enzymexlaMPIDatatypeAttrGet(MlirContext ctx,
                                          EnzymeXlaMPIDatatype mode) {
  mlir::enzymexla::MPIDatatype datatype;
  switch (mode) {
  case ENZYMEXLA_MPI_DATATYPE_NULL:
    datatype = mlir::enzymexla::MPIDatatype::MPI_DATATYPE_NULL;
    break;
  case ENZYMEXLA_MPI_INT8_T:
    datatype = mlir::enzymexla::MPIDatatype::MPI_INT8_T;
    break;
  case ENZYMEXLA_MPI_UINT8_T:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UINT8_T;
    break;
  case ENZYMEXLA_MPI_INT16_T:
    datatype = mlir::enzymexla::MPIDatatype::MPI_INT16_T;
    break;
  case ENZYMEXLA_MPI_UINT16_T:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UINT16_T;
    break;
  case ENZYMEXLA_MPI_INT32_T:
    datatype = mlir::enzymexla::MPIDatatype::MPI_INT32_T;
    break;
  case ENZYMEXLA_MPI_UINT32_T:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UINT32_T;
    break;
  case ENZYMEXLA_MPI_INT64_T:
    datatype = mlir::enzymexla::MPIDatatype::MPI_INT64_T;
    break;
  case ENZYMEXLA_MPI_UINT64_T:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UINT64_T;
    break;
  case ENZYMEXLA_MPI_BYTE:
    datatype = mlir::enzymexla::MPIDatatype::MPI_BYTE;
    break;
  case ENZYMEXLA_MPI_SHORT:
    datatype = mlir::enzymexla::MPIDatatype::MPI_SHORT;
    break;
  case ENZYMEXLA_MPI_UNSIGNED_SHORT:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UNSIGNED_SHORT;
    break;
  case ENZYMEXLA_MPI_INT:
    datatype = mlir::enzymexla::MPIDatatype::MPI_INT;
    break;
  case ENZYMEXLA_MPI_UNSIGNED:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UNSIGNED;
    break;
  case ENZYMEXLA_MPI_LONG:
    datatype = mlir::enzymexla::MPIDatatype::MPI_LONG;
    break;
  case ENZYMEXLA_MPI_UNSIGNED_LONG:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UNSIGNED_LONG;
    break;
  case ENZYMEXLA_MPI_LONG_LONG_INT:
    datatype = mlir::enzymexla::MPIDatatype::MPI_LONG_LONG_INT;
    break;
  case ENZYMEXLA_MPI_UNSIGNED_LONG_LONG:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UNSIGNED_LONG_LONG;
    break;
  case ENZYMEXLA_MPI_CHAR:
    datatype = mlir::enzymexla::MPIDatatype::MPI_CHAR;
    break;
  case ENZYMEXLA_MPI_SIGNED_CHAR:
    datatype = mlir::enzymexla::MPIDatatype::MPI_SIGNED_CHAR;
    break;
  case ENZYMEXLA_MPI_UNSIGNED_CHAR:
    datatype = mlir::enzymexla::MPIDatatype::MPI_UNSIGNED_CHAR;
    break;
  case ENZYMEXLA_MPI_WCHAR:
    datatype = mlir::enzymexla::MPIDatatype::MPI_WCHAR;
    break;
  case ENZYMEXLA_MPI_FLOAT:
    datatype = mlir::enzymexla::MPIDatatype::MPI_FLOAT;
    break;
  case ENZYMEXLA_MPI_DOUBLE:
    datatype = mlir::enzymexla::MPIDatatype::MPI_DOUBLE;
    break;
  case ENZYMEXLA_MPI_C_FLOAT_COMPLEX:
    datatype = mlir::enzymexla::MPIDatatype::MPI_C_FLOAT_COMPLEX;
    break;
  case ENZYMEXLA_MPI_C_DOUBLE_COMPLEX:
    datatype = mlir::enzymexla::MPIDatatype::MPI_C_DOUBLE_COMPLEX;
    break;
  case ENZYMEXLA_MPI_C_BOOL:
    datatype = mlir::enzymexla::MPIDatatype::MPI_C_BOOL;
    break;
  default:
    llvm_unreachable("Invalid MPI datatype mode");
  }
  return wrap(mlir::enzymexla::MPIDatatypeAttr::get(unwrap(ctx), datatype));
}

MlirAttribute enzymexlaMPIOpAttrGet(MlirContext ctx, EnzymeXlaMPIOp mode) {
  mlir::enzymexla::MPIOp op;
  switch (mode) {
  case ENZYMEXLA_MPI_OP_NULL:
    op = mlir::enzymexla::MPIOp::MPI_OP_NULL;
    break;
  case ENZYMEXLA_MPI_BAND:
    op = mlir::enzymexla::MPIOp::MPI_BAND;
    break;
  case ENZYMEXLA_MPI_BOR:
    op = mlir::enzymexla::MPIOp::MPI_BOR;
    break;
  case ENZYMEXLA_MPI_BXOR:
    op = mlir::enzymexla::MPIOp::MPI_BXOR;
    break;
  case ENZYMEXLA_MPI_LAND:
    op = mlir::enzymexla::MPIOp::MPI_LAND;
    break;
  case ENZYMEXLA_MPI_LOR:
    op = mlir::enzymexla::MPIOp::MPI_LOR;
    break;
  case ENZYMEXLA_MPI_LXOR:
    op = mlir::enzymexla::MPIOp::MPI_LXOR;
    break;
  case ENZYMEXLA_MPI_MAX:
    op = mlir::enzymexla::MPIOp::MPI_MAX;
    break;
  case ENZYMEXLA_MPI_MIN:
    op = mlir::enzymexla::MPIOp::MPI_MIN;
    break;
  case ENZYMEXLA_MPI_PROD:
    op = mlir::enzymexla::MPIOp::MPI_PROD;
    break;
  case ENZYMEXLA_MPI_REPLACE:
    op = mlir::enzymexla::MPIOp::MPI_REPLACE;
    break;
  case ENZYMEXLA_MPI_SUM:
    op = mlir::enzymexla::MPIOp::MPI_SUM;
    break;
  case ENZYMEXLA_MPI_NO_OP:
    op = mlir::enzymexla::MPIOp::MPI_NO_OP;
    break;
  default:
    llvm_unreachable("Invalid MPI op mode");
  }
  return wrap(mlir::enzymexla::MPIOpAttr::get(unwrap(ctx), op));
}

MlirType enzymexlaCommMpiCommTypeGet(MlirContext ctx) {
  return wrap(mlir::comm::MpiCommType::get(unwrap(ctx)));
}

MlirType enzymexlaCommMpiRequestTypeGet(MlirContext ctx) {
  return wrap(mlir::comm::MpiRequestType::get(unwrap(ctx)));
}

MlirAttribute enzymexlaCommMpiCommAttrGet(MlirContext ctx,
                                          EnzymeXlaCommMpiComm comm) {
  switch (comm) {
  case ENZYMEXLA_COMM_MPI_COMM_NULL:
    return wrap(mlir::comm::MpiCommAttr::get(
        unwrap(ctx), mlir::comm::MpiCommEnum::MPI_COMM_NULL));
  case ENZYMEXLA_COMM_MPI_COMM_WORLD:
    return wrap(mlir::comm::MpiCommAttr::get(
        unwrap(ctx), mlir::comm::MpiCommEnum::MPI_COMM_WORLD));
  case ENZYMEXLA_COMM_MPI_COMM_SELF:
    return wrap(mlir::comm::MpiCommAttr::get(
        unwrap(ctx), mlir::comm::MpiCommEnum::MPI_COMM_SELF));
  default:
    llvm_unreachable("Invalid MPI comm mode");
  }
}

MlirAttribute enzymexlaCommMpiOpAttrGet(MlirContext ctx,
                                        EnzymeXlaCommMpiOp op) {
  switch (op) {
  case ENZYMEXLA_COMM_MPI_OP_NULL:
    return wrap(mlir::comm::MpiOpAttr::get(unwrap(ctx),
                                           mlir::comm::MpiOpEnum::MPI_OP_NULL));
  case ENZYMEXLA_COMM_MPI_SUM:
    return wrap(mlir::comm::MpiOpAttr::get(unwrap(ctx),
                                           mlir::comm::MpiOpEnum::MPI_SUM));
  case ENZYMEXLA_COMM_MPI_MIN:
    return wrap(mlir::comm::MpiOpAttr::get(unwrap(ctx),
                                           mlir::comm::MpiOpEnum::MPI_MIN));
  case ENZYMEXLA_COMM_MPI_MAX:
    return wrap(mlir::comm::MpiOpAttr::get(unwrap(ctx),
                                           mlir::comm::MpiOpEnum::MPI_MAX));
  case ENZYMEXLA_COMM_MPI_PROD:
    return wrap(mlir::comm::MpiOpAttr::get(unwrap(ctx),
                                           mlir::comm::MpiOpEnum::MPI_PROD));
  case ENZYMEXLA_COMM_MPI_BAND:
    return wrap(mlir::comm::MpiOpAttr::get(unwrap(ctx),
                                           mlir::comm::MpiOpEnum::MPI_BAND));
  case ENZYMEXLA_COMM_MPI_BOR:
    return wrap(mlir::comm::MpiOpAttr::get(unwrap(ctx),
                                           mlir::comm::MpiOpEnum::MPI_BOR));
  case ENZYMEXLA_COMM_MPI_BXOR:
    return wrap(mlir::comm::MpiOpAttr::get(unwrap(ctx),
                                           mlir::comm::MpiOpEnum::MPI_BXOR));
  default:
    llvm_unreachable("Invalid MPI op mode");
  }
}

MlirType enzymexlaCommNcclCommTypeGet(MlirContext ctx) {
  return wrap(mlir::comm::NcclCommType::get(unwrap(ctx)));
}

// The C API enum mirrors `NcclRedOpEnum`, whose values follow NCCL's
// `ncclRedOp_t`, so that clients may use it as the NCCL value.
#define ENZYMEXLA_CHECK_NCCL_RED_OP(C_NAME, NCCL_NAME)                         \
  static_assert(static_cast<int>(ENZYMEXLA_COMM_NCCL_RED_OP_##C_NAME) ==       \
                    static_cast<int>(mlir::comm::NcclRedOpEnum::NCCL_NAME),    \
                "EnzymeXlaCommNcclRedOp is out of sync with NcclRedOpEnum");
ENZYMEXLA_CHECK_NCCL_RED_OP(SUM, ncclSum)
ENZYMEXLA_CHECK_NCCL_RED_OP(PROD, ncclProd)
ENZYMEXLA_CHECK_NCCL_RED_OP(MAX, ncclMax)
ENZYMEXLA_CHECK_NCCL_RED_OP(MIN, ncclMin)
ENZYMEXLA_CHECK_NCCL_RED_OP(AVG, ncclAvg)
#undef ENZYMEXLA_CHECK_NCCL_RED_OP

MlirAttribute enzymexlaCommNcclRedOpAttrGet(MlirContext ctx,
                                            EnzymeXlaCommNcclRedOp op) {
  switch (op) {
  case ENZYMEXLA_COMM_NCCL_RED_OP_SUM:
    return wrap(mlir::comm::NcclRedOpAttr::get(
        unwrap(ctx), mlir::comm::NcclRedOpEnum::ncclSum));
  case ENZYMEXLA_COMM_NCCL_RED_OP_PROD:
    return wrap(mlir::comm::NcclRedOpAttr::get(
        unwrap(ctx), mlir::comm::NcclRedOpEnum::ncclProd));
  case ENZYMEXLA_COMM_NCCL_RED_OP_MIN:
    return wrap(mlir::comm::NcclRedOpAttr::get(
        unwrap(ctx), mlir::comm::NcclRedOpEnum::ncclMin));
  case ENZYMEXLA_COMM_NCCL_RED_OP_MAX:
    return wrap(mlir::comm::NcclRedOpAttr::get(
        unwrap(ctx), mlir::comm::NcclRedOpEnum::ncclMax));
  case ENZYMEXLA_COMM_NCCL_RED_OP_AVG:
    return wrap(mlir::comm::NcclRedOpAttr::get(
        unwrap(ctx), mlir::comm::NcclRedOpEnum::ncclAvg));
  default:
    llvm_unreachable("Invalid NCCL reduction operation");
  }
}

namespace {

// Helper: format a pass with a parenthesized int64 argument.
static std::string passWithArg(const char *name, int64_t arg) {
  return absl::StrCat(name, "(", arg, ")");
}

static std::string passWithPrecision(const char *name, int64_t arg,
                                     EnzymeXLAPrecision precision) {
  if (precision != ENZYMEXLA_PRECISION_DEFAULT)
    return absl::StrCat(name, "(", arg, ",", static_cast<int64_t>(precision),
                        ")");
  return absl::StrCat(name, "(", arg, ")");
}

// Helper: format a pass with benefit and a parenthesized int64 argument.
static std::string passWithBenefitAndArg(const char *name, int benefit,
                                         int64_t arg) {
  return absl::StrCat(name, "<", benefit, ">(", arg, ")");
}

static void addBaseTransformPasses(std::vector<std::string> &list,
                                   int64_t maxConstThreshold,
                                   int64_t whileUnrollThreshold,
                                   bool dotFormation,
                                   EnzymeXLAPrecision dotGeneralPrecision) {
  list.push_back("compare_op_canon<16>");
  list.push_back("compare_bool_const<16>");
  list.push_back("compare_ext<16>");
  list.push_back("enzyme_transpose_to_stablehlo<16>");
  list.push_back("transpose_transpose<16>");
  list.push_back("broadcast_in_dim_op_canon<16>");
  list.push_back("convert_op_canon<16>");
  list.push_back("dynamic_broadcast_in_dim_op_not_actually_dynamic<16>");
  list.push_back("chained_dynamic_broadcast_in_dim_canonicalization<16>");
  list.push_back("dynamic_broadcast_in_dim_all_dims_non_expanding<16>");
  list.push_back("noop_reduce_op_canon<16>");
  list.push_back("reduce_const_prop<16>");
  list.push_back("noop_reduce_window_op_canon<16>");
  list.push_back("empty_reduce_op_canon<16>");
  list.push_back("dynamic_reshape_op_canon<16>");
  list.push_back("get_tuple_element_op_canon<16>");
  list.push_back("real_op_canon<16>");
  list.push_back("imag_op_canon<16>");
  list.push_back("real_of_exp_simplify<16>");
  list.push_back("imag_of_exp_simplify<16>");
  list.push_back("conj_complex_negate<16>");
  list.push_back("negate_imag_conj<16>");
  list.push_back("get_dimension_size_op_canon<16>");
  list.push_back("reshape_op_canon<16>");
  list.push_back("merge_consecutive_reshapes<16>");
  list.push_back("transpose_is_reshape<16>");
  list.push_back("zero_extent_tensor_canon<16>");
  list.push_back("cse_broadcast_in_dim<16>");
  list.push_back("cse_slice<16>");
  list.push_back("cse_transpose<16>");
  list.push_back("cse_convert<16>");
  list.push_back("cse_dot_general<16>");
  list.push_back("cse_reshape<16>");
  list.push_back("cse_mul<16>");
  list.push_back("cse_div<16>");
  list.push_back("cse_add<16>");
  list.push_back("cse_subtract<16>");
  list.push_back("cse_pow<16>");
  list.push_back("cse_min<16>");
  list.push_back("cse_max<16>");
  list.push_back("cse_neg<16>");
  list.push_back("cse_abs<16>");
  list.push_back("cse_batch_norm_training<16>");
  list.push_back("cse_batch_norm_inference<16>");
  list.push_back("cse_batch_norm_grad<16>");
  list.push_back("cse_exp<16>");
  list.push_back("cse_expm1<16>");
  list.push_back("cse_log<16>");
  list.push_back("cse_log1p<16>");
  list.push_back("cse_exp2<16>");
  list.push_back("cse_log2<16>");
  list.push_back("cse_tanh<16>");
  list.push_back("cse_logistic<16>");
  list.push_back("cse_sqrt<16>");
  list.push_back("cse_rsqrt<16>");
  list.push_back("cse_cbrt<16>");
  list.push_back("cse_sine<16>");
  list.push_back("cse_cosine<16>");
  list.push_back("cse_atan2<16>");
  list.push_back("cse_floor<16>");
  list.push_back("cse_ceil<16>");
  list.push_back("cse_round<16>");
  list.push_back("cse_sign<16>");
  list.push_back("cse_is_finite<16>");
  list.push_back("cse_clamp<16>");
  list.push_back("cse_remainder<16>");
  list.push_back("cse_and<16>");
  list.push_back("cse_or<16>");
  list.push_back("cse_xor<16>");
  list.push_back("cse_convolution<16>");
  list.push_back("cse_fft<16>");
  list.push_back("cse_dynamic_slice<16>");
  list.push_back("cse_dynamic_update_slice<16>");
  list.push_back("cse_reverse<16>");
  list.push_back("cse_concatenate<16>");
  list.push_back("cse_compare<16>");
  list.push_back("cse_select<16>");
  list.push_back("cse_real<16>");
  list.push_back("cse_imag<16>");
  list.push_back("cse_conj<16>");
  list.push_back(
      passWithBenefitAndArg("concatenate_op_canon", 16, maxConstThreshold));
  list.push_back(
      passWithBenefitAndArg("select_op_canon", 16, maxConstThreshold));
  list.push_back("add_simplify<16>");
  list.push_back("sub_simplify<16>");
  list.push_back("and_simplify<16>");
  list.push_back("reduce_or_and_pad");
  list.push_back("max_simplify<16>");
  list.push_back("min_simplify<16>");
  list.push_back("or_simplify<16>");
  list.push_back("xor_simplify<16>");
  list.push_back("mul_simplify<16>");
  list.push_back("fma_simplify<16>");
  list.push_back("div_simplify<16>");
  list.push_back("rem_simplify<16>");
  list.push_back("pow_simplify<16>");
  list.push_back("simplify_extend<16>");
  list.push_back("simplify_wrap<16>");
  list.push_back("simplify_rotate<16>");
  list.push_back("simplify_updatewithoutcorners");
  list.push_back("extend_splat<16>");
  list.push_back("noop_slice<16>");
  list.push_back("noop_reverse<16>");
  list.push_back("slice_reverse<16>");
  list.push_back("slice_slice<16>");
  list.push_back("dynamic_slice_slice<16>");
  list.push_back("slice_dynamic_slice<16>");
  list.push_back("dynamic_slice_dynamic_slice<16>");
  list.push_back("shift_right_logical_simplify<16>");
  list.push_back("slice_simplify<16>");
  list.push_back("convert_simplify<16>");
  list.push_back("dynamic_slice_to_static<16>");
  list.push_back("dynamic_update_slice_elim<16>");
  list.push_back("concat_to_broadcast<16>");
  list.push_back("concat_periodic");
  list.push_back("reduce_to_reshape<16>");
  list.push_back("broadcast_to_reshape<16>");
  list.push_back("slice_internal");
  list.push_back(passWithBenefitAndArg("iota_simplify", 16, maxConstThreshold));
  list.push_back(passWithBenefitAndArg("broadcast_in_dim_simplify", 16,
                                       maxConstThreshold));
  list.push_back("convert_concat<1>");
  list.push_back("dynamic_update_to_concat<1>");
  list.push_back("slice_of_dynamic_update<1>");
  list.push_back("slice_elementwise<1>");
  list.push_back("dot_reshape_dot<1>");
  list.push_back("concat_fuse<1>");
  list.push_back("concat_slices_to_reverse<1>");
  list.push_back("concat_push_binop_add<1>");
  list.push_back("concat_push_binop_mul<1>");
  list.push_back("reduce_concat<1>");
  list.push_back("slice_concat<1>");
  list.push_back("concat_slice<1>");
  list.push_back("concat_slice_stack");
  list.push_back("select_op_used_within_if<1>");
  list.push_back("bin_broadcast_splat_add<1>");
  list.push_back("bin_broadcast_splat_subtract<1>");
  list.push_back("bin_broadcast_splat_div<1>");
  list.push_back("bin_broadcast_splat_mul<1>");
  list.push_back("transpose_simplify<16>");
  list.push_back("reshape_empty_broadcast<1>");
  list.push_back("reshape_broadcast<1>");
  list.push_back("broadcast_reshape<1>");
  list.push_back("transpose_dot_reorder<1>");
  list.push_back("dot_transpose<1>");
  list.push_back("transpose_convolution<1>");
  list.push_back("convolution_transpose<1>");
  list.push_back("convert_convert_float<1>");
  list.push_back("convert_convert_int<1>");
  list.push_back("reshape_iota<1>");
  list.push_back("broadcast_reduce<1>");
  list.push_back("slice_dot_general<1>");
  list.push_back("if_inline<1>");
  list.push_back("if_to_select<1>");
  list.push_back("divide_sqrt_to_multiply_rsqrt<16>");
  list.push_back("associative_binary_op_reordering<1>");
  list.push_back("transpose_broadcast_in_dim_to_broadcast_in_dim<16>");
  list.push_back("replace_neg_add_with_subtract");
  list.push_back("replace_subtract_neg_with_add");
  list.push_back("binop_const_simplify");
  list.push_back("bitcast_convert_cancellation");
  list.push_back("bitcast_convert_simplify");
  list.push_back("not_select_simplify");
  list.push_back("compare_select_simplify");
  list.push_back("while_simplify<1>(1)");
  list.push_back("if_remove_unused");
  list.push_back("case_remove_unused");
  list.push_back("transpose_reshape_to_broadcast");
  list.push_back("reshape_transpose_to_broadcast");
  list.push_back("reshape_transpose_to_transpose");
  list.push_back("dus_dus");
  list.push_back("dead_dus_write_elim");
  list.push_back("dus_dus_concat");
  list.push_back("abs_positive_simplify");
  list.push_back("transpose_elementwise_transpose(1)");
  list.push_back("select_comp_iota_const_simplify");
  list.push_back("sign_abs_simplify<1>");
  list.push_back("broadcastindim_is_reshape");
  list.push_back("reduce_window_wrap<1>");
  list.push_back("slice_reduce_window<1>");
  list.push_back("slice_reduce");
  list.push_back("while_deadresult");
  list.push_back("while_duplicate_carried");
  list.push_back("while_idempotent_dus");
  list.push_back("while_dus");
  list.push_back("while_updatewithoutcorners");
  list.push_back("while_op_induction_replacement");
  list.push_back("while_scatter_accumulator_no_add");
  list.push_back("dus_concat");
  list.push_back("dusdus_to_duspad");
  list.push_back("slice_dus_to_concat");
  list.push_back("sink_dus");
  list.push_back("hoist_slice");
  list.push_back("while_induction_reduction");
  list.push_back("while_slice_elementwise_carry");
  list.push_back("slice_broadcast");
  list.push_back("slice_transpose_to_reshape");
  list.push_back("dynamic_slice_transpose_to_reshape");
  list.push_back("slice_iota");
  list.push_back("slice_gather");
  list.push_back("associative_common_mul_op_reordering");
  list.push_back("slice_select_to_select_slice");
  list.push_back("slice_if");
  list.push_back("dus_to_i32");
  list.push_back("slice_extend");
  list.push_back("reuse_wrap");
  list.push_back("shrink_wrap");
  list.push_back("shrink_extend");
  list.push_back("slice_of_updatewithoutcorners");
  list.push_back("concat_wrap");
  list.push_back("concat_rotate");
  list.push_back("cse_updatewithoutcorners<16>");
  list.push_back("cse_extend<16>");
  list.push_back("cse_wrap<16>");
  list.push_back("cse_rotate<16>");
  list.push_back("concat_concat_axis_swap");
  list.push_back("concat_concat_to_dus");
  list.push_back("broadcast_iota_simplify");
  list.push_back("select_comp_iota_to_dus");
  list.push_back("compare_cleanup");
  list.push_back("broadcast_compare");
  list.push_back("broadcast_iota");
  list.push_back("cse_iota");
  list.push_back("compare_iota_const_simplify");
  list.push_back("convert_iota_simplify");
  list.push_back("min_max_iota_const_simplify");
  list.push_back("clamp_iota_const_simplify");
  list.push_back("reduce_min_max_iota_like");
  list.push_back("select_select_common_branch");
  list.push_back("select_known_predicate_operand");
  list.push_back("reshuffle_ands_compares");
  list.push_back("divide_divide_simplify");
  list.push_back("concat_reshape_slice");
  list.push_back("concat_broadcast_slice");
  list.push_back("concat_reshape_broadcast");
  list.push_back("full_reduce_reshape_or_transpose");
  list.push_back("concat_reshape_reduce");
  list.push_back("concat_reduce");
  list.push_back("concat_dot_general");
  list.push_back("concat_elementwise");
  list.push_back("concat_elementwise_slice");
  list.push_back("reduce_reduce");
  list.push_back("reduce_halving_reduce_window");
  list.push_back("conj_real");
  // Creates correctness error.
  // list.push_back("convert_mul_convert");
  list.push_back("convert_binop_convert_min");
  list.push_back("convert_binop_convert_max");
  list.push_back("select_broadcast_in_dim");
  list.push_back("if_op_lift_common_ops");
  list.push_back("involution_neg_simplify");
  list.push_back("involution_conj_simplify");
  list.push_back("involution_not_simplify");
  list.push_back("real_conj_simplify");
  list.push_back("real_convert_simplify");
  list.push_back("conj_complex_simplify");
  list.push_back("conj_convert_simplify");
  list.push_back("elementwise_complex_simplify");
  list.push_back("split_convolution_into_reverse_convolution");
  list.push_back("convolution_lhs_dilation_swap");
  list.push_back("power_multiply_to_power");
  list.push_back("log_simplify");
  list.push_back("log2_simplify");
  list.push_back("fft_simplify");
  list.push_back("neg_mul_const_simplify");
  list.push_back("neg_div_const_simplify");
  list.push_back("negate_reduce_window_sub");
  list.push_back("reshape_deletions_broadcast_in_dim_simplify");
  list.push_back("reshape_insertions_broadcast_in_dim_simplify");
  list.push_back("dot_general_reshape");
  list.push_back("widen_wrap");
  list.push_back("widen_extend");
  list.push_back("elementwise_pad");
  list.push_back("compare_negate_const_simplify");
  list.push_back("compare_subtract_const_simplify");
  list.push_back("select_simplify");
  list.push_back("select_compare_to_minmax<16>");
  list.push_back("select_select_same_cond");
  list.push_back("select_select_neg_cond");
  list.push_back("select_to_logical");
  list.push_back("concatenate_subtract_to_subtract_pad");
  list.push_back("concatenate_add_to_add_pad");
  list.push_back("concatenate_broadcast_in_dim");
  list.push_back("compare_convert");
  list.push_back("add_selects");
  list.push_back("subtract_multiply_const_to_add_mul_const");
  list.push_back("trivial_reduce_window_to_reduce_op");
  list.push_back("case_to_if");
  list.push_back("dot_general_add_distributive_simplify");
  list.push_back("dot_general_subtract_distributive_simplify");
  list.push_back("remove_no_ops_from_while_loop");
  list.push_back("while_is_copy_simplify");
  list.push_back("split_variadic_scatter_op");
  list.push_back("dynamic_slice_simplify");
  list.push_back(passWithArg("enzyme_hlo_unroll", whileUnrollThreshold));
  list.push_back("divide_negated_operands_simplify");
  list.push_back("multiply_negated_operands_simplify");
  list.push_back("factor_scalars_in_dot_general");
  if (dotFormation) {
    if (dotGeneralPrecision != ENZYMEXLA_PRECISION_DEFAULT)
      list.push_back(passWithArg("reduce_mul_to_dot_general",
                                 static_cast<int64_t>(dotGeneralPrecision)));
    else
      list.push_back("reduce_mul_to_dot_general");
  }
  list.push_back("add_terms_to_reduce");
  list.push_back("dot_general_broadcast_in_dim");
  list.push_back("dot_general_unbatch_broadcast");
  list.push_back("dot_general_broadcast_in_dim_sort_dims");
  list.push_back("dot_general_no_contraction_to_mul");
  list.push_back("dus_dynamic_slice_simplify");
  list.push_back("while_dus_dus_simplify");
  list.push_back("while_dus_ds_simplify");
  list.push_back("reshape_slice_reshape");
  list.push_back("dynamic_slice_elementwise");
  list.push_back("dot_general_remove_batch_dimensions");
  list.push_back("delete_dims_reduce");
  list.push_back("reduce_delete_dims");
  list.push_back("dot_general_insert_dim_contraction_simplification");
  list.push_back("fuse_reshape_collapse_or_expand_dims_into_reduce");
  if (dotFormation) {
    if (dotGeneralPrecision != ENZYMEXLA_PRECISION_DEFAULT)
      list.push_back(passWithArg("split_reduce_add_mul_to_add_dot_general",
                                 static_cast<int64_t>(dotGeneralPrecision)));
    else
      list.push_back("split_reduce_add_mul_to_add_dot_general");
  }
  list.push_back(passWithArg("recognize_from_constant", maxConstThreshold));
  list.push_back("extend_to_broadcast");
  list.push_back("wrap_to_broadcast");
  list.push_back("reduce_max_min_mul_positive_scalar");
  list.push_back("add_complex_simplify");
  list.push_back("sub_complex_simplify");
  list.push_back("exponential_minus_one_fuse");
  list.push_back("scatter_of_scatter_simplify");
}

static void addSelfToConvolutionLikePasses(std::vector<std::string> &list,
                                           EnzymeXLAPrecision convPrecision) {
  list.push_back(
      passWithPrecision("self_subtract_to_convolution_like", 0, convPrecision));
  list.push_back(
      passWithPrecision("self_add_to_convolution_like", 0, convPrecision));
  list.push_back(
      passWithPrecision("self_mul_to_convolution_like", 0, convPrecision));
}

static void addStructuredTensorsSyrkPasses(std::vector<std::string> &list) {
  list.push_back("dot_general_to_syrk");
  list.push_back("dot_general_to_symm");
}

static void addStructuredTensorsPasses(std::vector<std::string> &list) {
  list.push_back("transpose_syrk_to_syrk");
  list.push_back("fuse_mul_into_syrk");
  list.push_back("fuse_add_into_syrk");
  list.push_back("fuse_add_into_symm");
  list.push_back("fuse_mul_into_symm");
  list.push_back("dot_general_only_diagonal_access");
  list.push_back("transpose_symmetric_simplify");
  list.push_back("syrk_simplify_output_uplo");
}

static void addScatterGatherPasses(std::vector<std::string> &list,
                                   int64_t maxConstThreshold) {
  // scatter patterns
  list.push_back("scatter_op_canon<16>");
  list.push_back("scatter_to_dynamic_update_slice<1>");
  list.push_back("scatter_multiply_simplify");
  list.push_back("scatter_sub_simplify");
  list.push_back("scatter_add_simplify");
  list.push_back("scatter_div_simplify");
  list.push_back("unary_elementwise_scatter_simplify");
  list.push_back("scatter_indices_are_unique");
  list.push_back("scatter_out_of_bounds_noop");
  list.push_back("gather_of_masked_scatter");
  list.push_back("gather_of_broadcast_batching_dims");
  list.push_back("gather_of_broadcast_indexed_dims");
  list.push_back("scatter_masked_index_slice");
  list.push_back("scatter_masked_index_simplify");
  list.push_back("split_complex_scatter");
  list.push_back("split_complex_gather");
  // const prop patterns
  list.push_back("scatter_update_computation_const_prop");
  // gather patterns
  list.push_back("dynamic_gather_op_is_not_dynamic<16>");
  list.push_back("gather_op_canon<16>");
  list.push_back("gather_elementwise");
  list.push_back("elementwise_gather");
  list.push_back("gather_of_scatter_simplify");
  list.push_back("scatter_of_gather_identity");
  // const prop patterns
  list.push_back("gather_const_prop");
  // After the gather patterns above, which are tried first: a gather that is
  // split into its runs is out of their reach.
  list.push_back("gather_index_runs_to_slices");
  list.push_back(passWithArg("scatter_const_fold", maxConstThreshold));
  // After the scatter patterns above, which are tried first: a scatter that
  // is split into its runs is out of their reach.
  list.push_back("scatter_index_runs_to_dynamic_update_slices");
  list.push_back("cse_gather");
  list.push_back("cse_scatter");
  list.push_back("cse_reduce");
  list.push_back("cse_reduce_transposed");
  list.push_back("cse_dot_general_transposed");
  list.push_back("concat_view_cse");
}

static void addSliceToBatchPasses(std::vector<std::string> &list) {
  list.push_back("dot_general_slice_to_batch");
  list.push_back("gather_slice_to_batch");
  list.push_back("iota_slice_to_batch");
  list.push_back("reduce_slice_to_batch");
  list.push_back("sort_slice_to_batch");
  list.push_back("transpose_slice_to_batch");
  list.push_back("broadcastindim_slice_to_batch");
  list.push_back("reducewindow_slice_to_batch");
  list.push_back("elementwise_slice_to_batch");
  list.push_back("convolution_slice_to_batch");
  list.push_back("triangular_solve_slice_to_batch");
  list.push_back("cholesky_slice_to_batch");
  list.push_back("lu_slice_to_batch");
}

static void addReduceSliceFusionPasses(std::vector<std::string> &list) {
  list.push_back("add_reduce_slice_fusion");
  list.push_back("mul_reduce_slice_fusion");
  list.push_back("min_reduce_slice_fusion");
  list.push_back("max_reduce_slice_fusion");
  list.push_back("and_reduce_slice_fusion");
  list.push_back("xor_reduce_slice_fusion");
  list.push_back("or_reduce_slice_fusion");
}

static void addConcatToBatchPasses(std::vector<std::string> &list) {
  list.push_back("concat_insert_dim_dot_general");
  list.push_back("concat_insert_dim_gather");
  list.push_back("concat_insert_dim_iota");
  list.push_back("concat_insert_dim_reduce");
  list.push_back("concat_insert_dim_sort");
  list.push_back("concat_insert_dim_reduce_window");
  list.push_back("concat_insert_dim_elementwise");
  list.push_back("concat_insert_dim_convolution");
  list.push_back("concat_insert_dim_triangular_solve");
  list.push_back("concat_insert_dim_cholesky");
  list.push_back("concat_insert_dim_lu");
}

static void addLoopRaisingPasses(std::vector<std::string> &list) {
  list.push_back("greedy_while_loop_batch_fission");
  list.push_back("while_elementwise_reduction_to_reduce");
  list.push_back("remove_loop_carried_dependencies_from_while_load_operations");
  list.push_back("parallel_while_to_batched_scatter<2>");
}

static void addLICMPasses(std::vector<std::string> &list,
                          int64_t loopUnswitchThreshold) {
  list.push_back("dus_licm(0)");
  list.push_back("slice_licm(0)");
  list.push_back("elementwise_licm(0)");
  list.push_back("concatenate_licm(0)");
  list.push_back("while_licm<1>(1)");
  list.push_back("transpose_licm(0)");
  list.push_back("broadcastindim_licm(0)");
  list.push_back("reshape_licm(0)");
  list.push_back("dot_general_licm(0)");
  list.push_back("reduce_licm(0)");
  list.push_back("reduce_window_licm(0)");
  list.push_back("reverse_licm(0)");
  list.push_back("convolution_licm(0)");
  list.push_back("dynamic_slice_licm(0)");
  list.push_back("scatter_licm(0)");
  list.push_back("gather_licm(0)");
  list.push_back("iota_licm(0)");
  list.push_back("rotate_licm(0)");
  list.push_back("wrap_licm(0)");
  list.push_back("extend_licm(0)");
  if (loopUnswitchThreshold >= 0) {
    list.push_back(passWithArg("loop_unswitch", loopUnswitchThreshold));
  }
}

static void addPadPasses(std::vector<std::string> &list,
                         int64_t maxConstThreshold, bool enableLICM) {
  list.push_back("extend_pad");
  list.push_back("dus_pad");
  list.push_back("cse_pad<16>");
  list.push_back(passWithBenefitAndArg("pad_simplify", 16, maxConstThreshold));
  list.push_back("select_pad_to_dus<1>");
  list.push_back("and_pad_pad<1>");
  list.push_back("negative_pad_to_slice<16>");
  list.push_back("slice_pad<1>");
  list.push_back("pad_reshape_pad<1>");
  list.push_back("pad_pad<1>");
  list.push_back("add_pad_pad_to_concat<1>");
  list.push_back("concat_pad<1>");
  list.push_back("reduce_pad<1>");
  list.push_back("broadcast_pad<1>");
  list.push_back("zero_product_reshape_pad<1>");
  list.push_back("binop_const_reshape_pad<1>");
  list.push_back("binop_pad_to_concat_add<1>");
  list.push_back("binop_const_pad_add<1>");
  list.push_back("binop_const_pad_subtract<1>");
  list.push_back("binop_const_pad_mul<1>");
  list.push_back("binop_const_pad_div<1>");
  list.push_back("binop_binop_pad_pad_add<1>");
  list.push_back("binop_binop_pad_pad_mul<1>");
  list.push_back("binop_pad_pad_add<1>");
  list.push_back("binop_pad_pad_subtract<1>");
  list.push_back("binop_pad_pad_mul<1>");
  list.push_back("binop_pad_pad_div<1>");
  list.push_back("binop_pad_pad_min<1>");
  list.push_back("binop_pad_pad_max<1>");
  list.push_back("unary_pad_push_convert<1>");
  list.push_back("unary_pad_push_tanh<1>");
  list.push_back("unary_pad_push_exp<1>");
  list.push_back("unary_pad_push_exp2<1>");
  list.push_back("concat_to_pad<1>");
  list.push_back("while_pad_induction_reduction");
  list.push_back("pad_concat_to_concat_pad");
  list.push_back("rotate_pad");
  list.push_back("rotate_rotate");
  list.push_back("concat_multipad");
  list.push_back("speculate_if_pad_to_select");
  list.push_back("dus_to_dynamic_pad");
  list.push_back("dynamic_pad_to_pad");

  if (enableLICM) {
    list.push_back("pad_licm(0)");
  }
}

static void addConstPropPasses(std::vector<std::string> &list,
                               int64_t maxConstThreshold,
                               int64_t maxReusedConstPropSize) {
  // Unary constant propagation
  list.push_back("chlo_inf_const_prop<16>");
  list.push_back("tgamma_const_prop<16>");
  list.push_back("lgamma_const_prop<16>");
  list.push_back("gamma_const_prop<16>");
  list.push_back("binomial_progress_const_prop<16>");
  list.push_back(
      passWithBenefitAndArg("abs_const_prop", 16, maxReusedConstPropSize));
  list.push_back(
      passWithBenefitAndArg("log_const_prop", 1, maxReusedConstPropSize));
  list.push_back(passWithBenefitAndArg("log_plus_one_const_prop", 1,
                                       maxReusedConstPropSize));
  list.push_back(
      passWithBenefitAndArg("log2_const_prop", 1, maxReusedConstPropSize));
  list.push_back(
      passWithArg("bitcast_convert_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("is_finite_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("not_const_prop", maxReusedConstPropSize));
  list.push_back("reduce_or_and");
  list.push_back(passWithArg("neg_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("sqrt_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("rsqrt_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("cos_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("sin_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("exp_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("expm1_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("exp2_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("tanh_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("logistic_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("conj_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("ceil_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("cbrt_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("real_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("imag_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("round_const_prop", maxReusedConstPropSize));
  list.push_back(
      passWithArg("round_nearest_even_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("sign_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("floor_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("tan_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("acos_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("acosh_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("asin_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("asinh_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("atan_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("atanh_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("cosh_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("sinh_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("relu_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("gelu_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("softplus_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("elu_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("selu_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("celu_const_prop", maxReusedConstPropSize));

  // Binary constant propagation
  list.push_back(passWithArg("add_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("and_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("atan2_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("complex_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("div_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("max_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("min_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("mul_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("or_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("pow_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("rem_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("sub_const_prop", maxReusedConstPropSize));
  list.push_back(passWithArg("xor_const_prop", maxReusedConstPropSize));

  // Other constant propagations
  list.push_back(
      passWithBenefitAndArg("concat_const_prop", 1, maxConstThreshold));
  list.push_back(
      passWithArg("dynamic_update_slice_const_prop", maxConstThreshold));
  list.push_back("clamp_const_prop");
  list.push_back("fma_const_prop");
}

static void addReshapePropagateUpPasses(std::vector<std::string> &list,
                                        bool aggressive) {
  list.push_back("reshape_concat");
  list.push_back("reshape_dus");
  list.push_back("dus_reshape");
  list.push_back("dot_reshape_pad<1>");
  list.push_back("pad_dot_general<1>(0)");
  // FIXME: see https://github.com/EnzymeAD/Enzyme-JAX/issues/1445
  // list.push_back("pad_dot_general<1>(1)");
  list.push_back("reshape_pad");
  list.push_back("reshape_wrap");
  list.push_back("reshape_gather");
  list.push_back("reshape_rotate");
  list.push_back("reshape_extend");
  list.push_back("delete_dims_broadcast");

  list.push_back(passWithArg("reshape_slice", !aggressive));
  list.push_back(passWithArg("reshape_elementwise", !aggressive));
  list.push_back(passWithArg("reshape_dynamic_slice", !aggressive));
  // A window of a reshaped concatenate inside one operand that does not start
  // on a row: forwarded to that operand, which no reshape move can do.
  list.push_back("slice_reshape_concat_window");
}

static void addReshapePropagateDownPasses(std::vector<std::string> &list,
                                          bool aggressive) {
  list.push_back("concat_appending_reshape");
  list.push_back("slice_reshape");
  list.push_back("slice_reshape_slice<1>");
  list.push_back("dynamic_slice_reshape_slice<1>");
  list.push_back("slice_reshape_dynamic_slice<1>");
  list.push_back("dynamic_slice_reshape_dynamic_slice<1>");
  list.push_back("slice_reshape_concat<1>");
  list.push_back("slice_reshape_elementwise<1>");
  list.push_back("slice_reshape_dot_general<1>");
  list.push_back("slice_reshape_pad<1>");
  list.push_back("elementwise_reshape_like");

  if (aggressive) {
    list.push_back("reshape_elementwise_only_fusible(0)");
  } else {
    list.push_back("reshape_elementwise_only_fusible(1)");
  }
}

static void addTransposePropagateUpPasses(std::vector<std::string> &list,
                                          bool aggressive) {
  list.push_back("transpose_select");
  list.push_back("transpose_while");
  list.push_back("transpose_slice");
  list.push_back("transpose_like_broadcast_slice");
  list.push_back("transpose_concat");
  list.push_back("transpose_like_broadcast_concat");
  list.push_back("transpose_iota");
  list.push_back("transpose_reduce");
  list.push_back("transpose_reduce_window");
  list.push_back("transpose_dus");
  list.push_back("transpose_pad<1>");
  list.push_back("transpose_einsum<1>");
  list.push_back("transpose_wrap");
  list.push_back("transpose_extend");
  list.push_back("transpose_rotate");
  list.push_back("transpose_dynamic_slice");
  list.push_back("transpose_gather");
  list.push_back("transpose_like_broadcast_gather");
  list.push_back("transpose_scatter");
  list.push_back("transpose_like_broadcast_dynamic_slice");
  list.push_back("transpose_reverse");
  list.push_back("transpose_batch_norm_training");
  list.push_back("transpose_batch_norm_inference");
  list.push_back("transpose_batch_norm_grad");
  list.push_back("transpose_if");
  list.push_back("transpose_fft");
  list.push_back("transpose_reshape");

  if (aggressive) {
    list.push_back("transpose_elementwise(0)");
    list.push_back("transpose_like_broadcast_elementwise(0)");
  } else {
    list.push_back("transpose_elementwise(1)");
    list.push_back("transpose_like_broadcast_elementwise(1)");
  }
}

static void addTransposePropagateDownPasses(std::vector<std::string> &list) {
  list.push_back("reorder_elementwise_and_transpose<16>");
  list.push_back("elementwise_all_transpose_operands_simplify");
  list.push_back("broadcasting_elementwise_all_transpose_operands_simplify");
  list.push_back("slice_transpose");
  list.push_back("dynamic_slice_transpose");
  list.push_back("einsum_transpose<1>");
  list.push_back("slice_reshape_transpose<1>");
  list.push_back("reduce_transpose_simplify");
  list.push_back("reverse_transpose");
  list.push_back("transpose_all_users_slice");
}

static void addNoNanPasses(std::vector<std::string> &list, bool noNan) {
  list.push_back(passWithArg("no_nan_compare_simplify", noNan));
  list.push_back(passWithArg("no_nan_self_sub_simplify", noNan));
  list.push_back(passWithArg("no_nan_add_sub_simplify", noNan));
  list.push_back(passWithArg("no_nan_mul_simplify", noNan));
  list.push_back(passWithArg("no_nan_div_simplify", noNan));
  list.push_back(passWithArg("no_nan_compare_abs", noNan));
  list.push_back(passWithArg("abs_of_exp_simplify", noNan));
  list.push_back(passWithBenefitAndArg("dot_general_simplify", 16, noNan));
  list.push_back(passWithArg("not_compare", noNan));
  list.push_back(passWithArg("common_compare_expression_rewrite", noNan));
  list.push_back(passWithArg("square_abs_simplify", noNan));
  list.push_back(passWithArg("mul_zero_pad", noNan));
  list.push_back(passWithArg("div_zero_pad", noNan));
  list.push_back(passWithArg("binop_pad_to_concat_mul", noNan));
}

static void addAllFinitePasses(std::vector<std::string> &list) {
  list.push_back("all_finite_is_finite");
  list.push_back("all_finite_is_inf");
  list.push_back("all_finite_is_pos_inf");
  list.push_back("all_finite_is_neg_inf");
}

static void addRecognizeCommsPasses(std::vector<std::string> &list) {
  list.push_back("recognize_extend");
  list.push_back("recognize_wrap");
  list.push_back("recognize_rotate");
  list.push_back("wrap_slices_to_rotate");
  list.push_back("recognize_updatewithoutcorners");
  list.push_back("dusdus_to_dusextend");
}

static void addLowerCommsPasses(std::vector<std::string> &list) {
  list.push_back("lower_extend");
  list.push_back("lower_wrap");
  list.push_back("lower_rotate");
  list.push_back("lower_multirotate");
  list.push_back("lower_multislice");
  list.push_back("lower_updatewithoutcorners");
}

// Allocate a C string copy (caller must free).
static char *strdupCopy(const std::string &s) {
  char *result = (char *)malloc(s.size() + 1);
  if (result) {
    memcpy(result, s.c_str(), s.size() + 1);
  }
  return result;
}

} // namespace

void enzymexlaGetTransformPassesList(
    const EnzymeXLATransformPassesOptions *options, char **mainPasses,
    char **lowerPasses) {
  std::vector<std::string> list;
  int64_t maxConst = options->max_constant_threshold;
  int64_t whileUnroll = options->while_unroll_threshold;
  bool aggressive = options->aggressive_propagation;

  // Base passes
  addBaseTransformPasses(list, maxConst, whileUnroll,
                         options->enable_dot_formation_passes,
                         options->dot_general_precision);

  if (options->enable_self_to_convolution_like_passes) {
    addSelfToConvolutionLikePasses(list, options->convolution_precision);
  }

  // Structured tensors detection (syrk) — only when not sharded
  if (!options->is_sharded && options->raise_shlo_to_blas_lapack &&
      options->enable_structured_tensors_detection_passes) {
    addStructuredTensorsSyrkPasses(list);
  }

  // Structured tensors passes
  if (options->enable_structured_tensors_passes) {
    addStructuredTensorsPasses(list);
  }

  // Scatter/gather
  if (options->enable_scatter_gather_optimization_passes) {
    addScatterGatherPasses(list, maxConst);
  }

  // Diagonal tensor rewrite (requires both scatter/gather and structured
  // tensors)
  if (options->enable_scatter_gather_optimization_passes &&
      options->enable_structured_tensors_passes) {
    list.push_back("diagonal_tensor_dot_general_rewrite");
  }

  // Slice to batch
  if (options->enable_slice_to_batch_passes) {
    addSliceToBatchPasses(list);
  }

  // Reduce slice fusion
  if (options->enable_reduce_slice_fusion_passes) {
    addReduceSliceFusionPasses(list);
  }

  // Concat to batch
  if (options->enable_concat_to_batch_passes) {
    addConcatToBatchPasses(list);
  }

  // Loop raising
  if (options->enable_loop_raising_passes) {
    addLoopRaisingPasses(list);
  }

  // LICM
  if (options->enable_licm_optimization_passes) {
    addLICMPasses(list, options->loop_unswitch_threshold);
  }

  // Pad passes
  if (options->enable_pad_optimization_passes) {
    addPadPasses(list, maxConst, options->enable_licm_optimization_passes);
  }

  // Sharded programs rewrite up to 4 boxes of any rank so the partitioner
  // only communicates the written boxes. Unsharded programs fold empty masks
  // and single multi-dimensional box updates whose written operand shrinks in
  // place.
  list.push_back(passWithBenefitAndArg("select_static_mask_to_dus", 1,
                                       options->is_sharded ? 0 : 1));

  // Constant propagation
  addConstPropPasses(list, maxConst, options->max_reused_const_prop_size);

  // Optional runtime flags
  if (options->dus_slice_simplify) {
    list.push_back("dus_slice_simplify");
  }
  if (options->sum_to_reducewindow) {
    list.push_back("sum_to_reducewindow");
  }
  if (options->sum_to_conv) {
    list.push_back(
        passWithPrecision("sum_to_conv", 0, options->convolution_precision));
  }
  if (options->aggressive_sum_to_conv) {
    list.push_back(
        passWithPrecision("sum_to_conv", 1, options->convolution_precision));
  }
  if (options->while_concat) {
    list.push_back("while_concat");
    list.push_back("while_wrap");
    list.push_back("while_extend");
  }
  if (options->dus_to_concat) {
    list.push_back("dus_to_concat");
  }

  // Reshape propagation
  if (options->reshape_propagate == ENZYMEXLA_PROPAGATE_UP) {
    addReshapePropagateUpPasses(list, aggressive);
  } else if (options->reshape_propagate == ENZYMEXLA_PROPAGATE_DOWN) {
    addReshapePropagateDownPasses(list, aggressive);
  }

  // Transpose propagation
  if (options->transpose_propagate == ENZYMEXLA_PROPAGATE_UP) {
    addTransposePropagateUpPasses(list, aggressive);
  } else if (options->transpose_propagate == ENZYMEXLA_PROPAGATE_DOWN) {
    addTransposePropagateDownPasses(list);
  }

  // no_nan passes (always added, parameterized by flag)
  addNoNanPasses(list, options->no_nan);

  // all_finite
  if (options->all_finite) {
    addAllFinitePasses(list);
  }

  // Build the lower_transform_passes as a copy of list at this point
  std::vector<std::string> lowerList = list;

  // Recognize comms (added to main list only)
  if (options->recognize_comms) {
    addRecognizeCommsPasses(list);
  }

  // Lower comms (added to lower list only)
  if (options->lower_comms) {
    addLowerCommsPasses(lowerList);
  }

  // Exclude passes by base name (everything before the first '(' or '<').
  if (options->num_excluded_passes > 0) {
    std::unordered_set<std::string> excluded(options->excluded_passes,
                                             options->excluded_passes +
                                                 options->num_excluded_passes);
    auto baseName = [](const std::string &pass) -> std::string {
      auto end = pass.find_first_of("(<");
      return end == std::string::npos ? pass : pass.substr(0, end);
    };
    auto shouldExclude = [&](const std::string &p) {
      return excluded.count(baseName(p)) > 0;
    };
    list.erase(std::remove_if(list.begin(), list.end(), shouldExclude),
               list.end());
    lowerList.erase(
        std::remove_if(lowerList.begin(), lowerList.end(), shouldExclude),
        lowerList.end());
  }

  // Output
  std::string mainStr = absl::StrJoin(list, ";");
  std::string lowerStr = absl::StrJoin(lowerList, ";");

  *mainPasses = strdupCopy(mainStr);
  *lowerPasses = strdupCopy(lowerStr);
}

void enzymexlaFreeTransformPassesList(char *passes) { free(passes); }
