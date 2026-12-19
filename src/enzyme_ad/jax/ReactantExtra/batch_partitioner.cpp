#include "src/enzyme_ad/jax/ReactantExtra/batch_partitioner.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/call_once.h"
#include "absl/status/status.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/layout_util.h"
#include "xla/service/custom_call_sharding_helper.h"
#include "xla/service/spmd/spmd_partitioner.h"
#include "xla/service/spmd/spmd_partitioner_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace reactant {
namespace reactant_ffi {

namespace {

struct BatchMetadata {
  int64_t num_batch_dims = 0;
  std::vector<bool> is_batched_operand;
};

bool MatchesBatchDims(const xla::Shape &shape,
                      const std::vector<int64_t> &expected_batch_dims) {
  if (!shape.IsArray() ||
      shape.dimensions().size() < expected_batch_dims.size())
    return false;
  for (size_t d = 0; d < expected_batch_dims.size(); ++d) {
    if (shape.dimensions(d) != expected_batch_dims[d])
      return false;
  }
  return true;
}

std::optional<BatchMetadata> ParseBatchMetadata(const xla::HloInstruction *hlo) {
  if (hlo->opcode() != xla::HloOpcode::kCustomCall)
    return std::nullopt;
  const auto *custom_call = xla::Cast<xla::HloCustomCallInstruction>(hlo);

  auto maybe_num_batch_dims =
      custom_call->get_frontend_attribute("enzymexla.num_batch_dims");
  if (!maybe_num_batch_dims.has_value())
    maybe_num_batch_dims =
        custom_call->get_frontend_attribute("num_batch_dims");
  if (!maybe_num_batch_dims.has_value())
    return std::nullopt;

  int64_t num_batch_dims = 0;
  if (!absl::SimpleAtoi(*maybe_num_batch_dims, &num_batch_dims) ||
      num_batch_dims <= 0)
    return std::nullopt;

  const int64_t num_operands = hlo->operand_count();
  if (num_operands == 0)
    return std::nullopt;

  BatchMetadata meta;
  meta.num_batch_dims = num_batch_dims;
  meta.is_batched_operand.assign(num_operands, false);

  auto maybe_batched_ops =
      custom_call->get_frontend_attribute("enzymexla.batched_operands");
  if (maybe_batched_ops.has_value()) {
    for (absl::string_view token :
         absl::StrSplit(*maybe_batched_ops, ',', absl::SkipEmpty())) {
      int64_t idx = -1;
      if (!absl::SimpleAtoi(token, &idx) || idx < 0 || idx >= num_operands)
        return std::nullopt;
      meta.is_batched_operand[idx] = true;
    }
  } else {
    for (int64_t i = 0; i < num_operands; ++i) {
      const xla::Shape &shape = hlo->operand(i)->shape();
      if (shape.IsArray() &&
          static_cast<int64_t>(shape.dimensions().size()) >= num_batch_dims)
        meta.is_batched_operand[i] = true;
    }
  }

  std::vector<int64_t> expected_batch_dims;
  for (int64_t i = 0; i < num_operands; ++i) {
    if (!meta.is_batched_operand[i])
      continue;
    const xla::Shape &shape = hlo->operand(i)->shape();
    if (!shape.IsArray() ||
        static_cast<int64_t>(shape.dimensions().size()) < num_batch_dims)
      return std::nullopt;
    if (expected_batch_dims.empty()) {
      expected_batch_dims.assign(shape.dimensions().begin(),
                                 shape.dimensions().begin() + num_batch_dims);
    } else if (!MatchesBatchDims(shape, expected_batch_dims)) {
      return std::nullopt;
    }
  }
  if (expected_batch_dims.empty())
    return std::nullopt;

  // Validate result shapes: every non-scalar result must match
  // `expected_batch_dims` on its leading dimensions, and at least one result
  // must be batched.
  const xla::Shape &out_shape = hlo->shape();
  if (xla::ShapeUtil::IsEmptyTuple(out_shape))
    return std::nullopt;

  auto validate_leaf = [&](const xla::Shape &leaf, bool &any_batched) -> bool {
    if (!leaf.IsArray())
      return false;
    if (leaf.dimensions().empty())
      return true;
    if (!MatchesBatchDims(leaf, expected_batch_dims))
      return false;
    any_batched = true;
    return true;
  };

  bool any_batched_result = false;
  if (out_shape.IsTuple()) {
    for (const xla::Shape &sub : out_shape.tuple_shapes()) {
      if (!validate_leaf(sub, any_batched_result))
        return std::nullopt;
    }
  } else {
    if (!validate_leaf(out_shape, any_batched_result))
      return std::nullopt;
  }
  if (!any_batched_result)
    return std::nullopt;

  return meta;
}

xla::HloSharding GetBatchSharding(const xla::HloSharding &sharding,
                                  int64_t num_batch_dims) {
  if (!sharding.IsTiled() || num_batch_dims <= 0 ||
      num_batch_dims > sharding.TiledDataRank())
    return xla::HloSharding::Replicate(sharding.metadata());

  const int64_t num_replicate_dims = sharding.TiledDataRank() - num_batch_dims;
  if (num_replicate_dims == 0)
    return sharding;
  std::vector<int64_t> replicate_dims;
  replicate_dims.reserve(num_replicate_dims);
  for (int64_t d = num_batch_dims; d < sharding.TiledDataRank(); ++d)
    replicate_dims.push_back(d);
  xla::HloSharding batch_sharding =
      xla::hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
          sharding, replicate_dims);
  return xla::hlo_sharding_util::RemoveShapeDimensions(batch_sharding,
                                                       replicate_dims);
}

xla::HloSharding InsertNonBatchSharding(const xla::HloSharding &batch_sharding,
                                        int64_t num_replicate_dims) {
  if (!batch_sharding.IsTiled() || num_replicate_dims < 0)
    return xla::HloSharding::Replicate(batch_sharding.metadata());
  if (num_replicate_dims == 0)
    return batch_sharding;
  return xla::hlo_sharding_util::AddShapeDimensions(
      batch_sharding, batch_sharding.TiledDataRank(), num_replicate_dims);
}

std::pair<xla::Shape, xla::HloSharding> ComputeResultShapeAndSharding(
    const xla::Shape &shape, const xla::HloSharding &batch_sharding,
    int64_t num_batch_dims) {
  if (!shape.IsTuple()) {
    if (static_cast<int64_t>(shape.dimensions().size()) < num_batch_dims) {
      xla::HloSharding replicated =
          xla::HloSharding::Replicate(batch_sharding.metadata());
      return {shape, std::move(replicated)};
    }
    const int64_t num_replicate_dims =
        static_cast<int64_t>(shape.dimensions().size()) - num_batch_dims;
    xla::HloSharding result_sharding =
        InsertNonBatchSharding(batch_sharding, num_replicate_dims);
    xla::Shape result_shape =
        xla::spmd::MakePartitionedShape(shape, result_sharding);
    return {std::move(result_shape), std::move(result_sharding)};
  }

  const size_t num_results = shape.tuple_shapes().size();
  std::vector<xla::Shape> result_shapes;
  result_shapes.reserve(num_results);
  std::vector<xla::HloSharding> result_shardings;
  result_shardings.reserve(num_results);
  for (size_t i = 0; i < num_results; ++i) {
    auto [sub_shape, sub_sharding] = ComputeResultShapeAndSharding(
        shape.tuple_shapes(i), batch_sharding, num_batch_dims);
    result_shapes.push_back(std::move(sub_shape));
    result_shardings.push_back(std::move(sub_sharding));
  }
  xla::Shape tuple_shape = xla::ShapeUtil::MakeTupleShape(result_shapes);
  xla::HloSharding tuple_sharding =
      xla::HloSharding::Tuple(tuple_shape, result_shardings);
  return {std::move(tuple_shape), std::move(tuple_sharding)};
}

std::optional<xla::HloSharding> ExtractTiledBatchShardingFromResultSharding(
    const xla::Shape &shape, const xla::HloSharding &sharding,
    int64_t num_batch_dims) {
  std::vector<xla::HloSharding> tiled_shardings;
  auto collect = [&](const xla::Shape &leaf_shape,
                     const xla::HloSharding &leaf_sharding) {
    if (!leaf_shape.IsArray() ||
        static_cast<int64_t>(leaf_shape.dimensions().size()) < num_batch_dims)
      return;
    xla::HloSharding bs = GetBatchSharding(leaf_sharding, num_batch_dims);
    if (bs.IsTiled())
      tiled_shardings.push_back(std::move(bs));
  };

  if (shape.IsTuple() && sharding.IsTuple()) {
    const auto &elems = sharding.tuple_elements();
    if (elems.size() == shape.tuple_shapes().size()) {
      for (size_t i = 0; i < elems.size(); ++i)
        collect(shape.tuple_shapes(i), elems[i]);
    }
  } else if (!shape.IsTuple() && !sharding.IsTuple()) {
    collect(shape, sharding);
  }

  if (tiled_shardings.empty())
    return std::nullopt;
  return xla::hlo_sharding_util::FindCommonSharding(tiled_shardings);
}

std::optional<xla::HloSharding> ExtractTiledBatchShardingFromOperands(
    const xla::HloInstruction *hlo, const BatchMetadata &meta) {
  std::vector<xla::HloSharding> tiled_shardings;
  for (int64_t i = 0; i < hlo->operand_count(); ++i) {
    if (!meta.is_batched_operand[i])
      continue;
    const xla::HloInstruction *operand = hlo->operand(i);
    if (!operand->has_sharding())
      continue;
    xla::HloSharding bs =
        GetBatchSharding(operand->sharding(), meta.num_batch_dims);
    if (bs.IsTiled())
      tiled_shardings.push_back(std::move(bs));
  }
  if (tiled_shardings.empty())
    return std::nullopt;
  return xla::hlo_sharding_util::FindCommonSharding(tiled_shardings);
}

absl::Status UpdateLayoutConstraints(
    const xla::HloCustomCallInstruction *orig,
    xla::HloCustomCallInstruction *cloned,
    const std::vector<xla::HloInstruction *> &new_operands) {
  if (!orig->layout_constrained())
    return absl::OkStatus();
  std::vector<xla::Shape> operand_shapes_with_layout;
  operand_shapes_with_layout.reserve(new_operands.size());
  for (size_t i = 0; i < new_operands.size(); ++i) {
    xla::Shape operand_shape = new_operands[i]->shape();
    absl::Status status = xla::LayoutUtil::CopyLayoutBetweenShapes(
        orig->operand_shapes_with_layout()[i], &operand_shape);
    if (!status.ok())
      return status;
    operand_shapes_with_layout.push_back(std::move(operand_shape));
  }
  cloned->set_operand_shapes_with_layout(std::move(operand_shapes_with_layout));
  return absl::OkStatus();
}

// Batch-dimension SPMD partitioner for EnzymeXLA JIT custom calls and GPU
// LAPACK FFI custom calls. Unlike `xla::CustomCallBatchPartitioner`, this
// partitioner:
//   - Only activates when batch frontend metadata (`enzymexla.num_batch_dims`
//     or `num_batch_dims`) is present; non-batched calls fall back to
//     `DefaultAction`.
//   - Supports invariant (non-batched) operands such as scalar dimensions or
//     shared buffers via `enzymexla.batched_operands`, keeping them replicated.
//   - Preserves `output_to_operand_aliasing`, `backend_config`,
//     `frontend_attributes`, `custom_call_has_side_effect`, and layouts via
//     `CloneWithNewOperands`.
class EnzymeXLABatchCustomCallPartitioner : public xla::CustomCallPartitioner {
 public:
  bool IsCustomCallShardable(
      const xla::HloInstruction *instruction) const override {
    return ParseBatchMetadata(instruction).has_value();
  }

  bool CanPropagateShardingToOperands(
      const xla::HloInstruction *instruction) const override {
    return IsCustomCallShardable(instruction);
  }

  xla::HloSharding PropagateUserSharding(
      const xla::HloInstruction *instruction, const xla::HloInstruction *user,
      const xla::HloSharding &sharding) const override {
    auto meta = ParseBatchMetadata(instruction);
    if (!meta.has_value())
      return xla::HloSharding::Replicate();
    auto maybe_batch_sharding = ExtractTiledBatchShardingFromResultSharding(
        instruction->shape(), sharding, meta->num_batch_dims);
    xla::HloSharding batch_sharding = maybe_batch_sharding.value_or(
        xla::HloSharding::Replicate(sharding.metadata()));
    auto [_, result_sharding] = ComputeResultShapeAndSharding(
        instruction->shape(), batch_sharding, meta->num_batch_dims);
    return result_sharding;
  }

  std::optional<xla::HloSharding> InferShardingFromOperands(
      const xla::HloInstruction *instruction) const override {
    auto meta = ParseBatchMetadata(instruction);
    if (!meta.has_value())
      return std::nullopt;
    auto maybe_batch_sharding =
        ExtractTiledBatchShardingFromOperands(instruction, *meta);
    xla::HloSharding batch_sharding =
        maybe_batch_sharding.value_or(xla::HloSharding::Replicate());
    auto [_, result_sharding] = ComputeResultShapeAndSharding(
        instruction->shape(), batch_sharding, meta->num_batch_dims);
    return result_sharding;
  }

  absl::Status Partition(xla::spmd::SpmdPartitioningVisitor *partitioner,
                         xla::HloInstruction *hlo) const override {
    if (!hlo->has_sharding())
      return partitioner->DefaultAction(hlo);

    if (hlo->sharding().IsSingleDevice())
      return partitioner->HandleSingleDevice(hlo);

    const auto *custom_call = xla::Cast<xla::HloCustomCallInstruction>(hlo);
    if (hlo->sharding().IsManual()) {
      std::vector<xla::HloInstruction *> new_operands;
      new_operands.reserve(hlo->operand_count());
      for (xla::HloInstruction *operand : hlo->operands())
        new_operands.push_back(partitioner->GetPartitionedHlo(operand).hlo());

      std::unique_ptr<xla::HloInstruction> cloned =
          hlo->CloneWithNewOperands(hlo->shape(), new_operands);
      absl::Status layout_status = UpdateLayoutConstraints(
          custom_call, xla::Cast<xla::HloCustomCallInstruction>(cloned.get()),
          new_operands);
      if (!layout_status.ok())
        return layout_status;

      xla::HloInstruction *partitioned_hlo =
          partitioner->builder()->AddInstruction(std::move(cloned));
      if (hlo->shape().IsTuple()) {
        std::vector<xla::HloSharding> subshardings(
            hlo->sharding().tuple_elements().size(),
            xla::HloSharding::SingleDevice(0));
        partitioned_hlo->set_sharding(
            xla::HloSharding::Tuple(hlo->shape(), subshardings));
      } else {
        partitioned_hlo->set_sharding(xla::HloSharding::SingleDevice(0));
      }
      partitioner->SetPartitionedHlo(hlo, partitioned_hlo);
      return absl::OkStatus();
    }

    auto meta = ParseBatchMetadata(hlo);
    if (!meta.has_value())
      return partitioner->DefaultAction(hlo);

    auto result_batch_sharding = ExtractTiledBatchShardingFromResultSharding(
        hlo->shape(), hlo->sharding(), meta->num_batch_dims);
    auto operand_batch_sharding =
        ExtractTiledBatchShardingFromOperands(hlo, *meta);

    xla::HloSharding batch_sharding = xla::HloSharding::Replicate();
    if (result_batch_sharding.has_value() &&
        operand_batch_sharding.has_value()) {
      batch_sharding = xla::hlo_sharding_util::FindCommonSharding(
          {*result_batch_sharding, *operand_batch_sharding},
          *result_batch_sharding);
    } else if (result_batch_sharding.has_value()) {
      batch_sharding = *result_batch_sharding;
    } else if (operand_batch_sharding.has_value()) {
      batch_sharding = *operand_batch_sharding;
    }

    if (!batch_sharding.IsTiled())
      return partitioner->DefaultAction(hlo);

    auto [result_shape, result_sharding] = ComputeResultShapeAndSharding(
        hlo->shape(), batch_sharding, meta->num_batch_dims);
    if (custom_call->layout_constrained()) {
      absl::Status status =
          xla::LayoutUtil::CopyLayoutBetweenShapes(hlo->shape(), &result_shape);
      if (!status.ok())
        return status;
    }

    const int64_t num_operands = hlo->operand_count();
    std::vector<xla::HloInstruction *> partitioned_operands;
    partitioned_operands.reserve(num_operands);
    for (int64_t i = 0; i < num_operands; ++i) {
      xla::HloSharding operand_sharding = xla::HloSharding::Replicate();
      if (meta->is_batched_operand[i]) {
        const int64_t num_replicate_dims =
            static_cast<int64_t>(hlo->operand(i)->shape().dimensions().size()) -
            meta->num_batch_dims;
        operand_sharding =
            InsertNonBatchSharding(batch_sharding, num_replicate_dims);
      }
      xla::spmd::PartitionedHlo partitioned_operand =
          partitioner->GetPartitionedHlo(hlo->operand(i))
              .Reshard(operand_sharding);
      partitioned_operands.push_back(partitioned_operand.hlo());
    }

    std::unique_ptr<xla::HloInstruction> cloned =
        hlo->CloneWithNewOperands(result_shape, partitioned_operands);
    absl::Status layout_status = UpdateLayoutConstraints(
        custom_call, xla::Cast<xla::HloCustomCallInstruction>(cloned.get()),
        partitioned_operands);
    if (!layout_status.ok())
      return layout_status;

    xla::HloInstruction *partitioned_hlo =
        partitioner->builder()->AddInstruction(std::move(cloned));
    partitioned_hlo->set_sharding(result_sharding);

    xla::spmd::PartitionedHlo result_partitioned =
        xla::spmd::PartitionedHlo(partitioned_hlo, hlo->shape(),
                                  partitioner->MakePartitioningState())
            .Reshard(hlo->sharding());
    partitioner->SetPartitionedHlo(hlo, std::move(result_partitioned));
    return absl::OkStatus();
  }
};

}  // namespace

void registerBatchCustomCallPartitioners() {
  static absl::once_flag once;
  absl::call_once(once, []() {
    static constexpr absl::string_view kTargets[] = {
        "enzymexla_compile_cpu",
        "enzymexla_compile_cpu_with_error",
        "enzymexla_compile_gpu",
        "enzymexla_compile_gpu_with_error",
        "cusolver_getrf_ffi",
        "hipsolver_getrf_ffi",
        "cu_lu_pivots_to_permutation",
        "hip_lu_pivots_to_permutation",
        "cusolver_geqrf_ffi",
        "hipsolver_geqrf_ffi",
        "cusolver_orgqr_ffi",
        "hipsolver_orgqr_ffi",
        "cusolver_gesvd_ffi",
        "hipsolver_gesvd_ffi",
        "cusolver_gesvdj_ffi",
        "hipsolver_gesvdj_ffi",
        "cusolver_gesdd_ffi",
        "hipsolver_gesdd_ffi",
        "cusparse_gtsv2_ffi",
        "hipsparse_gtsv2_ffi",
    };
    for (absl::string_view target : kTargets) {
      xla::RegisterCustomCallPartitioner(
          target, std::make_unique<EnzymeXLABatchCustomCallPartitioner>());
    }
  });
}

}  // namespace reactant_ffi
}  // namespace reactant
