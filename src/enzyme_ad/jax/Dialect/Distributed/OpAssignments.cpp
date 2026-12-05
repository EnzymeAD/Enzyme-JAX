#include "OpAssignments.h"

#include "ChunkAxis.h"
#include "Utilities.h"
#include "mlir/IR/BuiltinOps.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

namespace mlir::enzyme::distributed {

using Kind = SlotFactor::Kind;

//===----------------------------------------------------------------------===//
// Factors from the IR
//===----------------------------------------------------------------------===//

FailureOr<SlotFactor> readFactor(TypedValue<axis::AxisFactorType> factor) {
  FailureOr<TypedValue<axis::AxisTypeInterface>> provenanceAxis =
      axis::getFactorProvenanceAxis(factor);
  if (failed(provenanceAxis))
    return emitError(factor.getLoc())
           << "a factor must come from an axis.factor of a canonical axis to "
              "be read";
  TypedValue<axis::AxisTypeInterface> provenance = *provenanceAxis;
  Type type = provenance.getType();
  SlotFactor result{Kind::DeviceLocal, axis::getFactorExtent(factor)};
  if (isa<DeviceLocalAxisType>(type))
    return result;
  if (isa<ReplicationAxisType>(type)) {
    result.kind = Kind::Replication;
    return result;
  }
  if (isa<PhysicalCommAxisType>(type)) {
    auto axisResult = cast<OpResult>(Value(provenance));
    auto getAxes = cast<GetPhysicalMeshAxesOp>(axisResult.getOwner());
    result.kind = Kind::Physical;
    result.mesh = getAxes.getPhysicalMeshAttr();
    result.axis = axisResult.getResultNumber();
    result.stride = axis::getFactorStride(factor);
    return result;
  }
  if (isa<LogicalMeshAxisType>(type))
    return emitError(factor.getLoc())
           << "a logical mesh axis has no physical digits; bind logical axes "
              "to physical ones before reading assignments";
  // The remaining axis type is a shape axis.
  return emitError(factor.getLoc())
         << "a partitioning slot may hold only physical, device-local and "
            "replication factors, not a shape axis";
}

bool isInterleaved(const SlotFactors &factors) {
  InterleavingScan scan;
  for (const SlotFactor &factor : factors) {
    if (factor.kind == Kind::DeviceLocal)
      scan.visitDeviceLocal(factor.extent);
    else if (factor.kind == Kind::Physical)
      scan.visitPhysical(factor.extent);
  }
  return scan.isInterleaved();
}

bool hasInterleavedDimension(ArrayRef<SlotFactors> dimensionFactors) {
  return llvm::any_of(dimensionFactors, isInterleaved);
}

bool holdsDigit(const SlotFactors &factors) {
  return llvm::any_of(factors, [](const SlotFactor &factor) {
    return factor.kind == Kind::Physical && factor.extent > 1;
  });
}

// A missing sharding attribute lists nothing.
static ArrayRef<IndexedTensorShardingAttr> getShardings(Operation *op,
                                                        StringRef name) {
  auto attribute = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(name);
  return attribute ? attribute.getShardings()
                   : ArrayRef<IndexedTensorShardingAttr>();
}

SmallVector<int64_t> getReducedSlots(Operation *op,
                                     ArrayRef<SlotFactors> slots) {
  llvm::SmallDenseSet<int64_t> resultSlots;
  for (IndexedTensorShardingAttr sharding :
       getShardings(op, "distributed.output_shardings"))
    for (DenseI64ArrayAttr dimension : sharding.getDimPartitioningAxes())
      resultSlots.insert(dimension.asArrayRef().begin(),
                         dimension.asArrayRef().end());
  SmallVector<int64_t> reduced;
  for (IndexedTensorShardingAttr sharding :
       getShardings(op, "distributed.argument_shardings"))
    for (DenseI64ArrayAttr dimension : sharding.getDimPartitioningAxes())
      for (int64_t slot : dimension.asArrayRef())
        if (!resultSlots.contains(slot) && holdsDigit(slots[slot]) &&
            !llvm::is_contained(reduced, slot))
          reduced.push_back(slot);
  return reduced;
}

bool hasPartialResults(Operation *op, ArrayRef<SlotFactors> slots) {
  return llvm::any_of(getShardings(op, "distributed.output_shardings"),
                      [](IndexedTensorShardingAttr sharding) {
                        return !sharding.getUnreducedAxes().empty();
                      }) ||
         !getReducedSlots(op, slots).empty();
}

bool selectsLoweringOnlyBaseCase(const GrammarKindEntry &entry, Operation *op,
                                 ArrayRef<SlotFactors> slots,
                                 ArrayRef<int64_t> heldResultDimensions) {
  if (!entry.needsBaseCase)
    return true;
  if (!entry.createsPartials)
    return hasPartialResults(op, slots) ||
           entry.needsBaseCase(op, heldResultDimensions);
  // A result axis unreduced on no operand, which the op doesn't reduce over
  // either, also selects the base case, whose recordRewritten rejects it.
  llvm::SmallDenseSet<int64_t> carried;
  for (IndexedTensorShardingAttr sharding :
       getShardings(op, "distributed.argument_shardings"))
    carried.insert(sharding.getUnreducedAxes().asArrayRef().begin(),
                   sharding.getUnreducedAxes().asArrayRef().end());
  bool invented =
      llvm::any_of(getShardings(op, "distributed.output_shardings"),
                   [&](IndexedTensorShardingAttr sharding) {
                     return llvm::any_of(
                         sharding.getUnreducedAxes().asArrayRef(),
                         [&](int64_t slot) { return !carried.contains(slot); });
                   });
  return invented || !getReducedSlots(op, slots).empty() ||
         entry.needsBaseCase(op, heldResultDimensions);
}

Value buildPhysicalMajorView(OpBuilder &builder, Location loc, Value value,
                             ArrayRef<SlotFactors> dimensionFactors,
                             bool toPhysicalMajor) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<DimReorder> reorders;
  for (auto [dimension, factors] : llvm::enumerate(dimensionFactors)) {
    if (!isInterleaved(factors))
      continue;
    DimReorder reorder;
    reorder.dim = dimension;
    int64_t product = 1;
    for (const SlotFactor &factor : factors) {
      assert((factor.kind != Kind::Replication || factor.extent == 1) &&
             "a replication factor takes no digit, which the view doesn't "
             "model");
      reorder.extents.push_back(factor.extent);
      product *= factor.extent;
    }
    reorder.remainder = type.getDimSize(dimension) / product;
    for (bool physical : {true, false})
      for (auto [position, factor] : llvm::enumerate(factors))
        if ((factor.kind == Kind::Physical) == physical)
          reorder.newPositions.push_back(position);
    reorders.push_back(std::move(reorder));
  }
  if (reorders.empty())
    return value;
  return buildRelayout(builder, loc, value, reorders, toPhysicalMajor);
}

FailureOr<SlotFactors> readSlotFactors(Value slot) {
  auto factors = axis::getProductProvenanceFactors(
      cast<TypedValue<axis::FactorGroupType>>(slot));
  assert(succeeded(factors) && "slot is not an axis.product");
  SlotFactors result;
  for (TypedValue<axis::AxisFactorType> factor : *factors) {
    FailureOr<SlotFactor> read = readFactor(factor);
    if (failed(read))
      return failure();
    result.push_back(*read);
  }
  return result;
}

SmallVector<SlotFactors>
getShardingFactors(const KernelReading &reading,
                   IndexedTensorShardingAttr sharding) {
  SmallVector<SlotFactors> dimensionFactors;
  for (DenseI64ArrayAttr slotIndices : sharding.getDimPartitioningAxes()) {
    SlotFactors &factors = dimensionFactors.emplace_back();
    for (int64_t slotIndex : slotIndices.asArrayRef())
      llvm::append_range(factors, reading.slots[slotIndex]);
  }
  return dimensionFactors;
}

namespace {

//===----------------------------------------------------------------------===//
// Mesh digits
//===----------------------------------------------------------------------===//

// The basis of `meshOp`, named `symbol`, cut at the borders of
// `physicalFactors`, which all lie on it. Fails, with an error on `anchor`,
// when the factors on an axis don't nest.
FailureOr<MeshBasis> buildMeshBasis(Operation *anchor, PhysicalMeshOp meshOp,
                                    FlatSymbolRefAttr symbol,
                                    ArrayRef<SlotFactor> physicalFactors) {
  TermMesh mesh;
  mesh.symbol = symbol;
  SmallVector<uint64_t> axisExtents;
  for (PhysicalCommAxisType axisType : getPhysicalAxes(meshOp))
    axisExtents.push_back(axisType.getExtent());
  SmallVector<axis::AtomFactor> atomFactors;
  for (const SlotFactor &factor : physicalFactors)
    if (factor.extent > 1)
      atomFactors.push_back(
          {factor.axis, (uint64_t)factor.extent, (uint64_t)factor.stride});
  FailureOr<axis::CommonAtoms> atoms =
      axis::computeCommonAtoms(axisExtents, atomFactors);
  if (failed(atoms))
    return anchor->emitError()
           << "the factors on a physical axis don't nest, so the axis has no "
              "common digits";
  SmallVector<SmallVector<int64_t>> digitOfAtom;
  for (size_t axisIndex = 0; axisIndex < axisExtents.size(); ++axisIndex) {
    SmallVector<int64_t> &digits = digitOfAtom.emplace_back();
    for (const axis::AxisAtom &atom : atoms->atomsOf(axisIndex)) {
      if (atom.extent == 1) {
        digits.push_back(-1);
        continue;
      }
      digits.push_back(mesh.digits.size());
      mesh.digits.push_back(
          MeshDigit{axisIndex, (int64_t)atom.stride, (int64_t)atom.extent});
    }
  }
  return MeshBasis{std::move(mesh), std::move(*atoms), std::move(digitOfAtom)};
}

// The mesh that `physicalFactors` live on, with each physical axis cut at the
// borders of every factor over it. The atoms of extent above 1 become digits.
//
// - Factors of extent above 1 must all name one PhysicalMesh.
// - With only unit factors, the first factor's mesh is used.
// - With no physical factor, the module's only PhysicalMesh is used.
// - A non-null `programMesh` must be the module's only PhysicalMesh, which
//   the mesh chosen above names. It is used directly, skipping a symbol lookup
//   that is linear in the module's top-level ops.
FailureOr<MeshBasis> buildMesh(Operation *anchor,
                               ArrayRef<SlotFactor> physicalFactors,
                               PhysicalMeshOp programMesh = PhysicalMeshOp()) {
  TermMesh mesh;
  for (const SlotFactor &factor : physicalFactors) {
    if (factor.extent == 1)
      continue;
    if (mesh.symbol && mesh.symbol != factor.mesh)
      return anchor->emitError()
             << "factors of both " << mesh.symbol << " and " << factor.mesh
             << " are on one term; a term has one physical mesh";
    mesh.symbol = factor.mesh;
  }
  if (!mesh.symbol && !physicalFactors.empty())
    mesh.symbol = physicalFactors.front().mesh;
  PhysicalMeshOp meshOp;
  if (programMesh) {
    // A chunk copy of the mesh (withChunkAxis) keeps its name, so the name
    // alone doesn't identify the program's mesh.
    assert((!mesh.symbol ||
            mesh.symbol.getAttr() == programMesh.getSymNameAttr()) &&
           programMesh->getParentOp() ==
               SymbolTable::getNearestSymbolTable(anchor) &&
           !getChunkAxis(programMesh) &&
           "the factors are on the program's own PhysicalMesh");
    meshOp = programMesh;
    mesh.symbol = FlatSymbolRefAttr::get(meshOp.getSymNameAttr());
  } else if (mesh.symbol) {
    meshOp = *resolveSymbolOpFromAttr<PhysicalMeshOp>(anchor, mesh.symbol);
  } else {
    FailureOr<PhysicalMeshOp> unique =
        findUniquePhysicalMesh(anchor->getParentOfType<ModuleOp>());
    if (failed(unique))
      return failure();
    meshOp = *unique;
    mesh.symbol = FlatSymbolRefAttr::get(meshOp.getSymNameAttr());
  }
  return buildMeshBasis(anchor, meshOp, mesh.symbol, physicalFactors);
}

} // namespace

SmallVector<size_t> getMeshDigits(const MeshBasis &basis,
                                  const SlotFactor &factor) {
  assert(factor.kind == Kind::Physical && "only a physical factor has digits");
  axis::AtomRange range = basis.atoms.rangeOf(
      {factor.axis, (uint64_t)factor.extent, (uint64_t)factor.stride});
  SmallVector<size_t> digits;
  for (size_t atom = range.first; atom < range.first + range.count; ++atom) {
    assert(basis.digitOfAtom[factor.axis][atom] >= 0 &&
           "a factor of extent above 1 covers only atoms of extent above 1");
    digits.push_back(basis.digitOfAtom[factor.axis][atom]);
  }
  return digits;
}

namespace {

// Appends the physical factors of every dimension to `physical`.
void appendPhysical(ArrayRef<SlotFactors> dimensionFactors,
                    SmallVectorImpl<SlotFactor> &physical) {
  for (const SlotFactors &factors : dimensionFactors)
    llvm::copy_if(
        factors, std::back_inserter(physical),
        [](const SlotFactor &factor) { return factor.kind == Kind::Physical; });
}

//===----------------------------------------------------------------------===//
// One tensor's layout
//===----------------------------------------------------------------------===//

// The layout of a tensor whose dimension d has factors `dimensionFactors[d]`,
// major to minor. Each dimension's list must end with its remainder (see
// withRemainders). Factors of extent 1 take no digit, and otherwise:
// - A physical factor takes the mesh digits it covers, all held.
// - A device-local factor takes one local digit.
// - A replication factor takes none.
TensorAssignment layoutTensor(const MeshBasis &basis,
                              ArrayRef<SlotFactors> dimensionFactors) {
  TensorAssignment tensor;
  tensor.layout.assign(basis.mesh.digits.size(), std::nullopt);
  for (auto [dimension, factors] : llvm::enumerate(dimensionFactors)) {
    SmallVector<int64_t> &digits = tensor.dims.emplace_back();
    for (const SlotFactor &factor : factors) {
      if (factor.extent == 1)
        continue;
      switch (factor.kind) {
      case Kind::Physical:
        for (size_t meshDigit : getMeshDigits(basis, factor)) {
          assert(!tensor.layout[meshDigit] && "a digit is held twice");
          tensor.layout[meshDigit] =
              DigitPlace{(int64_t)dimension, (int64_t)digits.size()};
          digits.push_back(basis.mesh.digits[meshDigit].extent);
        }
        break;
      case Kind::DeviceLocal:
        digits.push_back(factor.extent);
        break;
      case Kind::Replication:
        break;
      }
    }
  }
  tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  return tensor;
}

// `dimensionFactors` with each dimension's remainder appended as a
// device-local factor.
SmallVector<SlotFactors> withRemainders(ArrayRef<SlotFactors> dimensionFactors,
                                        ArrayRef<int64_t> remainders) {
  SmallVector<SlotFactors> result;
  for (auto [factors, remainder] :
       llvm::zip_equal(dimensionFactors, remainders)) {
    SlotFactors &withRemainder = result.emplace_back(factors);
    withRemainder.push_back(SlotFactor{Kind::DeviceLocal, remainder});
  }
  return result;
}

//===----------------------------------------------------------------------===//
// Kernels and their body ops
//===----------------------------------------------------------------------===//

// The layout of a tensor of type `type` sharded by `sharding` over the
// kernel's slots.
TensorAssignment layoutShardedTensor(const KernelReading &reading,
                                     IndexedTensorShardingAttr sharding,
                                     RankedTensorType type) {
  SmallVector<SlotFactors> dimensionFactors =
      getShardingFactors(reading, sharding);
  assert((int64_t)dimensionFactors.size() == type.getRank() &&
         "sharding has one entry per tensor dimension");
  // A dimension's remainder is its size over the product of its
  // non-replication factors, since a replication factor takes no digit.
  SmallVector<int64_t> remainders;
  for (auto [factors, size] :
       llvm::zip_equal(dimensionFactors, type.getShape())) {
    int64_t partitioned = 1;
    for (const SlotFactor &factor : factors)
      if (factor.kind != Kind::Replication)
        partitioned *= factor.extent;
    assert(size % partitioned == 0 &&
           "a dimension is divisible by its partitioning factors");
    remainders.push_back(size / partitioned);
  }
  return layoutTensor(reading.mesh,
                      withRemainders(dimensionFactors, remainders));
}

void appendShardedTensors(const KernelReading &reading,
                          IndexedTensorShardingPerValueAttr shardings,
                          TypeRange types,
                          SmallVectorImpl<TensorAssignment> &tensors) {
  assert(shardings.getShardings().size() == types.size() &&
         "one sharding per value");
  for (auto [sharding, type] : llvm::zip_equal(shardings.getShardings(), types))
    tensors.push_back(
        layoutShardedTensor(reading, sharding, cast<RankedTensorType>(type)));
}

} // namespace

namespace {

// Calls `visit` with the place and the factor of each digit that a
// device-local factor forms in a tensor `sharding` partitions over the
// kernel's slots, stopping when `visit` returns true.
//
// Digits are counted as layoutTensor counts them:
// - a factor of extent 1, or a replication factor, takes none;
// - a physical factor takes one per mesh digit it covers;
// - a device-local factor takes one.
void visitLocalDigits(const KernelReading &reading,
                      IndexedTensorShardingAttr sharding,
                      function_ref<bool(DigitPlace, KernelSlotFactor)> visit) {
  for (auto [dimension, slotIndices] :
       llvm::enumerate(sharding.getDimPartitioningAxes())) {
    int64_t digit = 0;
    for (int64_t slot : slotIndices.asArrayRef()) {
      for (auto [index, factor] : llvm::enumerate(reading.slots[slot])) {
        if (factor.extent == 1)
          continue;
        switch (factor.kind) {
        case Kind::Physical:
          digit += getMeshDigits(reading.mesh, factor).size();
          break;
        case Kind::DeviceLocal:
          if (visit(DigitPlace{(int64_t)dimension, digit},
                    KernelSlotFactor{(size_t)slot, index}))
            return;
          ++digit;
          break;
        case Kind::Replication:
          break;
        }
      }
    }
  }
}

} // namespace

std::optional<KernelSlotFactor>
getDigitFactor(const KernelReading &reading, IndexedTensorShardingAttr sharding,
               DigitPlace place) {
  std::optional<KernelSlotFactor> found;
  visitLocalDigits(reading, sharding,
                   [&](DigitPlace at, KernelSlotFactor factor) {
                     if (at != place)
                       return false;
                     found = factor;
                     return true;
                   });
  return found;
}

std::optional<DigitPlace> getFactorDigit(const KernelReading &reading,
                                         IndexedTensorShardingAttr sharding,
                                         KernelSlotFactor factor) {
  std::optional<DigitPlace> found;
  visitLocalDigits(reading, sharding,
                   [&](DigitPlace at, KernelSlotFactor other) {
                     if (!(other == factor))
                       return false;
                     found = at;
                     return true;
                   });
  return found;
}

FailureOr<KernelReading> meshFromKernel(DistributedKernelOp kernel,
                                        SlotResolver resolve,
                                        PhysicalMeshOp programMesh) {
  SmallVector<SlotFactors> slots;
  for (Value slot : kernel.getPartitioningAxes()) {
    FailureOr<SlotFactors> factors = resolve(slot);
    if (failed(factors))
      return failure();
    slots.push_back(std::move(*factors));
  }
  SmallVector<SlotFactor> physical;
  appendPhysical(slots, physical);
  FailureOr<MeshBasis> mesh = buildMesh(kernel, physical, programMesh);
  if (failed(mesh))
    return failure();
  return KernelReading{kernel, std::move(slots), std::move(*mesh)};
}

KernelReading readingOnChunkAxis(const KernelReading &reading,
                                 ArrayRef<KernelSlotFactor> factors,
                                 PhysicalMeshOp chunkMesh) {
  std::optional<size_t> chunkAxis = getChunkAxis(chunkMesh);
  assert(chunkAxis && "the chunk is held on a mesh copy with a chunk axis");
  int64_t count = getPhysicalAxes(chunkMesh)[*chunkAxis].getExtent();
  SmallVector<int64_t> extents;
  for (KernelSlotFactor factor : factors) {
    const SlotFactor &chunked = reading.slots[factor.slot][factor.factor];
    assert(chunked.kind == Kind::DeviceLocal &&
           "a chunk holds device-local factors");
    extents.push_back(chunked.extent);
  }
  std::variant<SmallVector<int64_t>, std::string> taken =
      takeChunkExtents(extents, count);
  assert(std::holds_alternative<SmallVector<int64_t>>(taken) &&
         std::get<SmallVector<int64_t>>(taken).size() == factors.size() &&
         "the factors reach the chunk count, each whole but the last");
  ArrayRef<int64_t> takenExtents = std::get<SmallVector<int64_t>>(taken);

  SmallVector<SlotFactors> slots = reading.slots;
  SmallVector<uint64_t> strides = axis::digitStrides(llvm::map_to_vector(
      takenExtents, [](int64_t extent) { return (uint64_t)extent; }));
  for (auto [factor, extent, stride] :
       llvm::zip_equal(factors, takenExtents, strides))
    slots[factor.slot][factor.factor] =
        SlotFactor{Kind::Physical, extent, reading.mesh.mesh.symbol, *chunkAxis,
                   (int64_t)stride};
  // Inserted once every member is replaced, so that the members' indices
  // still name them.
  const KernelSlotFactor &last = factors.back();
  if (int64_t rest = extents.back() / takenExtents.back(); rest > 1)
    slots[last.slot].insert(slots[last.slot].begin() + last.factor + 1,
                            SlotFactor{Kind::DeviceLocal, rest});
  SmallVector<SlotFactor> physical;
  appendPhysical(slots, physical);
  FailureOr<MeshBasis> mesh = buildMeshBasis(
      reading.kernel, chunkMesh, reading.mesh.mesh.symbol, physical);
  assert(succeeded(mesh) &&
         "the chunk axis's factors cut it into digits, which nest");
  return KernelReading{reading.kernel, std::move(slots), std::move(*mesh)};
}

FailureOr<TermAssignment> assignmentFromIR(Operation *op,
                                           const KernelReading &reading) {
  DistributedKernelOp kernel = reading.kernel;
  TermAssignment assignment;
  assignment.mesh = reading.mesh.mesh;
  if (op == kernel) {
    Block &body = kernel.getBody().front();
    appendShardedTensors(reading, kernel.getArgumentShardings(),
                         body.getArgumentTypes(), assignment.inputs);
    appendShardedTensors(reading, kernel.getOutputShardings(),
                         body.getTerminator()->getOperandTypes(),
                         assignment.outputs);
    return assignment;
  }
  assert(op->getParentOfType<DistributedKernelOp>() == kernel &&
         "op is not in the kernel that was read");
  auto argumentShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.argument_shardings");
  auto outputShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.output_shardings");
  assert(argumentShardings && outputShardings &&
         "a body op to read needs both sharding attributes");
  appendShardedTensors(reading, argumentShardings, op->getOperandTypes(),
                       assignment.inputs);
  appendShardedTensors(reading, outputShardings, op->getResultTypes(),
                       assignment.outputs);
  return assignment;
}

// Whether `digits` are what buildMesh reads back from slots for a mesh with
// physical axes `meshAxes`: the digits of each axis of extent above 1, in axis
// order and major-first within an axis, whose extents multiply to the axis.
static bool isReadBackMeshDigits(ValueRange meshAxes,
                                 ArrayRef<MeshDigit> digits) {
  size_t next = 0;
  for (auto [axisIndex, axisValue] : llvm::enumerate(meshAxes)) {
    int64_t remaining =
        cast<PhysicalCommAxisType>(axisValue.getType()).getExtent();
    for (; next < digits.size() && digits[next].axis == axisIndex; ++next) {
      const MeshDigit &digit = digits[next];
      if (digit.extent < 2 || digit.stride * digit.extent != remaining)
        return false;
      remaining = digit.stride;
    }
    if (remaining != 1)
      return false;
  }
  return next == digits.size();
}

AssignmentSlots assignmentToIR(OpBuilder &builder, Location loc,
                               ValueRange meshAxes,
                               const TermAssignment &assignment) {
  assert(isReadBackMeshDigits(meshAxes, assignment.mesh.digits) &&
         "the mesh digits must be those a kernel's slots read back");
  MLIRContext *context = builder.getContext();
  AssignmentSlots result;
  auto buildSlot = [&](TypedValue<axis::AxisFactorType> factor) {
    result.slots.push_back(axis::viewFactorsAsProduct(factor, builder, loc));
    return (int64_t)result.slots.size() - 1;
  };
  for (const MeshDigit &digit : assignment.mesh.digits)
    buildSlot(builder.create<axis::AxisFactorOp>(loc, meshAxes[digit.axis],
                                                 digit.extent, digit.stride));

  auto shardTensor = [&](const TensorAssignment &tensor) {
    assert(tensor.localOrder ==
               getNaturalLocalOrder(tensor.dims, tensor.layout) &&
           "a kernel reads only the natural local order");
    // The mesh digit holding each place, if any.
    DenseMap<std::pair<int64_t, int64_t>, int64_t> holder;
    for (auto [meshDigit, place] : llvm::enumerate(tensor.layout))
      if (place)
        holder[{place->dimension, place->digit}] = meshDigit;
    SmallVector<DenseI64ArrayAttr> dimensions;
    for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
      SmallVector<int64_t> slots;
      for (auto [digit, extent] : llvm::enumerate(extents)) {
        assert(extent > 1 && "a digit of extent 1 doesn't read back");
        auto held = holder.find({(int64_t)dimension, (int64_t)digit});
        if (held != holder.end()) {
          slots.push_back(held->second);
          continue;
        }
        Value localAxis = builder.create<DeviceLocalAxisOp>(loc, extent);
        slots.push_back(
            buildSlot(axis::viewAxisAsFactor(localAxis, builder, loc)));
      }
      dimensions.push_back(DenseI64ArrayAttr::get(context, slots));
    }
    return IndexedTensorShardingAttr::get(context, dimensions,
                                          DenseI64ArrayAttr::get(context, {}));
  };
  auto shardAll = [&](ArrayRef<TensorAssignment> tensors) {
    SmallVector<IndexedTensorShardingAttr> shardings =
        llvm::map_to_vector(tensors, shardTensor);
    return IndexedTensorShardingPerValueAttr::get(context, shardings);
  };
  result.inputs = shardAll(assignment.inputs);
  result.outputs = shardAll(assignment.outputs);
  return result;
}

//===----------------------------------------------------------------------===//
// Collectives
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<SlotFactors>> resolveBinding(const Binding &binding,
                                                   SlotResolver resolve) {
  SmallVector<SlotFactors> dimensionFactors;
  for (ArrayRef<Value> groups : binding) {
    SlotFactors &factors = dimensionFactors.emplace_back();
    for (Value group : groups) {
      FailureOr<SlotFactors> read = resolve(group);
      if (failed(read))
        return failure();
      llvm::append_range(factors, *read);
    }
  }
  return dimensionFactors;
}

namespace {

// The binding the op producing the collective's operand declares for it.
FailureOr<Binding> getInputBinding(DistributedCollectiveOp collective) {
  Value input = collective.getInputObject();
  auto producer =
      dyn_cast_or_null<PartitioningAnchorOpInterface>(input.getDefiningOp());
  if (!producer)
    return collective.emitError()
           << "the collective's operand isn't produced by an op that declares "
              "its partitioning (a cast, an anchor or a kernel)";
  // The verifier of an anchor op makes its binding resolvable.
  return *producer.getBindingInfoForResult(cast<OpResult>(input));
}

// The bindings declared by the consumers of the collective's result, through
// its one Await.
FailureOr<SmallVector<Binding>>
getOutputBindings(DistributedCollectiveOp collective) {
  Value handle = collective.getAsyncHandle();
  auto await = handle.hasOneUse()
                   ? dyn_cast<DistributedAwait>(*handle.user_begin())
                   : DistributedAwait();
  if (!await)
    return collective.emitError()
           << "the collective's handle must have exactly one use, an Await";
  SmallVector<Binding> bindings;
  for (OpOperand &use : await.getValue().getUses()) {
    auto consumer = dyn_cast<PartitioningAnchorOpInterface>(use.getOwner());
    if (!consumer)
      return collective.emitError()
             << "a consumer of the collective's result doesn't declare its "
                "partitioning (a cast, an anchor or a kernel)";
    bindings.push_back(*consumer.getBindingInfoForOperand(use));
  }
  if (bindings.empty())
    return collective.emitError() << "the collective's result is unused";
  return bindings;
}

// Whether any factor of a binding's dimensions is a replication factor.
bool hasReplication(ArrayRef<SlotFactors> dimensionFactors) {
  return llvm::any_of(dimensionFactors, [](const SlotFactors &factors) {
    return llvm::any_of(factors, [](const SlotFactor &factor) {
      return factor.kind == Kind::Replication;
    });
  });
}

// Whether `cast` keeps its input's type. A cast's result type is its input's
// with each dimension divided by its factors' extents, so a cast whose factors
// all have extent 1 is an identity.
template <typename CastOp> bool isIdentityCast(CastOp cast) {
  return cast.getInput().getType() == cast.getOutput().getType();
}

// The value that holds the data of `value` before ops that only restate its
// layout: anchors and identity casts.
Value lookThroughLayoutOnlyOps(Value value) {
  while (Operation *definition = value.getDefiningOp()) {
    if (auto anchor = dyn_cast<AnchorPartitioningOp>(definition))
      value = anchor.getInput();
    else if (auto toLocal =
                 dyn_cast<DistributedCastGlobalToLocalOp>(definition);
             toLocal && isIdentityCast(toLocal))
      value = toLocal.getInput();
    else if (auto toGlobal =
                 dyn_cast<DistributedCastLocalToGlobalOp>(definition);
             toGlobal && isIdentityCast(toGlobal))
      value = toGlobal.getInput();
    else
      break;
  }
  return value;
}

} // namespace

namespace {

// `dimensionFactors` with each run of adjacent device-local factors (extent 1
// ones dropped) merged into one, so that spelling a local digit as one factor
// or as several gives the same digits.
SmallVector<SlotFactors>
mergeAdjacentDeviceLocal(ArrayRef<SlotFactors> dimensionFactors) {
  SmallVector<SlotFactors> merged;
  for (const SlotFactors &factors : dimensionFactors) {
    SlotFactors &result = merged.emplace_back();
    for (const SlotFactor &factor : factors) {
      if (factor.extent == 1)
        continue;
      if (factor.kind == Kind::DeviceLocal && !result.empty() &&
          result.back().kind == Kind::DeviceLocal)
        result.back().extent *= factor.extent;
      else
        result.push_back(factor);
    }
  }
  return merged;
}

} // namespace

FailureOr<bool> haveSameLayout(Operation *at, ArrayRef<SlotFactors> lhs,
                               ArrayRef<SlotFactors> rhs,
                               RankedTensorType type) {
  SmallVector<SlotFactor> physical;
  appendPhysical(lhs, physical);
  appendPhysical(rhs, physical);
  FailureOr<MeshBasis> basis = buildMesh(at, physical);
  if (failed(basis))
    return failure();
  return sameTensorAssignment(
      layoutTensor(*basis, mergeAdjacentDeviceLocal(
                               withRemainders(lhs, type.getShape()))),
      layoutTensor(*basis, mergeAdjacentDeviceLocal(
                               withRemainders(rhs, type.getShape()))));
}

FailureOr<std::pair<Binding, Binding>>
getCollectiveBindings(DistributedCollectiveOp collective) {
  FailureOr<Binding> input = getInputBinding(collective);
  if (failed(input))
    return failure();
  FailureOr<SmallVector<Binding>> outputs = getOutputBindings(collective);
  if (failed(outputs))
    return failure();
  return std::make_pair(std::move(*input), std::move(outputs->front()));
}

FailureOr<CollectiveLayouts> collectiveLayouts(DistributedCollectiveOp op,
                                               SlotResolver resolve,
                                               PhysicalMeshOp programMesh) {
  FailureOr<Binding> inputBinding = getInputBinding(op);
  if (failed(inputBinding))
    return failure();
  FailureOr<SmallVector<Binding>> outputBindings = getOutputBindings(op);
  if (failed(outputBindings))
    return failure();

  FailureOr<SmallVector<SlotFactors>> inputFactors =
      resolveBinding(*inputBinding, resolve);
  if (failed(inputFactors))
    return failure();
  SmallVector<SmallVector<SlotFactors>> outputFactors;
  for (const Binding &binding : *outputBindings) {
    FailureOr<SmallVector<SlotFactors>> factors =
        resolveBinding(binding, resolve);
    if (failed(factors))
      return failure();
    outputFactors.push_back(std::move(*factors));
  }
  // A dimension's remainder is its local extent, which the collective has
  // already divided by its partitioning factors. A replication factor is not a
  // partitioning factor, so the layouts below assume none appears on a cast or
  // anchor; materialization never puts one there.
  assert(!hasReplication(*inputFactors) &&
         llvm::none_of(outputFactors, hasReplication) &&
         "anchors of a collective carry no replication factor");

  // A device-local factor of a reduction group was already reduced by the
  // kernel producing the operand, so the collective records no digit for it.
  // Only the physical factors are kept. Anchors and identity casts only
  // restate the layout, so the producer is found through them. Any other
  // producer, including a cast that changes the type, has reduced nothing, so
  // a device-local reduction factor behind one is an error.
  Value produced = lookThroughLayoutOnlyOps(op.getInputObject());
  bool producedByKernel =
      isa_and_nonnull<DistributedKernelOp>(produced.getDefiningOp());
  SlotFactors reduced;
  for (Value group : op.getReductionGroups()) {
    FailureOr<SlotFactors> factors = resolve(group);
    if (failed(factors))
      return failure();
    for (const SlotFactor &factor : *factors) {
      if (factor.extent > 1 && factor.kind == Kind::Replication)
        return op.emitError() << "a reduction over a replication factor has "
                                 "no mesh digit to record";
      if (factor.extent > 1 && factor.kind == Kind::DeviceLocal &&
          !producedByKernel)
        return op.emitError()
               << "a reduction over a device-local factor must follow the "
                  "kernel that reduced it locally; this operand doesn't "
                  "come from a kernel";
      if (factor.kind == Kind::Physical)
        reduced.push_back(factor);
    }
  }

  SmallVector<SlotFactor> physical;
  appendPhysical(*inputFactors, physical);
  for (ArrayRef<SlotFactors> factors : outputFactors)
    appendPhysical(factors, physical);
  appendPhysical(reduced, physical);
  FailureOr<MeshBasis> basis = buildMesh(op, physical, programMesh);
  if (failed(basis))
    return failure();

  // The collective works on local tensors, whose extents are the dimensions'
  // remainders.
  auto inputType = cast<RankedTensorType>(op.getInputObject().getType());
  auto outputType = cast<RankedTensorType>(op.getOutputType());
  CollectiveLayouts layouts;
  layouts.input =
      layoutTensor(*basis, withRemainders(*inputFactors, inputType.getShape()));
  // Consumers may spell the same layout with different factors, so they are
  // compared as layouts.
  for (auto [index, factors] : llvm::enumerate(outputFactors)) {
    TensorAssignment output =
        layoutTensor(*basis, withRemainders(factors, outputType.getShape()));
    if (index > 0 && !sameTensorAssignment(layouts.output, output))
      return op.emitError() << "the consumers of the collective's result "
                               "declare different partitionings";
    layouts.output = std::move(output);
  }
  for (const SlotFactor &factor : reduced)
    if (factor.extent > 1)
      llvm::append_range(layouts.reducedDigits, getMeshDigits(*basis, factor));
  llvm::sort(layouts.reducedDigits);
  layouts.reducedDigits.erase(llvm::unique(layouts.reducedDigits),
                              layouts.reducedDigits.end());
  layouts.mesh = std::move(basis->mesh);
  // The input holds partial sums over a reduced digit, so a layout that also
  // holds it as a partitioning factor is inconsistent.
  for (size_t digit : layouts.reducedDigits)
    if (layouts.input.layout[digit])
      return op.emitError() << "the collective reduces over a mesh digit that "
                               "its input is partitioned by";
  return layouts;
}

} // namespace mlir::enzyme::distributed
