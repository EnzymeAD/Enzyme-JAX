#include "src/enzyme_ad/jax/Passes/Distributed/AtomKeys.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"

#include "llvm/ADT/DenseMap.h"

#include <algorithm>

namespace mlir::enzyme::distributed::lns {

std::optional<KeyReduction> parseKeyReduction(StringRef text) {
  if (text == "on")
    return KeyReduction::On;
  if (text == "off")
    return KeyReduction::Off;
  if (text == "check")
    return KeyReduction::Check;
  return std::nullopt;
}

namespace {

bool reduces(KeyReduction reduction) { return reduction != KeyReduction::Off; }

// An integer identifying `type`, which is interned in its context.
int64_t identityOf(Type type) {
  return static_cast<int64_t>(
      reinterpret_cast<intptr_t>(type.getAsOpaquePointer()));
}

// The mesh digits of `termMesh` that `included` keeps, arranged for
// canonical ordering: groups in a fixed order, each a list of axes, each a
// list of mesh digits. Axes of one group may be permuted, and digits of one
// switch axis, as the options allow.
struct DigitGroups {
  // Per group, its tag in the key (a link class, or a physical axis when
  // equal-link axes are kept apart) and its axes.
  SmallVector<int64_t> tags;
  SmallVector<SmallVector<size_t>> groupAxes;
  // Per physical axis, its included mesh digits in mesh-digit order.
  SmallVector<SmallVector<size_t>> axisDigits;
  // Per physical axis, empty on a switch axis; on a ring or line axis, the
  // strides of its included digits in mesh-digit order, which stays their
  // order in the key.
  SmallVector<SmallVector<int64_t>> axisStrides;
};

DigitGroups groupDigits(const TermMesh &termMesh,
                        const LinkClasses &linkClasses,
                        const AtomKeyOptions &options,
                        function_ref<bool(size_t)> included) {
  size_t numAxes = linkClasses.classOf.size();
  DigitGroups groups;
  groups.axisDigits.resize(numAxes);
  groups.axisStrides.resize(numAxes);
  for (auto [meshDigit, digit] : llvm::enumerate(termMesh.digits)) {
    if (!included(meshDigit))
      continue;
    groups.axisDigits[digit.axis].push_back(meshDigit);
    if (!linkClasses.isSwitch[digit.axis])
      groups.axisStrides[digit.axis].push_back(digit.stride);
  }
  bool mergeAxes = reduces(options.linkClass);
  for (size_t axis = 0; axis < numAxes; ++axis) {
    if (groups.axisDigits[axis].empty())
      continue;
    int64_t tag = mergeAxes ? linkClasses.classOf[axis] : axis;
    auto *found = llvm::find(groups.tags, tag);
    if (found == groups.tags.end()) {
      groups.tags.push_back(tag);
      groups.groupAxes.emplace_back();
      found = std::prev(groups.tags.end());
    }
    groups.groupAxes[found - groups.tags.begin()].push_back(axis);
  }
  return groups;
}

// Above this many orders, a key takes the mesh's own order rather than the
// least: still sound, as every order encodes the same atom, but not
// canonical. A 64-device mesh has six prime digits, at most 6! = 720 orders.
constexpr size_t kMaxCanonicalOrders = 5040;

// The least encoding over every order of `groups`' digits that the options
// allow, with that order: the groups in order, each group's axes in some
// order, each switch axis's digits in some order. An order's encoding is its
// shape (per group its tag, then per axis its digit count and its digits'
// strides on a ring or line axis) and then the records `encode` appends, so
// which digits share an axis is part of the key even where axes of one group
// hold different numbers of included digits.
std::pair<std::vector<int64_t>, SmallVector<size_t>> leastEncoding(
    DigitGroups groups, const AtomKeyOptions &options,
    function_ref<void(ArrayRef<size_t>, std::vector<int64_t> &)> encode) {
  // The lists whose permutations the options allow, as one odometer.
  SmallVector<SmallVector<size_t> *> permuted;
  size_t orders = 1;
  auto factorial = [](size_t n) {
    size_t result = 1;
    for (size_t k = 2; k <= n; ++k)
      result *= k;
    return result;
  };
  if (reduces(options.linkClass))
    for (SmallVector<size_t> &axes : groups.groupAxes) {
      permuted.push_back(&axes);
      orders *= factorial(axes.size());
    }
  if (reduces(options.sameAxis))
    for (auto [digits, strides] :
         llvm::zip_equal(groups.axisDigits, groups.axisStrides)) {
      if (!strides.empty())
        continue;
      permuted.push_back(&digits);
      orders *= factorial(digits.size());
    }
  if (orders > kMaxCanonicalOrders)
    permuted.clear();

  std::optional<std::vector<int64_t>> least;
  SmallVector<size_t> leastOrder;
  SmallVector<size_t> order;
  std::vector<int64_t> encoded;
  // Each permuted list starts sorted, the first permutation, and
  // next_permutation leaves a list sorted again when it wraps.
  for (SmallVector<size_t> *list : permuted)
    llvm::sort(*list);
  while (true) {
    order.clear();
    for (ArrayRef<size_t> axes : groups.groupAxes)
      for (size_t axis : axes)
        llvm::append_range(order, groups.axisDigits[axis]);
    encoded.clear();
    encoded.push_back(groups.tags.size());
    for (auto [tag, axes] : llvm::zip_equal(groups.tags, groups.groupAxes)) {
      encoded.push_back(tag);
      encoded.push_back(axes.size());
      for (size_t axis : axes) {
        encoded.push_back(groups.axisDigits[axis].size());
        llvm::append_range(encoded, groups.axisStrides[axis]);
      }
    }
    encode(order, encoded);
    if (!least || encoded < *least) {
      least = encoded;
      leastOrder = order;
    }
    size_t list = 0;
    while (
        list < permuted.size() &&
        !std::next_permutation(permuted[list]->begin(), permuted[list]->end()))
      ++list;
    if (list == permuted.size())
      break;
  }
  return {std::move(*least), std::move(leastOrder)};
}

// `tensor`'s dims, each after its digit count, after their count.
void appendDims(std::vector<int64_t> &form, const TensorAssignment &tensor) {
  form.push_back(tensor.dims.size());
  for (ArrayRef<int64_t> digits : tensor.dims) {
    form.push_back(digits.size());
    llvm::append_range(form, digits);
  }
}

// `tensor`'s local order in full: per local dimension, its digit count, then
// each digit's place.
void appendLocalOrder(std::vector<int64_t> &form,
                      const TensorAssignment &tensor) {
  for (ArrayRef<DigitPlace> places : tensor.localOrder) {
    form.push_back(places.size());
    for (DigitPlace place : places)
      llvm::append_range(form, ArrayRef<int64_t>{place.dimension, place.digit});
  }
}

// Appends `kernelView`, the view of one side of a unit term's kernel, as the
// places its digits have in `termView`, the term's own view of that side:
// 0 when the two agree, else 1, then per dimension its digit count and each
// digit's place.
void appendKernelView(std::vector<int64_t> &form, const PlanView &termView,
                      const PlanView &kernelView) {
  if (kernelView == termView) {
    form.push_back(0);
    return;
  }
  DenseMap<size_t, DigitPlace> placeOf;
  for (auto [dimension, digits] : llvm::enumerate(termView))
    for (auto [index, digit] : llvm::enumerate(digits))
      placeOf[digit] = DigitPlace{static_cast<int64_t>(dimension),
                                  static_cast<int64_t>(index)};
  form.push_back(1);
  form.push_back(kernelView.size());
  for (ArrayRef<size_t> digits : kernelView) {
    form.push_back(digits.size());
    for (size_t digit : digits) {
      assert(placeOf.count(digit) &&
             "two views of one tensor list the same digits");
      DigitPlace place = placeOf.lookup(digit);
      llvm::append_range(form, ArrayRef<int64_t>{place.dimension, place.digit});
    }
  }
}

} // namespace

LinkClasses linkClassesOf(const MeshCostParams &params, const TermMesh &mesh) {
  SmallVector<SmallVector<int64_t>> digitExtents(params.numAxes());
  for (const MeshDigit &digit : mesh.digits)
    digitExtents[digit.axis].push_back(digit.extent);
  LinkClasses classes;
  for (size_t axis = 0; axis < params.numAxes(); ++axis) {
    classes.isSwitch.push_back(params.topology[axis] == AxisTopology::Switch);
    classes.classOf.push_back(axis);
    for (size_t first = 0; first < axis; ++first) {
      if (params.topology[first] == params.topology[axis] &&
          params.bandwidth[first] == params.bandwidth[axis] &&
          params.roundLatency[first] == params.roundLatency[axis] &&
          digitExtents[first] == digitExtents[axis]) {
        classes.classOf[axis] = first;
        break;
      }
    }
  }
  return classes;
}

SmallVector<SmallVector<DigitOnAxes>>
digitAxesOf(OperatorAxesAttr roles, bool isOutput, int64_t position,
            const TensorAssignment &tensor) {
  ArrayRef<sdy::DimMappingAttr> mapped =
      roles.getMappings(isOutput)[position].getDimMappings();
  SmallVector<SmallVector<DigitOnAxes>> dimensions;
  for (auto [dimension, digits] : llvm::enumerate(tensor.dims)) {
    auto &digitsOfDimension = dimensions.emplace_back();
    if (dimension >= mapped.size()) {
      digitsOfDimension.assign(digits.size(),
                               DigitOnAxes{/*inBatchDimension=*/true, {}, {}});
      continue;
    }
    ArrayRef<int64_t> axes = mapped[dimension].getFactorIndices();
    SmallVector<uint64_t> axisExtents =
        llvm::map_to_vector(axes, [&](int64_t axis) -> uint64_t {
          return roles.getAxisExtent(axis);
        });
    SmallVector<uint64_t> axisStrides = axis::digitStrides(axisExtents);
    SmallVector<uint64_t> digitExtents(digits.begin(), digits.end());
    SmallVector<uint64_t> digitStrides = axis::digitStrides(digitExtents);
    for (size_t digit = 0; digit < digits.size(); ++digit) {
      uint64_t low = digitStrides[digit];
      uint64_t high = low * digitExtents[digit];
      DigitOnAxes &onAxes = digitsOfDimension.emplace_back();
      for (size_t index = 0; index < axes.size(); ++index) {
        uint64_t axisLow = axisStrides[index];
        uint64_t axisHigh = axisLow * axisExtents[index];
        if (low >= axisHigh || axisLow >= high)
          continue;
        onAxes.axes.push_back(axes[index]);
        if (low >= axisLow && high <= axisHigh && low % axisLow == 0)
          onAxes.strideInAxis = low / axisLow;
      }
      if (onAxes.axes.size() != 1)
        onAxes.strideInAxis.reset();
    }
  }
  return dimensions;
}

TermDigitRoles termDigitRoles(OperatorAxesAttr roles,
                              ArrayRef<AxisShardingType> shardingTypes,
                              ArrayRef<int64_t> batchAxes,
                              const TermAssignment &assignment) {
  auto communicates = [&](int64_t axis) {
    AxisShardingType::Kind kind = shardingTypes[axis].kind;
    return kind == AxisShardingType::Kind::Reduce ||
           kind == AxisShardingType::Kind::Communicate;
  };
  TermDigitRoles digitRoles;
  for (bool isOutput : {false, true}) {
    ArrayRef<TensorAssignment> tensors =
        isOutput ? assignment.outputs : assignment.inputs;
    for (auto [position, tensor] : llvm::enumerate(tensors)) {
      auto &dimensions = digitRoles.emplace_back();
      for (ArrayRef<DigitOnAxes> digits :
           digitAxesOf(roles, isOutput, position, tensor)) {
        auto &digitRolesOfDimension = dimensions.emplace_back();
        for (const DigitOnAxes &digit : digits) {
          bool allBatch = llvm::all_of(digit.axes, [&](int64_t axis) {
            return llvm::is_contained(batchAxes, axis);
          });
          digitRolesOfDimension.push_back(
              digit.inBatchDimension ? DigitRole::Batch
              : llvm::any_of(digit.axes, communicates)
                  ? DigitRole::CommunicatingRole
              : !digit.axes.empty() && allBatch ? DigitRole::Batch
                                                : DigitRole::Role);
        }
      }
    }
  }
  return digitRoles;
}

TermDigitRoles termDigitRolesOf(const GrammarKindEntry &entry,
                                GrammarTermOp term,
                                const TermAssignment &assignment) {
  OperatorAxesAttr roles = term.getRoles();
  DictionaryAttr params = term.getParamsAttr();
  SmallVector<int64_t> batchAxes;
  if (entry.peelBatch)
    batchAxes = entry.peelBatch(roles, params).batchAxes;
  return termDigitRoles(roles, shardingTypesOf(entry, roles, params), batchAxes,
                        assignment);
}

AtomKey termAtomKey(KeyId key, const TermDigitRoles &digitRoles,
                    const TermAssignment &assignment,
                    const LinkClasses &linkClasses,
                    const AtomKeyOptions &options, const UnitTerm *unitTerm) {
  SmallVector<const TensorAssignment *> tensors;
  for (const TensorAssignment &tensor : llvm::concat<const TensorAssignment>(
           assignment.inputs, assignment.outputs))
    tensors.push_back(&tensor);
  assert(tensors.size() == digitRoles.size() &&
         "the digit roles are the assignment's");

  AtomKey atomKey;
  std::vector<int64_t> &form = atomKey.form;
  form.push_back(key);
  // Per tensor position, whether the kernel's view of it differs from the
  // term's.
  SmallVector<bool, 2> hasGlue(tensors.size(), false);
  form.push_back(unitTerm != nullptr);
  if (unitTerm) {
    assert(tensors.size() == unitTerm->views.size() &&
           "a unit term has a view per tensor position");
    for (auto [position, view] : llvm::enumerate(unitTerm->views)) {
      const PlanView &kernelView = unitTerm->kernelView(position);
      appendKernelView(form, view, kernelView);
      hasGlue[position] = kernelView != view;
    }
  }
  form.push_back(tensors.size());
  for (const TensorAssignment *tensor : tensors) {
    appendDims(form, *tensor);
    form.push_back(tensor->localOrder.size());
    for (ArrayRef<DigitPlace> places : tensor->localOrder) {
      int64_t extent = 1;
      for (DigitPlace place : places)
        extent *= getDigitExtent(*tensor, place);
      form.push_back(extent);
    }
    // A natural local order is a function of the held places; any other is
    // kept whole, at the cost of naming which batch digits are local.
    bool natural = tensor->localOrder ==
                   getNaturalLocalOrder(tensor->dims, tensor->layout);
    form.push_back(natural);
    if (natural)
      continue;
    appendLocalOrder(form, *tensor);
  }

  // Holders are labelled by first appearance among the held digits the key
  // lists, so the key records which digits share a mesh digit but not which
  // mesh digit it is.
  // Communicating digits' holders are also listed in `communicating`, whose
  // canonical order below says which share a physical axis and which link
  // class each is on.
  SmallVector<size_t> labelled;
  auto labelOf = [&](size_t meshDigit) -> int64_t {
    auto *found = llvm::find(labelled, meshDigit);
    if (found == labelled.end()) {
      labelled.push_back(meshDigit);
      found = std::prev(labelled.end());
    }
    return found - labelled.begin();
  };
  SmallVector<size_t> communicating;
  for (auto [position, tensor] : llvm::enumerate(tensors)) {
    // Per place of the tensor, its holder, in (dimension, digit) order.
    SmallVector<SmallVector<std::optional<size_t>>> holders;
    for (ArrayRef<int64_t> digits : tensor->dims)
      holders.emplace_back(digits.size());
    for (auto [meshDigit, place] : llvm::enumerate(tensor->layout))
      if (place)
        holders[place->dimension][place->digit] = meshDigit;
    for (auto [dimension, digits] : llvm::enumerate(holders)) {
      for (auto [digit, holder] : llvm::enumerate(digits)) {
        if (!holder)
          continue;
        DigitRole role = digitRoles[position][dimension][digit];
        bool isBatch = role == DigitRole::Batch;
        bool namesHolder = isBatch && !reduces(options.batchLabels);
        if (isBatch && !namesHolder && !hasGlue[position])
          continue;
        int64_t extent = tensor->dims[dimension][digit];
        llvm::append_range(form,
                           ArrayRef<int64_t>{static_cast<int64_t>(position),
                                             static_cast<int64_t>(dimension),
                                             static_cast<int64_t>(digit),
                                             extent, labelOf(*holder)});
        if (!reduces(options.sameAxis) || namesHolder) {
          form.push_back(*holder);
        } else if (role == DigitRole::CommunicatingRole) {
          form.push_back(-2);
          communicating.push_back(*holder);
        } else {
          form.push_back(-1);
        }
      }
    }
  }
  if (communicating.empty())
    return atomKey;
  // Each communicating digit's holder as its index in a canonical order of
  // the holders: the same collective grouping on any digits of one switch
  // axis, or any axes of one link class, gives the same indices.
  DigitGroups groups =
      groupDigits(assignment.mesh, linkClasses, options, [&](size_t meshDigit) {
        return llvm::is_contained(communicating, meshDigit);
      });
  auto encode = [&](ArrayRef<size_t> order, std::vector<int64_t> &records) {
    for (size_t holder : communicating)
      records.push_back(llvm::find(order, holder) - order.begin());
  };
  llvm::append_range(form, leastEncoding(groups, options, encode).first);
  return atomKey;
}

bool hasRelayoutAtomKey(const TensorAssignment &from,
                        const TensorAssignment &to) {
  return from.dims == to.dims;
}

std::vector<int64_t> exactRelayoutKey(const TensorAssignment &from,
                                      const TensorAssignment &to,
                                      const TermMesh &termMesh,
                                      Type elementType) {
  std::vector<int64_t> form{identityOf(elementType)};
  form.push_back(termMesh.digits.size());
  for (const MeshDigit &digit : termMesh.digits)
    llvm::append_range(form, ArrayRef<int64_t>{static_cast<int64_t>(digit.axis),
                                               digit.stride, digit.extent});
  // An unheld mesh digit is -1, which no dimension index is.
  for (const TensorAssignment *tensor : {&from, &to}) {
    appendDims(form, *tensor);
    for (const std::optional<DigitPlace> &place : tensor->layout) {
      if (!place) {
        form.push_back(-1);
        continue;
      }
      llvm::append_range(form,
                         ArrayRef<int64_t>{place->dimension, place->digit});
    }
    form.push_back(tensor->localOrder.size());
    appendLocalOrder(form, *tensor);
  }
  return form;
}

AtomKey relayoutAtomKey(const TensorAssignment &from,
                        const TensorAssignment &to, const TermMesh &termMesh,
                        Type elementType, const LinkClasses &linkClasses,
                        const AtomKeyOptions &options) {
  assert(hasRelayoutAtomKey(from, to) &&
         "a relayout key's tensors have one factoring on both sides");
  bool labels = reduces(options.batchLabels);
  // Per mesh digit, whether its status is free; a slice is not (see the
  // header).
  SmallVector<bool> free;
  for (auto [fromPlace, toPlace] : llvm::zip_equal(from.layout, to.layout))
    free.push_back(labels && fromPlace == toPlace);

  // Per order, each status in turn: free (then whether it holds a digit), or
  // each side's digit (its label, or its place under Off, then its extent) or
  // nothing.
  auto encode = [&](ArrayRef<size_t> order, std::vector<int64_t> &records) {
    SmallVector<std::pair<int64_t, int64_t>> named;
    auto appendSide = [&](const TensorAssignment &tensor,
                          std::optional<DigitPlace> place) {
      if (!place) {
        records.push_back(-1);
        return;
      }
      if (labels) {
        std::pair<int64_t, int64_t> name{place->dimension, place->digit};
        auto *found = llvm::find(named, name);
        if (found == named.end()) {
          named.push_back(name);
          found = std::prev(named.end());
        }
        records.push_back(found - named.begin());
      } else {
        records.push_back(place->dimension);
        records.push_back(place->digit);
      }
      records.push_back(getDigitExtent(tensor, *place));
    };
    for (size_t meshDigit : order) {
      records.push_back(termMesh.digits[meshDigit].extent);
      records.push_back(!free[meshDigit]);
      if (free[meshDigit]) {
        records.push_back(from.layout[meshDigit].has_value());
        continue;
      }
      appendSide(from, from.layout[meshDigit]);
      appendSide(to, to.layout[meshDigit]);
    }
  };
  DigitGroups groups =
      groupDigits(termMesh, linkClasses, options, [](size_t) { return true; });
  AtomKey key;
  key.form.push_back(identityOf(elementType));
  for (const TensorAssignment *tensor : {&from, &to})
    key.form.push_back(tensor->localOrder ==
                       getNaturalLocalOrder(tensor->dims, tensor->layout));
  llvm::append_range(key.form, leastEncoding(groups, options, encode).first);
  key.size = getLocalType(from, elementType).getNumElements() *
             elementBytesOf(elementType);
  if (!reduces(options.payloadParameter))
    key.form.push_back(key.size);
  return key;
}

MaskKey maskKey(StringRef operatorShape, const TermMesh &termMesh,
                ArrayRef<MaskDigitCell> cells, const LinkClasses &linkClasses,
                const AtomKeyOptions &options) {
  // Per mesh digit, its mask cell, by index.
  llvm::DenseMap<size_t, size_t> cellOf;
  for (auto [index, cell] : llvm::enumerate(cells))
    cellOf[cell.meshDigit] = index;

  auto encode = [&](ArrayRef<size_t> order, std::vector<int64_t> &records) {
    for (size_t meshDigit : order) {
      records.push_back(termMesh.digits[meshDigit].extent);
      if (auto cell = cellOf.find(meshDigit); cell != cellOf.end()) {
        const MaskDigitCell &mask = cells[cell->second];
        llvm::append_range(records,
                           ArrayRef<int64_t>{1, mask.input.value_or(-1),
                                             mask.output.value_or(-1)});
      } else {
        records.push_back(0);
      }
    }
  };
  DigitGroups groups =
      groupDigits(termMesh, linkClasses, options, [&](size_t meshDigit) {
        return termMesh.digits[meshDigit].extent >= 2;
      });
  auto [form, order] = leastEncoding(groups, options, encode);
  MaskKey key;
  key.operatorShape = operatorShape.str();
  key.cells = std::move(form);
  for (size_t meshDigit : order)
    if (auto cell = cellOf.find(meshDigit); cell != cellOf.end())
      key.slotOf.push_back(cell->second);
  assert(key.slotOf.size() == cells.size() &&
         "every mask digit has extent 2 or more");
  return key;
}

} // namespace mlir::enzyme::distributed::lns
