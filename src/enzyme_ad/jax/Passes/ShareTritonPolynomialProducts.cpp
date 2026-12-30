//===- ShareTritonPolynomialProducts.cpp - Factor projections before AD
//----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <array>
#include <map>
#include <optional>
#include <set>
#include <tuple>

using namespace mlir;
namespace {
namespace tt = mlir::triton;

// Projecting one monomial m onto several outputs with coefficients c_i
// gives m a single incoming cotangent sum_i(c_i * dy_i). If the c_i are
// buried inside different factorizations, reverse AD instead differentiates
// the same product many times. Expose the shared product in the primal
// copy used by AD. The ordinary product rule handles the entire pullback.
using Monomial = SmallVector<unsigned, 4>;
struct Term {
  Monomial factors;
  Value scale;
  bool negative = false;
  // A node number for a shared pair, or zero for a single monomial.
  unsigned combined = 0;
  bool consumed = false;
};
using Polynomial = SmallVector<Term, 1>;

struct Projection {
  // This is a bounded matcher, not a general expansion of a polynomial
  // circuit. In particular, never distribute two sums across one another.
  static constexpr unsigned maxTerms = 512;
  static constexpr unsigned maxDegree = 16;
  unsigned visits = 0;
  Operation *insert;
  SmallVector<Value> values;
  DenseMap<Value, unsigned> inputs;
  DenseSet<Operation *> multiplications;
  std::map<Monomial, unsigned> indices;
  struct Node {
    enum Kind { Mul, Add, Sub };
    unsigned lhs, rhs;
    Kind kind;
  };
  SmallVector<Node> nodes;

  explicit Projection(Operation *firstUse) : insert(firstUse) {
    for (Operation &op : *insert->getBlock()) {
      if (&op == insert)
        break;
      auto load = dyn_cast<tt::LoadOp>(op);
      if (auto ext = dyn_cast<arith::ExtFOp>(op))
        load = ext.getIn().getDefiningOp<tt::LoadOp>();
      if (load && !load.getIsVolatile()) {
        inputs.try_emplace(op.getResult(0), values.size());
        values.push_back(op.getResult(0));
      }
    }
  }

  std::optional<Polynomial> collect(Value v, unsigned depth = 0) {
    if (depth > 64 || ++visits > 8192)
      return std::nullopt;
    auto it = inputs.find(v);
    if (it != inputs.end())
      return Polynomial{{{it->second}, {}}};
    auto *op = v.getDefiningOp();
    if (!op)
      return std::nullopt;
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto splat = dyn_cast<SplatElementsAttr>(c.getValue());
      if (!splat || !splat.getSplatValue<APFloat>().isNormal() ||
          !op->isBeforeInBlock(insert))
        return std::nullopt;
      return Polynomial{{{}, v}};
    }
    if (!isa<arith::AddFOp, arith::SubFOp, arith::NegFOp, arith::MulFOp>(op))
      return std::nullopt;
    auto lhs = collect(op->getOperand(0), depth + 1);
    if (!lhs)
      return std::nullopt;
    if (isa<arith::NegFOp>(op)) {
      for (Term &term : *lhs)
        term.negative = !term.negative;
      return lhs;
    }
    auto rhs = collect(op->getOperand(1), depth + 1);
    if (!rhs)
      return std::nullopt;
    if (!isa<arith::MulFOp>(op)) {
      if (lhs->size() + rhs->size() > maxTerms)
        return std::nullopt;
      for (Term &term : *rhs) {
        term.negative ^= isa<arith::SubFOp>(op);
        lhs->push_back(std::move(term));
      }
      return lhs;
    }
    multiplications.insert(op);
    if (rhs->size() != 1)
      std::swap(lhs, rhs);
    if (rhs->size() != 1)
      return std::nullopt;
    const Term &factor = rhs->front();
    for (Term &term : *lhs) {
      // Keep the original literal. Do not fold or round coefficients.
      if ((term.scale && factor.scale) ||
          term.factors.size() + factor.factors.size() > maxDegree)
        return std::nullopt;
      if (factor.scale)
        term.scale = factor.scale;
      term.negative ^= factor.negative;
      llvm::append_range(term.factors, factor.factors);
    }
    return lhs;
  }

  using Split = std::pair<Monomial, Monomial>;
  using Splits = std::map<Monomial, Split>;

  unsigned plan(const Monomial &factors, const Splits *splits = nullptr) {
    if (factors.size() == 1)
      return factors.front();
    auto [it, fresh] = indices.try_emplace(factors, 0);
    if (fresh) {
      Split halves;
      if (splits) {
        auto chosen = splits->find(factors);
        assert(chosen != splits->end() && "missing subproduct");
        halves = chosen->second;
      } else {
        // The initial plan alternates sorted factors to expose squares.
        // For instance, x*x*y*y becomes (x*y)*(x*y) with a single x*y.
        for (auto [i, factor] : llvm::enumerate(factors))
          (i % 2 ? halves.second : halves.first).push_back(factor);
      }
      unsigned left = plan(halves.first, splits);
      unsigned right = plan(halves.second, splits);
      it->second = values.size() + nodes.size();
      nodes.push_back({left, right, Node::Mul});
    }
    return it->second;
  }

  using Choices = SmallVector<Split, 4>;

  // Consider at most d balanced splits of a degree-d monomial, keeping
  // the depth of the initial plan. Take a cyclic window of d/2 factors
  // and its complement, preserving sorted order within each half.
  static Choices balancedSplits(const Monomial &factors) {
    Choices choices;
    unsigned d = factors.size();
    for (unsigned i = 0; i < d; ++i) {
      Split p;
      for (auto [j, factor] : llvm::enumerate(factors)) {
        bool left = (i + j) % d < d / 2;
        (left ? p.first : p.second).push_back(factor);
      }
      if (p.second < p.first)
        std::swap(p.first, p.second);
      if (!llvm::is_contained(choices, p))
        choices.push_back(std::move(p));
    }
    return choices;
  }

  // If other outputs require x^4 and y^4, build x*x*y*y from x*x and
  // y*y. This saves the product x*y and both of its reverse multiplies.
  // Work down from the outputs so we know which powers must be built.
  void shareSubproducts(ArrayRef<Polynomial> columns, unsigned scales) {
    std::array<std::set<Monomial>, maxDegree + 1> needed;
    for (auto &column : columns)
      for (auto &term : column)
        needed[term.factors.size()].insert(term.factors);
    Splits splits;
    for (unsigned d = maxDegree; d > 1; --d) {
      std::map<Monomial, Choices> products;
      std::map<Monomial, SmallVector<Choices *, 4>> users;
      for (const auto &factors : needed[d]) {
        auto &choices = products[factors];
        choices = balancedSplits(factors);
        for (auto &[a, b] : choices) {
          users[a].push_back(&choices);
          if (a != b)
            users[b].push_back(&choices);
        }
      }
      // Having fixed a product and one of its halves, there is only
      // one possible complement. Hence a removable half eliminates at
      // most one choice per product. Drop rare halves first.
      SmallVector<decltype(users)::value_type *> order;
      for (auto &entry : users)
        if (entry.first.size() > 1 &&
            !needed[entry.first.size()].count(entry.first))
          order.push_back(&entry);
      llvm::stable_sort(order, [](auto *a, auto *b) {
        return a->second.size() < b->second.size();
      });
      for (auto *entry : order) {
        auto &[half, lists] = *entry;
        auto uses = [&](const Split &p) {
          return half == p.first || half == p.second;
        };
        if (llvm::any_of(lists, [&](Choices *choices) {
              return choices->size() == 1 && uses(choices->front());
            }))
          continue;
        for (Choices *choices : lists)
          llvm::erase_if(*choices, uses);
      }
      for (auto &[factors, choices] : products) {
        // Prefer squares, breaking ties by the sorted factor numbers.
        auto best = llvm::min_element(choices, [](auto &a, auto &b) {
          if ((a.first == a.second) != (b.first == b.second))
            return a.first == a.second;
          return a < b;
        });
        needed[best->first.size()].insert(best->first);
        needed[best->second.size()].insert(best->second);
        splits.emplace(factors, std::move(*best));
      }
    }
    // Each plan has one entry per non-leaf product. A different tree
    // can obstruct later simplifications or lengthen a live range.
    // Require an estimated 5% saving in reverse multiplications before
    // disturbing the initial plan. Use the same costs as profitable().
    if (20 * (scales + 2 * splits.size()) > 19 * (scales + 2 * indices.size()))
      return;
    nodes.clear();
    indices.clear();
    for (auto &column : columns)
      for (auto &term : column)
        plan(term.factors, &splits);
  }

  bool profitable(unsigned scales) const {
    // A product of two active operands needs two multiplies in reverse.
    // A constant scale needs only one. This estimate ignores folding
    // in the subsequent gradient simplifier.
    unsigned old = 0;
    for (Operation *op : multiplications)
      for (Value v : op->getOperands())
        old += !v.getDefiningOp<arith::ConstantOp>();
    return scales + 2 * nodes.size() < old;
  }

  // Emit only on first use. Building every shared pair before processing
  // the first column would keep many unrelated products live together.
  Value materialize(OpBuilder &b, Location loc, unsigned id) {
    if (values[id])
      return values[id];
    auto [i, j, kind] = nodes[id - inputs.size()];
    Value x = materialize(b, loc, i);
    Value y = materialize(b, loc, j);
    switch (kind) {
    case Node::Mul:
      return values[id] = arith::MulFOp::create(b, loc, x, y);
    case Node::Add:
      return values[id] = arith::AddFOp::create(b, loc, x, y);
    case Node::Sub:
      return values[id] = arith::SubFOp::create(b, loc, x, y);
    }
    llvm_unreachable("unknown projection node");
  }

  // If several columns use c_i*m +/- c_i*n, differentiate a shared m +/- n
  // once. In particular, the scaled incoming seeds are now added just once
  // for the two products. Compare the original literals without rounding.
  void sharePairs(MutableArrayRef<Polynomial> columns) {
    using Key = std::tuple<unsigned, unsigned, bool>;
    using Uses = SmallVector<std::pair<Term *, Term *>, 2>;
    std::map<Key, Uses> pairs;
    for (Polynomial &column : columns) {
      // Bound the quadratic search. Require distinct monomials so a pair
      // occurs at most once per column and its two terms cannot overlap.
      if (column.size() > 32)
        continue;
      DenseSet<unsigned> seen;
      if (llvm::any_of(column, [&](const Term &t) {
            return !seen.insert(indices.find(t.factors)->second).second;
          }))
        continue;
      DenseMap<uint64_t, SmallVector<std::pair<Term *, bool>, 2>> groups;
      for (Term &term : column) {
        if (!term.scale)
          continue;
        auto c = cast<SplatElementsAttr>(
                     term.scale.getDefiningOp<arith::ConstantOp>().getValue())
                     .getSplatValue<APFloat>();
        bool negative = c.isNegative() != term.negative;
        c.clearSign();
        auto &group = groups[c.bitcastToAPInt().getZExtValue()];
        for (auto [other, sign] : group) {
          Term *a = other, *d = &term;
          if (d->factors < a->factors)
            std::swap(a, d);
          pairs[{indices.find(a->factors)->second,
                 indices.find(d->factors)->second, sign != negative}]
              .emplace_back(a, d);
        }
        group.emplace_back(&term, negative);
      }
    }
    SmallVector<decltype(pairs)::value_type *> order;
    for (auto &entry : pairs)
      if (entry.second.size() >= 2)
        order.push_back(&entry);
    llvm::stable_sort(order, [](auto *a, auto *b) {
      return a->second.size() > b->second.size();
    });
    for (auto *entry : order) {
      auto &uses = entry->second;
      llvm::erase_if(uses, [](auto pair) {
        return pair.first->consumed || pair.first->combined ||
               pair.second->consumed || pair.second->combined;
      });
      if (uses.size() < 2)
        continue;
      auto [x, y, difference] = entry->first;
      unsigned id = inputs.size() + nodes.size();
      nodes.push_back({x, y, difference ? Node::Sub : Node::Add});
      for (auto [first, second] : uses) {
        first->combined = id;
        second->consumed = true;
      }
    }
  }

  void emit(ArrayRef<tt::StoreOp> stores, MutableArrayRef<Polynomial> columns) {
    OpBuilder b(insert);
    sharePairs(columns);
    values.resize(inputs.size() + nodes.size());
    for (auto [candidate, terms] : llvm::zip_equal(stores, columns)) {
      tt::StoreOp store = candidate;
      Location loc = store.getLoc();
      Value sum;
      // Reuse the most frequent pairs first. Preserve the relative order
      // of terms without a shared sum.
      llvm::stable_sort(terms, [](const Term &a, const Term &b) {
        return a.combined && (!b.combined || a.combined < b.combined);
      });
      for (const Term &term : terms) {
        if (term.consumed)
          continue;
        unsigned id =
            term.combined ? term.combined : indices.find(term.factors)->second;
        Value product = materialize(b, loc, id);
        if (Value c = term.scale) {
          if (term.negative)
            c = arith::NegFOp::create(b, loc, c);
          product = arith::MulFOp::create(b, loc, product, c);
        } else if (term.negative) {
          product = arith::NegFOp::create(b, loc, product);
        }
        if (sum)
          product = arith::AddFOp::create(b, loc, sum, product);
        sum = product;
      }
      if (auto cast = store.getValue().getDefiningOp<arith::TruncFOp>())
        cast.getInMutable().assign(sum);
      else
        store.getValueMutable().assign(sum);
    }
  }
};
} // namespace

void mlir::enzyme::shareTritonPolynomialProducts(tt::FuncOp fn,
                                                 ArrayRef<int64_t> outputs) {
  if (!fn.getBody().hasOneBlock())
    return;
  Block &block = fn.getBody().front();
  for (int64_t i : outputs)
    if (i < 0 || i >= fn.getNumArguments() ||
        !isa<tt::PointerType>(fn.getArgument(i).getType()) ||
        triton_detail::findInvalidUse<tt::StoreOp>(fn.getArgument(i)))
      return;
  SmallVector<tt::StoreOp> stores;
  for (auto store : block.getOps<tt::StoreOp>()) {
    auto base =
        dyn_cast<BlockArgument>(triton_detail::pointerRoot(store.getPtr()));
    if (!base || base.getOwner() != &block ||
        !llvm::is_contained(outputs, base.getArgNumber()))
      return;
    stores.push_back(store);
  }
  if (stores.size() < 2 || stores.size() > Projection::maxTerms)
    return;
  auto type = dyn_cast<RankedTensorType>(stores.front().getValue().getType());
  if (!type)
    return;
  // Treat an explicit input extension and a single final rounding as
  // boundaries. The projection itself must still compute in F32 or F64.
  // Preserve the actual conversions, including the rounding mode.
  auto elem = type.getElementType();
  bool narrow = elem.isF16() || elem.isBF16();
  if (!narrow && !elem.isF32() && !elem.isF64())
    return;
  Operation *insert = stores.front();
  SmallVector<Value> outputsToFactor;
  for (auto store : stores) {
    Value value = store.getValue();
    if (value.getType() != type)
      return;
    if (narrow) {
      auto cast = value.getDefiningOp<arith::TruncFOp>();
      if (!cast || !cast->hasOneUse() ||
          !getElementTypeOrSelf(cast.getIn()).isF32())
        return;
      value = cast.getIn();
      if (cast->isBeforeInBlock(insert))
        insert = cast;
    }
    outputsToFactor.push_back(value);
  }
  Projection projection(insert);
  SmallVector<Polynomial> columns;
  unsigned degree = 0, count = 0, scales = 0;
  for (Value value : outputsToFactor) {
    auto terms = projection.collect(value);
    if (!terms || count + terms->size() > Projection::maxTerms)
      return;
    count += terms->size();
    for (Term &term : *terms) {
      if (!degree)
        degree = term.factors.size();
      if (degree < 4 || term.factors.size() != degree)
        return;
      llvm::sort(term.factors);
      projection.plan(term.factors);
      scales += static_cast<bool>(term.scale);
    }
    columns.push_back(std::move(*terms));
  }
  projection.shareSubproducts(columns, scales);
  if (projection.profitable(scales))
    projection.emit(stores, columns);
}
#endif
