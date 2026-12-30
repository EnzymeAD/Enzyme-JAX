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
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <map>
#include <optional>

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
  SmallVector<std::pair<unsigned, unsigned>> products;

  explicit Projection(Operation *firstStore) : insert(firstStore) {
    for (auto load : insert->getBlock()->getOps<tt::LoadOp>()) {
      if (insert->isBeforeInBlock(load))
        break;
      if (!load.getIsVolatile()) {
        inputs.try_emplace(load.getResult(), values.size());
        values.push_back(load);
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

  // Alternate sorted factors to balance the tree and expose squares.
  // For instance, x*x*y*y becomes (x*y)*(x*y) with a single x*y.
  unsigned plan(ArrayRef<unsigned> factors) {
    if (factors.size() == 1)
      return factors.front();
    auto [it, fresh] = indices.try_emplace(Monomial(factors), 0);
    if (fresh) {
      Monomial halves[2];
      for (auto [i, factor] : llvm::enumerate(factors))
        halves[i % 2].push_back(factor);
      unsigned left = plan(halves[0]);
      unsigned right = plan(halves[1]);
      it->second = values.size() + products.size();
      products.emplace_back(left, right);
    }
    return it->second;
  }

  bool profitable(unsigned scales) const {
    // A product of two active operands needs two multiplies in reverse.
    // A constant scale needs only one. This estimate ignores folding
    // in the subsequent gradient simplifier.
    unsigned old = 0;
    for (Operation *op : multiplications)
      for (Value v : op->getOperands())
        old += !v.getDefiningOp<arith::ConstantOp>();
    return scales + 2 * products.size() < old;
  }

  void emit(ArrayRef<tt::StoreOp> stores, ArrayRef<Polynomial> columns) {
    OpBuilder b(insert);
    unsigned numInputs = values.size();
    for (auto [candidate, terms] : llvm::zip_equal(stores, columns)) {
      tt::StoreOp store = candidate;
      Location loc = store.getLoc();
      Value sum;
      for (const Term &term : terms) {
        // Materialize at the first use, including all dependencies.
        unsigned id = indices.find(term.factors)->second;
        while (values.size() <= id) {
          auto [i, j] = products[values.size() - numInputs];
          values.push_back(arith::MulFOp::create(b, loc, values[i], values[j]));
        }
        Value product = values[id];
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
  if (!type ||
      (!type.getElementType().isF32() && !type.getElementType().isF64()))
    return;

  Projection projection(stores.front());
  SmallVector<Polynomial> columns;
  unsigned degree = 0, count = 0, scales = 0;
  for (auto store : stores) {
    if (store.getValue().getType() != type)
      return;
    auto terms = projection.collect(store.getValue());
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
  if (projection.profitable(scales))
    projection.emit(stores, columns);
}
#endif
