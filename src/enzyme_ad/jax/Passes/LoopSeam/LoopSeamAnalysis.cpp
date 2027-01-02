//===- LoopSeamAnalysis.cpp - Recover host loops of kernel launches -------===//
//===----------------------------------------------------------------------===//
//
// Recover a host loop of kernel launches (form, trip count, state exchange,
// kernel accesses), derive dependences up to two logical iterations apart
// and byte facts from Polymer relations, check host work and error paths,
// and record why an unsupported loop is rejected.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MathExtras.h"

#ifndef DISABLE_POLYMER
#include "mlir/Conversion/Polymer/Support/IslScop.h"
#include "mlir/Conversion/Polymer/Target/ISL.h"
#include "polly/Support/ISLTools.h"
#include <isl/isl-noexceptions.h>
#include <isl/map.h>
#include <isl/point.h>
#include <isl/set.h>
#include <isl/space.h>
#include <isl/val.h>
#endif

#define DEBUG_TYPE "loop-seam"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

//===----------------------------------------------------------------------===//
// Cell space
//===----------------------------------------------------------------------===//

/// v mod n in (-n/2, n/2].
static int64_t centeredMod(int64_t v, int64_t n) {
  int64_t m = ((v % n) + n) % n;
  return 2 * m > n ? m - n : m;
}

SmallVector<int64_t> mlir::enzyme::loopseam::cellExtents(const Kernel &k) {
  SmallVector<int64_t> cells(llvm::reverse(k.extents));
  if (k.planeRows > 0) {
    cells.pop_back();
    cells.push_back(k.planeRows);
    cells.push_back(k.extents[0] / k.planeRows);
  }
  return cells;
}

SmallVector<int64_t>
mlir::enzyme::loopseam::cellOffset(const Kernel &k,
                                   ArrayRef<int64_t> ivOffset) {
  SmallVector<int64_t> cells(llvm::reverse(ivOffset));
  if (k.planeRows > 0) {
    int64_t row = cells.pop_back_val();
    int64_t dy = centeredMod(row, k.planeRows);
    cells.push_back(dy);
    cells.push_back((row - dy) / k.planeRows);
  }
  return cells;
}

namespace {

//===----------------------------------------------------------------------===//
// Small helpers
//===----------------------------------------------------------------------===//

std::optional<int64_t> getConstInt(Value v) {
  if (!v)
    return std::nullopt;
  APInt value;
  if (matchPattern(v, m_ConstantInt(&value)) && value.isSignedIntN(64))
    return value.getSExtValue();
  return std::nullopt;
}

bool isCallTo(Operation *op, ArrayRef<StringRef> names) {
  auto call = dyn_cast_or_null<LLVM::CallOp>(op);
  if (!call || !call.getCallee())
    return false;
  return llvm::is_contained(names, *call.getCallee());
}

bool isHostOutput(Operation *op) {
  return isCallTo(op, {"printf", "puts", "putchar"});
}

bool isErrorQuery(Operation *op) {
  return isCallTo(op, {"cudaGetLastError", "hipGetLastError",
                       "cudaPeekAtLastError", "hipPeekAtLastError"});
}

bool isComputation(Operation *op) {
  return op->getNumRegions() == 0 && isMemoryEffectFree(op);
}

bool isHostComputation(Operation *op) {
  return isa<scf::IfOp, scf::YieldOp>(op) || isComputation(op);
}

std::string describeOp(Operation *op) {
  std::string s = op->getName().getStringRef().str();
  if (auto call = dyn_cast<LLVM::CallOp>(op))
    if (call.getCallee())
      s += " @" + call.getCallee()->str();
  return s;
}

/// The pointer from outside `launch` that `memref` views inside it, or null.
Value viewBase(Value memref, Operation *launch) {
  auto view = memref.getDefiningOp<enzymexla::Pointer2MemrefOp>();
  if (!view || !launch->isAncestor(view))
    return Value();
  Value ptr = view.getSource();
  if (launch->isAncestor(ptr.getParentRegion()->getParentOp()))
    return Value();
  return ptr;
}

Value accessMemref(Operation *op) {
  if (auto ld = dyn_cast<affine::AffineLoadOp>(op))
    return ld.getMemRef();
  return cast<affine::AffineStoreOp>(op).getMemRef();
}

bool isUnitStrideView(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  return type.getRank() == 1 &&
         succeeded(type.getStridesAndOffset(strides, offset)) && offset == 0 &&
         strides.front() == 1;
}

/// An alloca only the host reads and writes, whose address never escapes.
bool isPrivateSlot(Value slot) {
  if (!slot.getDefiningOp<memref::AllocaOp>())
    return false;
  for (OpOperand &use : slot.getUses()) {
    Operation *user = use.getOwner();
    if (user->getParentOfType<enzymexla::GPUWrapperOp>())
      return false;
    if (isa<affine::AffineLoadOp, memref::LoadOp, enzymexla::MemcpyOp>(user))
      continue;
    if (auto st = dyn_cast<affine::AffineStoreOp>(user))
      if (st.getMemRef() == slot && st.getValueToStore() != slot)
        continue;
    if (auto st = dyn_cast<memref::StoreOp>(user))
      if (st.getMemRef() == slot && st.getValueToStore() != slot)
        continue;
    return false;
  }
  return true;
}

/// Functions an error report may call.
bool isOutputCall(StringRef f) {
  static constexpr StringLiteral names[] = {"printf", "fprintf", "puts",
                                            "fputs",  "putchar", "fputc",
                                            "fwrite", "fflush",  "perror"};
  return llvm::is_contained(names, f);
}
bool isErrorText(StringRef f) {
  static constexpr StringLiteral names[] = {
      "cudaGetErrorString", "cudaGetErrorName", "hipGetErrorString",
      "hipGetErrorName"};
  return llvm::is_contained(names, f);
}
bool isProgramEnd(StringRef f) {
  static constexpr StringLiteral names[] = {"exit", "_exit", "_Exit", "abort",
                                            "quick_exit"};
  return llvm::is_contained(names, f);
}

LLVM::AddressOfOp globalOf(Value v) {
  for (;;) {
    if (auto view = v.getDefiningOp<enzymexla::Pointer2MemrefOp>()) {
      v = view.getSource();
      continue;
    }
    if (auto gep = v.getDefiningOp<LLVM::GEPOp>()) {
      v = gep.getBase();
      continue;
    }
    return v.getDefiningOp<LLVM::AddressOfOp>();
  }
}

LLVM::AddressOfOp globalLoad(Operation &op) {
  if (auto ld = dyn_cast<LLVM::LoadOp>(op))
    return globalOf(ld.getAddr());
  if (auto ld = dyn_cast<affine::AffineLoadOp>(op))
    return globalOf(ld.getMemRef());
  if (auto ld = dyn_cast<memref::LoadOp>(op))
    return globalOf(ld.getMemRef());
  return {};
}

enum class ErrorPath { Exits, Continues, Other };

struct ReportInputs {
  /// Values equal in the source and in a rewrite whenever the report runs.
  function_ref<bool(Value)> fixed;
  /// The failed launch's error code, the only code whose text may be printed.
  function_ref<bool(Value)> isError;
  /// The condition of a branch, where it is known.
  function_ref<std::optional<bool>(Value)> decide;
  /// Globals the report may read or print.
  function_ref<bool(LLVM::AddressOfOp)> readable;
};

/// Exits if every feasible path through [begin, end) ends the program,
/// Continues if one falls through, Other on an unsupported op or operand. A
/// pointer must point into a readable global or to error text, since a
/// callee may print the memory behind it.
ErrorPath errorPathOf(Block::iterator begin, Block::iterator end,
                      DenseSet<Value> &clean, const ReportInputs &in) {
  auto pointerOk = [&](Value v) {
    if (clean.contains(v))
      return true;
    if (!in.fixed(v))
      return false;
    if (LLVM::AddressOfOp g = globalOf(v))
      return in.readable(g);
    if (Operation *def = v.getDefiningOp())
      if (LLVM::AddressOfOp g = globalLoad(*def))
        return in.readable(g);
    return false;
  };
  auto ok = [&](Value v) {
    if (isa<LLVM::LLVMPointerType>(v.getType()))
      return pointerOk(v);
    return clean.contains(v) || in.fixed(v);
  };
  for (Operation &op : llvm::make_range(begin, end)) {
    if (op.hasTrait<OpTrait::IsTerminator>())
      return ErrorPath::Continues;
    if (auto call = dyn_cast<LLVM::CallOp>(op)) {
      std::optional<StringRef> f = call.getCallee();
      if (!f)
        return ErrorPath::Other;
      if (isErrorText(*f)) {
        if (call.getNumOperands() != 1 || !in.isError(call.getOperand(0)))
          return ErrorPath::Other;
      } else if (!isOutputCall(*f) && !isProgramEnd(*f)) {
        return ErrorPath::Other;
      } else if (!llvm::all_of(call.getOperands(), ok)) {
        return ErrorPath::Other;
      }
      if (isProgramEnd(*f))
        return ErrorPath::Exits; // nothing after it runs
      for (Value v : call.getResults())
        clean.insert(v);
      continue;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      auto branch = [&](Region &r) {
        if (r.empty())
          return ErrorPath::Continues;
        return errorPathOf(r.front().begin(), r.front().end(), clean, in);
      };
      if (std::optional<bool> c = in.decide(ifOp.getCondition())) {
        ErrorPath taken =
            branch(*c ? ifOp.getThenRegion() : ifOp.getElseRegion());
        if (taken != ErrorPath::Continues)
          return taken;
        continue;
      }
      ErrorPath t = branch(ifOp.getThenRegion());
      ErrorPath e = branch(ifOp.getElseRegion());
      if (t == ErrorPath::Other || e == ErrorPath::Other)
        return ErrorPath::Other;
      if (t == ErrorPath::Exits && e == ErrorPath::Exits)
        return ErrorPath::Exits;
      continue;
    }
    if (LLVM::AddressOfOp g = globalLoad(op)) {
      if (!in.readable(g))
        return ErrorPath::Other;
      clean.insert(op.getResult(0));
      continue;
    }
    if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return ErrorPath::Other;
    if (llvm::all_of(op.getOperands(), ok))
      for (Value v : op.getResults())
        clean.insert(v);
  }
  return ErrorPath::Continues;
}

bool reportsAndExits(Region &r, const ReportInputs &in) {
  if (!r.hasOneBlock())
    return false;
  DenseSet<Value> clean;
  return errorPathOf(r.front().begin(), r.front().end(), clean, in) ==
         ErrorPath::Exits;
}

bool loadsFirstElement(Operation *op) {
  if (auto load = dyn_cast<memref::LoadOp>(op))
    return load.getIndices().size() == 1 &&
           getConstInt(load.getIndices().front()) == 0;
  auto load = cast<affine::AffineLoadOp>(op);
  AffineMap map = load.getAffineMap();
  SmallVector<Value> operands(load.getMapOperands());
  affine::fullyComposeAffineMapAndOperands(&map, &operands);
  SmallVector<Attribute> constants;
  for (Value operand : operands) {
    Attribute constant;
    matchPattern(operand, m_Constant(&constant));
    constants.push_back(constant);
  }
  SmallVector<Attribute> folded;
  if (failed(map.constantFold(constants, folded)) || folded.size() != 1)
    return false;
  return cast<IntegerAttr>(folded.front()).getValue().isZero();
}

/// Adds `mult` * `e` to sum(coeffs[k] * input_k) + `cst`, dims then symbols.
LogicalResult linearize(AffineExpr e, unsigned numDims,
                        SmallVectorImpl<int64_t> &coeffs, int64_t &cst,
                        int64_t mult = 1) {
  switch (e.getKind()) {
  case AffineExprKind::Add: {
    auto bin = cast<AffineBinaryOpExpr>(e);
    if (failed(linearize(bin.getLHS(), numDims, coeffs, cst, mult)))
      return failure();
    return linearize(bin.getRHS(), numDims, coeffs, cst, mult);
  }
  case AffineExprKind::Mul: {
    auto bin = cast<AffineBinaryOpExpr>(e);
    if (auto c = dyn_cast<AffineConstantExpr>(bin.getRHS()))
      return linearize(bin.getLHS(), numDims, coeffs, cst, mult * c.getValue());
    if (auto c = dyn_cast<AffineConstantExpr>(bin.getLHS()))
      return linearize(bin.getRHS(), numDims, coeffs, cst, mult * c.getValue());
    return failure();
  }
  case AffineExprKind::Constant:
    cst += mult * cast<AffineConstantExpr>(e).getValue();
    return success();
  case AffineExprKind::DimId:
    coeffs[cast<AffineDimExpr>(e).getPosition()] += mult;
    return success();
  case AffineExprKind::SymbolId:
    coeffs[numDims + cast<AffineSymbolExpr>(e).getPosition()] += mult;
    return success();
  default:
    return failure();
  }
}

/// Same code up to exchanging `p` and `q`, defined outside it. Alias-scope
/// declarations may differ in attributes, as each launch declares its own.
struct SwapEquivalence {
  Value p, q;
  DenseMap<Value, Value> map;

  bool operandsMatch(Value x, Value y) {
    auto it = map.find(x);
    if (it != map.end())
      return it->second == y;
    if (x == p)
      return y == q;
    if (x == q)
      return y == p;
    return x == y;
  }

  bool ops(Operation *a, Operation *b) {
    if (a->getName() != b->getName() ||
        a->getNumOperands() != b->getNumOperands() ||
        a->getNumResults() != b->getNumResults() ||
        a->getNumRegions() != b->getNumRegions())
      return false;
    if (a->getName().getStringRef() !=
        "llvm.intr.experimental.noalias.scope.decl") {
      if (a->getDiscardableAttrDictionary() !=
          b->getDiscardableAttrDictionary())
        return false;
      if (a->getPropertiesAsAttribute() != b->getPropertiesAsAttribute())
        return false;
    }
    for (auto [x, y] : llvm::zip(a->getOperands(), b->getOperands()))
      if (!operandsMatch(x, y))
        return false;
    for (auto [x, y] : llvm::zip(a->getResults(), b->getResults())) {
      if (x.getType() != y.getType())
        return false;
      map[x] = y;
    }
    for (auto [ra, rb] : llvm::zip(a->getRegions(), b->getRegions()))
      if (!regions(ra, rb))
        return false;
    return true;
  }

  bool regions(Region &ra, Region &rb) {
    if (ra.getBlocks().size() != rb.getBlocks().size())
      return false;
    for (auto [ba, bb] : llvm::zip(ra, rb)) {
      if (ba.getNumArguments() != bb.getNumArguments() ||
          ba.getOperations().size() != bb.getOperations().size())
        return false;
      for (auto [x, y] : llvm::zip(ba.getArguments(), bb.getArguments())) {
        if (x.getType() != y.getType())
          return false;
        map[x] = y;
      }
      for (auto [oa, ob] : llvm::zip(ba, bb))
        if (!ops(&oa, &ob))
          return false;
    }
    return true;
  }
};

//===----------------------------------------------------------------------===//
// Scenario evaluation of host control values
//===----------------------------------------------------------------------===//

/// Folds body values from the `queries` results and `env`, null if unknown.
struct ScenarioEvaluator {
  Region *body;
  DenseMap<Operation *, Attribute> queries;
  DenseMap<Value, Attribute> env;
  unsigned depth = 0;

  Attribute eval(Value v) {
    auto it = env.find(v);
    if (it != env.end())
      return it->second;
    Attribute cst;
    if (matchPattern(v, m_Constant(&cst)))
      return cst;
    Operation *def = v.getDefiningOp();
    if (!def || !body->isAncestor(def->getParentRegion()))
      return Attribute();
    if (depth > 256)
      return Attribute();
    ++depth;
    Attribute result = evalDefined(cast<OpResult>(v), def);
    --depth;
    env[v] = result;
    return result;
  }

  static bool isZero(Attribute a) {
    auto i = dyn_cast_or_null<IntegerAttr>(a);
    return i && i.getValue().isZero();
  }
  static bool isAllOnes(Attribute a) {
    auto i = dyn_cast_or_null<IntegerAttr>(a);
    return i && i.getValue().isAllOnes();
  }

  Attribute evalDefined(OpResult v, Operation *def) {
    auto q = queries.find(def);
    if (q != queries.end())
      return q->second;
    if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
      auto cond = dyn_cast_or_null<IntegerAttr>(eval(ifOp.getCondition()));
      if (!cond)
        return Attribute();
      Region &taken = cond.getValue().isZero() ? ifOp.getElseRegion()
                                               : ifOp.getThenRegion();
      if (taken.empty())
        return Attribute();
      auto yield = cast<scf::YieldOp>(taken.front().getTerminator());
      return eval(yield.getOperand(v.getResultNumber()));
    }
    if (def->getNumRegions() || !isMemoryEffectFree(def))
      return Attribute();
    SmallVector<Attribute> operands;
    for (Value operand : def->getOperands())
      operands.push_back(eval(operand));
    if (isa<arith::AndIOp>(def)) {
      for (unsigned i = 0; i < 2; ++i)
        if (isZero(operands[i]))
          return operands[i];
    }
    if (isa<arith::OrIOp>(def)) {
      for (unsigned i = 0; i < 2; ++i)
        if (isAllOnes(operands[i]))
          return operands[i];
    }
    SmallVector<OpFoldResult> folded;
    if (failed(def->fold(operands, folded)) || folded.empty())
      return Attribute();
    OpFoldResult r = folded[v.getResultNumber()];
    if (auto attr = dyn_cast<Attribute>(r))
      return attr;
    return eval(cast<Value>(r));
  }

  /// Whether the scenario runs region `r` of the body, nullopt if unknown.
  std::optional<bool> executes(Region *r) {
    while (r != body) {
      Operation *op = r->getParentOp();
      auto ifOp = dyn_cast<scf::IfOp>(op);
      if (!ifOp)
        return std::nullopt;
      auto cond = dyn_cast_or_null<IntegerAttr>(eval(ifOp.getCondition()));
      if (!cond)
        return std::nullopt;
      bool then = r == &ifOp.getThenRegion();
      if (then == cond.getValue().isZero())
        return false;
      r = ifOp->getParentRegion();
    }
    return true;
  }
};

//===----------------------------------------------------------------------===//
// Loop shape
//===----------------------------------------------------------------------===//

struct ForLike {
  Operation *op = nullptr;
  Value iv;
  Block *body = nullptr;
  ValueRange iterArgs, inits;
  Operation *yield = nullptr;

  static std::optional<ForLike> get(Operation *op) {
    ForLike f;
    f.op = op;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (getConstInt(loop.getStep()) != 1)
        return std::nullopt;
      f.iv = loop.getInductionVar();
      f.body = loop.getBody();
      f.iterArgs = loop.getRegionIterArgs();
      f.inits = loop.getInitArgs();
      f.yield = loop.getBody()->getTerminator();
      return f;
    }
    if (auto loop = dyn_cast<affine::AffineForOp>(op)) {
      if (loop.getStepAsInt() != 1 ||
          loop.getLowerBoundMap().getNumResults() != 1 ||
          loop.getUpperBoundMap().getNumResults() != 1)
        return std::nullopt;
      f.iv = loop.getInductionVar();
      f.body = loop.getBody();
      f.iterArgs = loop.getRegionIterArgs();
      f.inits = loop.getInits();
      f.yield = loop.getBody()->getTerminator();
      return f;
    }
    return std::nullopt;
  }
};

Region *loopBodyRegion(Operation *loop) {
  if (auto w = dyn_cast<scf::WhileOp>(loop))
    return &w.getBefore();
  return &loop->getRegion(0);
}

SmallVector<enzymexla::GPUWrapperOp> collectLaunches(Region &region) {
  SmallVector<enzymexla::GPUWrapperOp> launches;
  region.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto w = dyn_cast<enzymexla::GPUWrapperOp>(op)) {
      launches.push_back(w);
      return WalkResult::skip();
    }
    return WalkResult::advance();
  });
  return launches;
}

bool isHostLoop(Operation *op) {
  return isa<scf::WhileOp, scf::ForOp, affine::AffineForOp>(op);
}

Operation *enclosingHostLoop(Operation *op) {
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    if (isa<FunctionOpInterface>(p))
      return nullptr;
    if (isHostLoop(p))
      return p;
  }
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Access relations (Polymer) and the facts derived from them
//===----------------------------------------------------------------------===//

#ifndef DISABLE_POLYMER

std::string kernelTuple(unsigned j) { return "K" + std::to_string(j); }
std::string baseTuple(unsigned b) { return "B" + std::to_string(b); }

isl::map renameTuples(isl::map m, const std::string &in,
                      const std::string &out) {
  isl_map *raw = m.release();
  raw = isl_map_set_tuple_name(raw, isl_dim_in, in.c_str());
  raw = isl_map_set_tuple_name(raw, isl_dim_out, out.c_str());
  return isl::manage(raw);
}

isl::map renameRange(isl::map m, const std::string &out) {
  isl_map *raw = m.release();
  raw = isl_map_set_tuple_name(raw, isl_dim_out, out.c_str());
  return isl::manage(raw);
}

isl::map toBytes(isl::ctx ctx, isl::map rel, int64_t elemBytes, unsigned base) {
  std::string eb = std::to_string(elemBytes);
  std::string s = "{ V[e] -> " + baseTuple(base) + "[b] : " + eb + "e <= b < " +
                  eb + "e + " + eb + " }";
  return rel.apply_range(isl::map(ctx, s));
}

isl::map keepOuterDims(isl::map m, unsigned n) {
  unsigned dims = unsignedFromIslSize(m.dim(isl::dim::in));
  if (dims > n)
    m = m.project_out(isl::dim::in, n, dims - n);
  return m;
}

/// The sorted points of `s`, nullopt if unbounded or more than `limit`.
std::optional<SmallVector<SmallVector<int64_t>>>
enumeratePoints(isl::set s, unsigned limit) {
  s = s.project_out_all_params();
  if (s.is_empty())
    return SmallVector<SmallVector<int64_t>>();
  if (!s.is_bounded())
    return std::nullopt;
  struct State {
    unsigned limit;
    SmallVector<SmallVector<int64_t>> points;
    bool overflow = false;
  } st{limit, {}, false};
  isl_stat r = isl_set_foreach_point(
      s.get(),
      [](isl_point *pnt, void *user) -> isl_stat {
        auto *st = static_cast<State *>(user);
        if (st->points.size() >= st->limit) {
          st->overflow = true;
          isl_point_free(pnt);
          return isl_stat_error;
        }
        isl_space *space = isl_point_get_space(pnt);
        isl_size n = isl_space_dim(space, isl_dim_set);
        isl_space_free(space);
        SmallVector<int64_t> p;
        for (isl_size i = 0; i < n; ++i) {
          isl_val *v = isl_point_get_coordinate_val(pnt, isl_dim_set, i);
          p.push_back(isl_val_get_num_si(v));
          isl_val_free(v);
        }
        st->points.push_back(p);
        isl_point_free(pnt);
        return isl_stat_ok;
      },
      &st);
  if (r != isl_stat_ok || st.overflow)
    return std::nullopt;
  llvm::sort(st.points);
  return st.points;
}

/// Inclusive bounds of dimension `d` of `s`, nullopt if empty or unbounded.
std::optional<std::pair<int64_t, int64_t>> dimBounds(isl::set s, unsigned d) {
  s = s.project_out_all_params();
  unsigned n = unsignedFromIslSize(s.dim(isl::dim::set));
  if (d + 1 < n)
    s = s.project_out(isl::dim::set, d + 1, n - d - 1);
  if (d > 0)
    s = s.project_out(isl::dim::set, 0, d);
  if (s.is_empty() || !s.is_bounded())
    return std::nullopt;
  isl::val lo = s.lexmin().sample_point().get_coordinate_val(isl::dim::set, 0);
  isl::val hi = s.lexmax().sample_point().get_coordinate_val(isl::dim::set, 0);
  return std::make_pair((int64_t)isl_val_get_num_si(lo.get()),
                        (int64_t)isl_val_get_num_si(hi.get()));
}

/// { consumer -> producer } pairs of `c` and `p`, on one base, sharing a byte.
isl::map overlap(isl::map c, isl::map p) { return c.apply_range(p.reverse()); }

bool sameRange(const isl::map &a, const isl::map &b) {
  return a.get_space().range().is_equal(b.get_space().range());
}

isl::set uniteAligned(isl::set a, isl::set b) {
  if (a.is_null())
    return b;
  if (b.is_null())
    return a;
  a = a.align_params(b.get_space());
  b = b.align_params(a.get_space());
  return a.unite(b);
}

/// `a` within `b` for every parameter value. One scop names each value by
/// one parameter, so aligning by name keeps distinct values distinct.
bool subsetForAllParams(isl::set a, isl::set b) {
  a = a.align_params(b.get_space());
  b = b.align_params(a.get_space());
  return a.is_subset(b).is_true();
}

/// Facts from Polymer relations of the kernels of one logical iteration.
class FactBuilder {
public:
  FactBuilder(LoopInfo &L, polymer::IslScop &scop)
      : L(L), scop(scop), ctx(scop.getIslCtx()) {}

  LogicalResult
  collect(ArrayRef<DenseMap<Operation *, Operation *>> cloneToOrig);
  LogicalResult dependences();
  void readSources();
  void injectivity();
  void fixedWrites();
  void byteRanges();
  LogicalResult checkCarryReadback();
  void replayability();
  void extraIterations();

private:
  LoopInfo &L;
  polymer::IslScop &scop;
  isl::ctx ctx;
  /// Per kernel and access, { K<j>[iv] -> B<b>[byte] } on the template base.
  /// Null if Polymer models the access only through its enclosing conditional.
  SmallVector<SmallVector<isl::map>> perAccess;
  /// Per kernel, the may-accesses of conditional statements.
  struct Extra {
    unsigned base;
    bool write;
    isl::map rel;
  };
  SmallVector<SmallVector<Extra>> extra;

  struct Rel {
    unsigned base;   // template base
    unsigned parity; // for state bases
    isl::map rel;
    int access; // index into Kernel::accesses, or -1
  };

  unsigned parityOf(unsigned base) const { return base == L.state[1] ? 1 : 0; }

  SmallVector<Rel> relationsOf(unsigned j, bool write) const {
    SmallVector<Rel> out;
    for (auto [i, a] : llvm::enumerate(L.kernels[j].accesses))
      if (a.write == write && !perAccess[j][i].is_null())
        out.push_back({a.base, a.parity, perAccess[j][i], (int)i});
    for (const Extra &e : extra[j])
      if (e.write == write)
        out.push_back({e.base, parityOf(e.base), e.rel, -1});
    return out;
  }

  unsigned physical(const Rel &r, unsigned t) const {
    if (L.roles[r.base] != BaseRole::State)
      return r.base;
    return L.state[(r.parity + t) % 2];
  }

  isl::map at(const Rel &r, unsigned t) const {
    return renameRange(r.rel, baseTuple(physical(r, t)));
  }

  isl::set mustWriteBytesBefore(unsigned kernel, unsigned base) const;
};

LogicalResult
FactBuilder::collect(ArrayRef<DenseMap<Operation *, Operation *>> cloneToOrig) {
  unsigned m = L.kernels.size();
  perAccess.resize(m);
  extra.resize(m);
  for (unsigned j = 0; j < m; ++j)
    perAccess[j].assign(L.kernels[j].accesses.size(), isl::map());

  for (polymer::ScopStmt &stmt : scop) {
    Operation *op = stmt.getOperation();
    int j = -1;
    for (unsigned c = 0; c < m; ++c)
      if (cloneToOrig[c].count(op))
        j = c;
    if (j < 0)
      continue;
    Operation *orig = cloneToOrig[j].lookup(op);
    Kernel &k = L.kernels[j];
    unsigned nPar = k.extents.size();
    for (polymer::MemoryAccess *ma : stmt) {
      if (ma->Kind != polymer::MemoryAccess::MT_Array || ma->isKill())
        continue;
      Value memref = ma->getScopArrayInfo()->val;
      auto view = memref.getDefiningOp<enzymexla::Pointer2MemrefOp>();
      if (!view) {
        L.reject("Polymer reports an access to an array that is not a view");
        return failure();
      }
      Value ptr = view.getSource();
      std::optional<unsigned> base;
      for (const Access &a : k.accesses)
        if (viewBase(accessMemref(a.op), k.launch) == ptr)
          base = a.base;
      if (!base) {
        L.reject("Polymer reports an access through a view the kernel "
                 "analysis did not see");
        return failure();
      }
      auto type = cast<MemRefType>(memref.getType());
      int64_t eb = type.getElementTypeBitWidth() / 8;
      isl::map rel = ma->getAccessRelation().intersect_domain(stmt.getDomain());
      rel = keepOuterDims(rel, nPar);
      rel = renameTuples(rel, kernelTuple(j), "V");
      rel = toBytes(ctx, rel, eb, *base);
      int idx = -1;
      for (auto [i, a] : llvm::enumerate(k.accesses))
        if (a.op == orig)
          idx = i;
      bool write = ma->isWrite();
      if (idx >= 0 && k.accesses[idx].write == write) {
        isl::map &slot = perAccess[j][idx];
        slot = slot.is_null() ? rel : slot.unite(rel);
        if (ma->isMayWrite())
          k.accesses[idx].mayWrite = true;
      } else {
        extra[j].push_back({*base, write, rel});
      }
    }
  }
  for (unsigned j = 0; j < m; ++j)
    for (auto [i, a] : llvm::enumerate(L.kernels[j].accesses))
      if (perAccess[j][i].is_null() &&
          !llvm::any_of(extra[j], [&](const Extra &e) {
            return e.base == a.base && e.write == a.write;
          })) {
        L.reject("Polymer did not model an access of a kernel");
        return failure();
      }
  return success();
}

LogicalResult FactBuilder::dependences() {
  unsigned m = L.kernels.size();
  for (unsigned pj = 0; pj < m; ++pj) {
    for (unsigned d = 0; d <= 2; ++d) {
      for (unsigned cj = 0; cj < m; ++cj) {
        if (d == 0 && cj <= pj)
          continue;
        for (int kind = 0; kind < 3; ++kind) {
          bool consumerWrites = kind != Dependence::Flow;
          bool producerWrites = kind != Dependence::Anti;
          isl::map dep;
          SmallVector<unsigned, 2> depBases;
          for (const Rel &c : relationsOf(cj, consumerWrites)) {
            isl::map cPhys = at(c, d);
            for (const Rel &p : relationsOf(pj, producerWrites)) {
              isl::map pPhys = at(p, 0);
              if (!sameRange(cPhys, pPhys))
                continue;
              isl::map o = overlap(cPhys, pPhys);
              if (o.is_empty())
                continue;
              dep = dep.is_null() ? o : dep.unite(o);
              if (!llvm::is_contained(depBases, p.base))
                depBases.push_back(p.base);
            }
          }
          if (dep.is_null() || dep.is_empty())
            continue;
          Dependence D;
          D.kind = (Dependence::Kind)kind;
          D.producerKernel = pj;
          D.consumerKernel = cj;
          D.distance = d;
          D.bases = depBases;
          D.minOuter = INT64_MIN / 4;
          D.maxOuter = INT64_MAX / 4;
          if (L.kernels[pj].extents.size() == L.kernels[cj].extents.size()) {
            isl::set deltas = renameTuples(dep, "K", "K").deltas();
            if (auto pts = enumeratePoints(deltas, 4096)) {
              D.translationsExact = true;
              for (auto &pt : *pts)
                D.translations.push_back({pt});
            }
            if (auto bounds = dimBounds(deltas, 0)) {
              D.minOuter = bounds->first;
              D.maxOuter = bounds->second;
            }
          }
          L.deps.push_back(D);
        }
      }
    }
  }

  for (unsigned j = 0; j < m; ++j) {
    for (const Rel &w : relationsOf(j, true)) {
      for (bool otherWrites : {false, true}) {
        for (const Rel &o : relationsOf(j, otherWrites)) {
          if (!sameRange(at(o, 0), at(w, 0)))
            continue;
          isl::map ov = overlap(at(o, 0), at(w, 0));
          if (ov.is_empty())
            continue;
          isl::set deltas = renameTuples(ov, "K", "K").deltas();
          auto pts = enumeratePoints(deltas, 64);
          bool onlySelf =
              pts && llvm::all_of(*pts, [](const SmallVector<int64_t> &p) {
                return llvm::all_of(p, [](int64_t x) { return x == 0; });
              });
          if (!onlySelf) {
            L.reject("instances of one launch touch bytes that another "
                     "instance of it writes");
            return failure();
          }
        }
      }
    }
  }
  return success();
}

void FactBuilder::readSources() {
  if (L.kernels.size() != 1)
    return;
  Kernel &k = L.kernels[0];
  unsigned n = k.extents.size();
  L.radius.assign(n, 0);
  SmallVector<Rel> writes = relationsOf(0, true);
  for (auto [ri, r] : llvm::enumerate(k.accesses)) {
    if (r.write || L.roles[r.base] != BaseRole::State)
      continue;
    ReadSource src;
    src.access = ri;
    if (perAccess[0][ri].is_null()) {
      src.ambiguous = true;
      L.carry.reads.push_back(src);
      continue;
    }
    Rel read{r.base, r.parity, perAccess[0][ri], (int)ri};
    // If every state write has parity 1, as R requires, a parity-0 read sees
    // the previous iteration's writes, a parity-1 read those of two back (not
    // forwardable), and a read that no write overlaps sees an unwritten slot.
    unsigned back = r.parity == 0 ? 1 : 2;
    isl::map cPhys = at(read, back);
    unsigned matches = 0;
    for (const Rel &w : writes) {
      isl::map pPhys = at(w, 0);
      if (!sameRange(cPhys, pPhys))
        continue;
      isl::map o = overlap(cPhys, pPhys);
      if (o.is_empty())
        continue;
      ++matches;
      if (back != 1 || w.access < 0) {
        src.ambiguous = true;
        continue;
      }
      const Access &wa = k.accesses[w.access];
      auto pts = enumeratePoints(renameTuples(o, "K", "K").deltas(), 2);
      // The read covers exactly the bytes one write instance stores.
      bool exact = pts && pts->size() == 1 && r.linear && wa.linear &&
                   !wa.conditional && r.elemBytes == wa.elemBytes &&
                   r.elemType == wa.elemType && r.coeff == wa.coeff;
      if (exact) {
        // write(c + off) = coeff * (c + off) + wcst must be coeff * c + rcst.
        int64_t delta = wa.cst - r.cst;
        for (auto [d, off] : llvm::enumerate((*pts)[0]))
          delta += wa.coeff[d] * off;
        exact = delta == 0;
      }
      if (!exact) {
        src.ambiguous = true;
        continue;
      }
      src.write = w.access;
      src.offset.offset = (*pts)[0];
    }
    if (matches > 1)
      src.ambiguous = true;
    if (src.ambiguous)
      src.write.reset();
    if (src.write)
      for (unsigned d = 0; d < n; ++d)
        L.radius[d] = std::max(L.radius[d], std::abs(src.offset.offset[d]));
    L.carry.reads.push_back(src);
  }
}

void FactBuilder::injectivity() {
  // dependences() already rules out overlap between instances of a launch.
  bool ok = true;
  for (unsigned j = 0; ok && j < L.kernels.size(); ++j) {
    auto &acc = L.kernels[j].accesses;
    for (auto [i, a] : llvm::enumerate(acc))
      if (a.write && L.roles[a.base] == BaseRole::State &&
          (a.conditional || perAccess[j][i].is_null()))
        ok = false;
    for (const Extra &e : extra[j])
      if (e.write && L.roles[e.base] == BaseRole::State)
        ok = false;
    for (unsigned a = 0; ok && a < acc.size(); ++a) {
      if (!acc[a].write || L.roles[acc[a].base] != BaseRole::State)
        continue;
      for (unsigned b = a + 1; ok && b < acc.size(); ++b) {
        if (!acc[b].write || acc[b].base != acc[a].base)
          continue;
        if (!overlap(perAccess[j][a], perAccess[j][b]).is_empty())
          ok = false;
      }
    }
  }
  L.writesInjective = ok;
}

void FactBuilder::fixedWrites() {
  // A write under a condition on data is a may-write or is modeled only
  // through its enclosing conditional, so the checks below catch it.
  bool ok = true;
  for (unsigned j = 0; ok && j < L.kernels.size(); ++j) {
    for (auto [i, a] : llvm::enumerate(L.kernels[j].accesses))
      if (a.write && (a.mayWrite || perAccess[j][i].is_null()))
        ok = false;
    for (const Extra &e : extra[j])
      if (e.write)
        ok = false;
  }
  L.writesFixed = ok;
}

isl::set FactBuilder::mustWriteBytesBefore(unsigned kernel,
                                           unsigned base) const {
  // Bytes of physical base `base` that kernels before `kernel` must write in
  // iteration 0. A must-write's domain includes its affine guards.
  isl::set out;
  for (unsigned j = 0; j < kernel; ++j)
    for (auto [i, a] : llvm::enumerate(L.kernels[j].accesses)) {
      if (!a.write || a.mayWrite || perAccess[j][i].is_null())
        continue;
      Rel w{a.base, a.parity, perAccess[j][i], (int)i};
      if (physical(w, 0) == base)
        out = uniteAligned(out, at(w, 0).range());
    }
  return out;
}

LogicalResult FactBuilder::checkCarryReadback() {
  if (!L.carry.readback)
    return success();
  unsigned base = L.state[1];
  isl::set written = mustWriteBytesBefore(L.kernels.size(), base);
  std::string range = "{ " + baseTuple(base) + "[b] : 0 <= b < " +
                      std::to_string(L.carry.readback->bytes) + " }";
  if (!written.is_null() && subsetForAllParams(isl::set(ctx, range), written))
    return success();
  L.reject("the updated state does not supply every byte of the host readback");
  return failure();
}

void FactBuilder::replayability() {
  bool ok = true;
  for (unsigned j = 0; ok && j < L.kernels.size(); ++j) {
    for (const Rel &r : relationsOf(j, false)) {
      unsigned base = physical(r, 0);
      // The checkpoint saves version t's buffer, and invariants do not change.
      if (base == L.state[0] || L.roles[r.base] == BaseRole::Invariant)
        continue;
      isl::set bytes = at(r, 0).range();
      isl::set written = mustWriteBytesBefore(j, base);
      if (written.is_null() || !subsetForAllParams(bytes, written))
        ok = false;
    }
  }
  if (ok && L.readback && L.roles[L.readbackBase] != BaseRole::Invariant) {
    std::string s = "{ " + baseTuple(L.readbackBase) + "[b] : 0 <= b < " +
                    std::to_string(L.readbackBytes) + " }";
    isl::set written = mustWriteBytesBefore(L.kernels.size(), L.readbackBase);
    if (written.is_null() || !subsetForAllParams(isl::set(ctx, s), written))
      ok = false;
  }
  L.replayable = ok;
}

void FactBuilder::extraIterations() {
  auto key = [&](const Rel &r) {
    unsigned b = physical(r, 0);
    return L.roles[b] == BaseRole::State ? std::string("S") : baseTuple(b);
  };
  auto bytesOf = [&](const Rel &r) {
    return renameRange(r.rel, key(r)).range();
  };
  llvm::StringMap<isl::set> fixed;
  SmallVector<Rel> guarded;
  for (unsigned j = 0; j < L.kernels.size(); ++j) {
    for (auto [i, a] : llvm::enumerate(L.kernels[j].accesses)) {
      if (perAccess[j][i].is_null())
        continue;
      Rel r{a.base, a.parity, perAccess[j][i], (int)i};
      if (a.dataConditional) {
        guarded.push_back(r);
        continue;
      }
      std::string k = key(r);
      fixed[k] = uniteAligned(fixed[k], bytesOf(r));
    }
    for (const Extra &e : extra[j])
      guarded.push_back({e.base, parityOf(e.base), e.rel, -1});
  }
  bool ok = true;
  for (const Rel &r : guarded) {
    auto it = fixed.find(key(r));
    if (it == fixed.end() || it->second.is_null() ||
        !subsetForAllParams(bytesOf(r), it->second))
      ok = false;
  }
  L.extraIterationsSafe = ok;

  llvm::StringMap<isl::set> first;
  SmallVector<std::pair<Rel, bool>> all; // (relation, under a condition)
  for (unsigned j = 0; j < L.kernels.size(); ++j) {
    for (auto [i, a] : llvm::enumerate(L.kernels[j].accesses)) {
      if (perAccess[j][i].is_null())
        continue;
      Rel r{a.base, a.parity, perAccess[j][i], (int)i};
      all.push_back({r, a.dataConditional});
      if (!a.dataConditional) {
        std::string b = baseTuple(physical(r, 0));
        first[b] = uniteAligned(first[b], at(r, 0).range());
      }
    }
    for (const Extra &e : extra[j])
      all.push_back({{e.base, parityOf(e.base), e.rel, -1}, true});
  }
  auto within = [&](const Rel &r, unsigned t) {
    auto it = first.find(baseTuple(physical(r, t)));
    return it != first.end() && !it->second.is_null() &&
           subsetForAllParams(at(r, t).range(), it->second);
  };
  bool firstOk = true;
  for (auto &[r, conditional] : all)
    if (!within(r, 1) || (conditional && !within(r, 0)))
      firstOk = false;
  // The checkpoint copies bytes [lo, hi) of state buffer 0. An allocation is
  // contiguous, so the copy stays in bounds if iteration 0 touches bytes at
  // or below lo and at or above hi - 1 there.
  if (firstOk && L.hasState) {
    unsigned b = L.state[0];
    auto it = first.find(baseTuple(b));
    auto touched = it == first.end() || it->second.is_null()
                       ? std::nullopt
                       : dimBounds(it->second, 0);
    auto [lo, hi] = L.byteRange[b];
    if (!touched || touched->first > lo || touched->second < hi - 1)
      firstOk = false;
  }
  L.extraFirstSafe = firstOk;
}

void FactBuilder::byteRanges() {
  L.byteRange.assign(L.bases.size(), {INT64_MAX, INT64_MIN});
  auto add = [&](unsigned base, const isl::map &rel) {
    auto &r = L.byteRange[base];
    if (r.first == INT64_MIN)
      return;
    auto bounds = dimBounds(rel.range(), 0);
    if (!bounds) {
      r = {INT64_MIN, INT64_MAX};
      return;
    }
    r.first = std::min(r.first, bounds->first);
    r.second = std::max(r.second, bounds->second + 1);
  };
  for (unsigned j = 0; j < L.kernels.size(); ++j) {
    for (bool write : {false, true})
      for (const Rel &r : relationsOf(j, write)) {
        add(r.base, r.rel);
        // Over the loop, a state access touches both buffers.
        if (L.roles[r.base] == BaseRole::State)
          add(L.state[1 - r.parity], r.rel);
      }
  }
}

#endif // DISABLE_POLYMER

//===----------------------------------------------------------------------===//
// Recovery of one loop
//===----------------------------------------------------------------------===//

class Recovery {
public:
  Recovery(LoopInfo &L) : L(L) {}

  void run() {
    launches = collectLaunches(*loopBodyRegion(L.loop));
    for (auto w : launches)
      if (enclosingHostLoop(w) != L.loop)
        return L.reject("a kernel is launched in a loop nested in this one");
    if (launches.empty())
      return L.reject("no launch");
    if (auto f = dyn_cast<scf::ForOp>(L.loop);
        f && !f.getInductionVar().getType().isIndex())
      return L.reject("scf.for needs an index induction variable");

    if (auto w = dyn_cast<scf::WhileOp>(L.loop)) {
      if (failed(recoverDoWhile(w)))
        return;
    } else if (findGuard()) {
      if (failed(recoverGuarded()))
        return;
    } else if (failed(recoverFor())) {
      return;
    }
    if (!L.guarded && (failed(checkHostWork()) || failed(recoverExchange())))
      return;
    for (Kernel &k : L.kernels)
      if (failed(analyzeKernel(k)))
        return;
    for (unsigned b = 0; b < L.bases.size(); ++b) {
      if (L.roles[b] == BaseRole::State)
        continue;
      bool written = llvm::any_of(L.kernels, [&](const Kernel &k) {
        return llvm::any_of(k.accesses, [&](const Access &a) {
          return a.write && a.base == b;
        });
      });
      L.roles[b] = written ? BaseRole::Other : BaseRole::Invariant;
    }
    if (failed(recoverRelations()))
      return;
    recoverHostFacts();
    recoverSinks();
    // After iterations t = 0 .. T - 1 the state holds versions T and T - 1.
    L.observations.push_back({"version T after the loop", 0, 0});
    L.observations.push_back({"version T - 1 after the loop", 1, -1});
  }

private:
  LoopInfo &L;
  Value next, more;
  std::optional<ForLike> forLike;
  /// All launches in the loop body in program order (unroll * kernels).
  SmallVector<enzymexla::GPUWrapperOp> launches;
  /// For a loop guarded by a flag, the scf.if on the flag.
  scf::IfOp guardIf;
  /// The state pointers rotate through the loop's two iterator arguments.
  bool rotating = false;

  //===--------------------------------------------------------------------===//
  // Loop forms
  //===--------------------------------------------------------------------===//

  LogicalResult fail(const Twine &why) {
    L.reject(why);
    return failure();
  }

  LogicalResult recoverDoWhile(scf::WhileOp w) {
    L.form = LoopForm::DoWhile;
    Block &before = w.getBefore().front();
    Block &after = w.getAfter().front();
    auto yield = cast<scf::YieldOp>(after.getTerminator());
    if (after.getOperations().size() != 1 ||
        yield.getNumOperands() > after.getNumArguments())
      return fail("the loop's do-region does more than forward values");
    for (auto [i, v] : llvm::enumerate(yield.getOperands()))
      if (v != after.getArgument(i))
        return fail("the loop's do-region does more than forward values");
    if (before.getNumArguments() != 1)
      return fail("the loop carries values other than its counter");
    Value counter = before.getArgument(0);
    if (getConstInt(w.getInits()[0]) != 0)
      return fail("the loop counter does not start at 0");
    auto cond = w.getConditionOp();
    for (Operation *user : counter.getUsers())
      if (auto add = dyn_cast<arith::AddIOp>(user))
        if ((add.getLhs() == counter && getConstInt(add.getRhs()) == 1) ||
            (add.getRhs() == counter && getConstInt(add.getLhs()) == 1))
          next = add;
    if (!next || cond.getArgs().empty() || cond.getArgs()[0] != next)
      return fail("the loop does not step its counter by one");
    for (Operation *user : next.getUsers()) {
      auto cmp = dyn_cast<arith::CmpIOp>(user);
      if (!cmp || cmp.getLhs() != next)
        continue;
      if (cmp.getPredicate() != arith::CmpIPredicate::ne &&
          cmp.getPredicate() != arith::CmpIPredicate::ult)
        continue;
      Value tc = cmp.getRhs();
      if (w->isAncestor(tc.getParentRegion()->getParentOp()) &&
          !getConstInt(tc))
        continue;
      more = cmp;
      L.tripCount = tc;
    }
    if (!more)
      return fail("no comparison of the counter with a loop-invariant trip "
                  "count");

    collectErrorQueries(w.getBefore());
    Value condition = cond.getCondition();
    Builder b(w.getContext());
    auto scenario = [&](std::optional<bool> moreValue, int failing) {
      ScenarioEvaluator e = errorScenario(&w.getBefore(), failing);
      if (moreValue)
        e.env[more] = b.getBoolAttr(*moreValue);
      auto attr = dyn_cast_or_null<IntegerAttr>(e.eval(condition));
      return attr ? std::optional<bool>(!attr.getValue().isZero())
                  : std::nullopt;
    };
    if (scenario(true, -1) != std::optional<bool>(true) ||
        scenario(false, -1) != std::optional<bool>(false))
      return fail("the loop condition is not the counter test when no launch "
                  "fails");
    for (int i = 0; i < (int)L.errorQueries.size(); ++i)
      if (scenario(std::nullopt, i) != std::optional<bool>(false))
        return fail("the loop continues after a failed launch");

    auto readable = [&](LLVM::AddressOfOp g) { return isReadable(g); };
    for (int i = 0; i < (int)L.errorQueries.size(); ++i) {
      ScenarioEvaluator in = errorScenario(&w.getBefore(), i);
      ScenarioEvaluator after{w->getParentRegion(), {}, {}};
      for (auto [n, arg] : llvm::enumerate(cond.getArgs()))
        if (Attribute value = in.eval(arg))
          after.env[w.getResult(n)] = value;
      if (!errorPathEnds(w, after, readable))
        return fail("after a failed launch the program does more than "
                    "report the error and exit, so the error check cannot "
                    "move after the loop");
    }
    return success();
  }

  /// Whether the ops after `w` exit on every path in scenario `after` and pass
  /// a call no value derived from `w`, except the error code to error text.
  static bool errorPathEnds(scf::WhileOp w, ScenarioEvaluator &after,
                            function_ref<bool(LLVM::AddressOfOp)> readable) {
    DenseMap<Value, bool> memo;
    std::function<bool(Value, unsigned)> fromLoop = [&](Value v,
                                                        unsigned depth) {
      if (v.getDefiningOp() == w.getOperation())
        return true;
      Operation *def = v.getDefiningOp();
      if (!def || depth > 64)
        return false;
      Operation *top = w->getBlock()->findAncestorOpInBlock(*def);
      if (!top || !w->isBeforeInBlock(top))
        return false;
      auto it = memo.find(v);
      if (it != memo.end())
        return it->second;
      memo[v] = false;
      // Results depend on the operands of the op and of the ops in its regions.
      bool r = false;
      def->walk([&](Operation *x) {
        for (Value o : x->getOperands())
          if (fromLoop(o, depth + 1)) {
            r = true;
            return WalkResult::interrupt();
          }
        return WalkResult::advance();
      });
      memo[v] = r;
      return r;
    };
    auto fixed = [&](Value v) { return !fromLoop(v, 0); };
    auto isError = [&](Value v) {
      auto code = dyn_cast_or_null<IntegerAttr>(after.eval(v));
      return code && code.getValue().isOne();
    };
    auto decide = [&](Value c) -> std::optional<bool> {
      if (auto a = dyn_cast_or_null<IntegerAttr>(after.eval(c)))
        return !a.getValue().isZero();
      return std::nullopt;
    };
    DenseSet<Value> clean;
    ReportInputs in{fixed, isError, decide, readable};
    return errorPathOf(std::next(w->getIterator()), w->getBlock()->end(), clean,
                       in) == ErrorPath::Exits;
  }

  LogicalResult recoverFor() {
    L.form = LoopForm::For;
    forLike = ForLike::get(L.loop);
    if (!forLike)
      return fail("the loop does not step by one");
    if (!forLike->iterArgs.empty()) {
      auto yielded = forLike->yield->getOperands();
      if (forLike->iterArgs.size() != 2 ||
          !isa<LLVM::LLVMPointerType>(forLike->iterArgs[0].getType()) ||
          yielded[0] != forLike->iterArgs[1] ||
          yielded[1] != forLike->iterArgs[0])
        return fail("the loop carries values other than two exchanged "
                    "buffers");
      rotating = true;
    }
    collectErrorQueries(*loopBodyRegion(L.loop));
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Loops guarded by a flag
  //===--------------------------------------------------------------------===//

  /// Finds the frontend's form of a while loop with a data-dependent exit.
  bool findGuard() {
    auto f = ForLike::get(L.loop);
    if (!f)
      return false;
    for (auto [i, arg] : llvm::enumerate(f->iterArgs)) {
      if (!arg.getType().isInteger(1) || !matchPattern(f->inits[i], m_One()))
        continue;
      for (Operation *user : arg.getUsers()) {
        auto ifOp = dyn_cast<scf::IfOp>(user);
        if (!ifOp || ifOp.getCondition() != arg || ifOp->getBlock() != f->body)
          continue;
        if (llvm::all_of(launches, [&](enzymexla::GPUWrapperOp w) {
              return ifOp.getThenRegion().isAncestor(w->getParentRegion());
            })) {
          L.activeArg = i;
          guardIf = ifOp;
          return true;
        }
      }
    }
    return false;
  }

  /// The value of `v` when `flag` is true, through up to 8 selects on `flag`.
  Value whenActive(Value v, Value flag) {
    for (unsigned depth = 0; depth < 8; ++depth) {
      Operation *def = v.getDefiningOp();
      if (auto sel = dyn_cast_or_null<arith::SelectOp>(def)) {
        if (sel.getCondition() != flag)
          return v;
        v = sel.getTrueValue();
        continue;
      }
      if (auto sel = dyn_cast_or_null<LLVM::SelectOp>(def)) {
        if (sel.getCondition() != flag)
          return v;
        v = sel.getTrueValue();
        continue;
      }
      return v;
    }
    return v;
  }

  LogicalResult recoverGuarded() {
    L.form = LoopForm::For;
    L.guarded = true;
    forLike = ForLike::get(L.loop);
    scf::IfOp ifOp = guardIf;
    Value flag = forLike->iterArgs[L.activeArg];
    auto yielded = forLike->yield->getOperands();

    auto next = dyn_cast<OpResult>(yielded[L.activeArg]);
    if (!next || next.getOwner() != ifOp ||
        !matchPattern(ifOp.elseYield().getOperand(next.getResultNumber()),
                      m_Zero()))
      return fail("the loop flag is not the decision of the guarded body");

    for (Operation &op : forLike->body->without_terminator())
      if (&op != ifOp.getOperation() && !isComputation(&op))
        return fail("host work outside the guarded body: " +
                    op.getName().getStringRef());

    // A rewrite runs the flag-down iterations late, after other device work.
    std::string idle;
    ifOp.getElseRegion().walk([&](Operation *op) {
      if (isHostComputation(op))
        return WalkResult::advance();
      idle = op->getName().getStringRef().str();
      return WalkResult::interrupt();
    });
    if (!idle.empty())
      return fail("host work in an iteration that runs with the flag down: " +
                  idle);

    enzymexla::MemcpyOp readback;
    std::string bad;
    ifOp.getThenRegion().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<enzymexla::GPUWrapperOp>(op))
        return WalkResult::skip();
      if (auto copy = dyn_cast<enzymexla::MemcpyOp>(op)) {
        if (readback) {
          bad = "more than one copy in the guarded body";
          return WalkResult::interrupt();
        }
        readback = copy;
        return WalkResult::advance();
      }
      if (isa<affine::AffineLoadOp, memref::LoadOp>(op))
        return WalkResult::advance(); // checked below
      if (isHostComputation(op))
        return WalkResult::advance();
      bad = "host work in the guarded body: " + describeOp(op);
      return WalkResult::interrupt();
    });
    if (!bad.empty())
      return fail(bad);
    if (!readback)
      return fail("the guarded body reads no device value back");
    if (readback->getBlock() != ifOp.thenBlock() ||
        llvm::any_of(launches, [&](enzymexla::GPUWrapperOp launch) {
          return launch->getBlock() != ifOp.thenBlock() ||
                 !launch->isBeforeInBlock(readback);
        }))
      return fail(
          "all launches must execute before the readback in the active block");
    auto dstType = cast<MemRefType>(readback.getTarget().getType());
    auto srcView =
        readback.getSource().getDefiningOp<enzymexla::Pointer2MemrefOp>();
    auto size = getConstInt(readback.getSize());
    if (readback.getAsyncToken() || !readback.getAsyncDependencies().empty() ||
        dstType.getMemorySpaceAsInt() != 0 || !srcView || !size ||
        !isUnitStrideView(dstType) || !isUnitStrideView(srcView.getType()) ||
        !dstType.getElementType().isIntOrFloat() ||
        srcView.getType().getElementType() != dstType.getElementType() ||
        srcView.getType().getMemorySpaceAsInt() != 1 || *size <= 0 ||
        *size != (int64_t)dstType.getElementTypeBitWidth() / 8 ||
        L.loop->isAncestor(
            readback.getTarget().getParentRegion()->getParentOp()))
      return fail("the read back is not one element copied from a device "
                  "pointer to host memory outside the loop");
    Value srcBase = srcView.getSource();
    if (definedInBody(srcBase))
      return fail("the read back copies from a pointer chosen in the loop");
    ifOp.getThenRegion().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<enzymexla::GPUWrapperOp>(op))
        return WalkResult::skip();
      Value memref;
      if (auto ld = dyn_cast<affine::AffineLoadOp>(op))
        memref = ld.getMemRef();
      else if (auto ld = dyn_cast<memref::LoadOp>(op))
        memref = ld.getMemRef();
      else
        return WalkResult::advance();
      if (memref != readback.getTarget() ||
          op->getBlock() != readback->getBlock() ||
          !readback->isBeforeInBlock(op) || !loadsFirstElement(op))
        bad = "the guarded body loads host memory other than the value read "
              "back";
      return WalkResult::advance();
    });
    if (!bad.empty())
      return fail(bad);
    L.readback = readback;
    L.readbackPrivate = isPrivateSlot(readback.getTarget());
    L.readbackBytes = *size;

    llvm::SetVector<unsigned> used;
    for (auto w : launches) {
      llvm::SetVector<Value> read, written;
      basesOf(w, read, written);
      SmallVector<Value> both(read.begin(), read.end());
      both.append(written.begin(), written.end());
      for (Value v : both)
        for (auto [i, arg] : llvm::enumerate(forLike->iterArgs))
          if (v == arg)
            used.insert(i);
    }
    if (used.size() != 2)
      return fail("the kernels do not use two exchanged buffers");
    unsigned ia = used[0], ib = used[1];
    if (whenActive(yielded[ia], flag) != forLike->iterArgs[ib] ||
        whenActive(yielded[ib], flag) != forLike->iterArgs[ia])
      return fail("the buffers the kernels use are not exchanged by every "
                  "iteration that runs");
    if (failed(commitRotatingState(ia, ib)))
      return failure();
    L.readbackBase = baseIndex(srcBase);
    return success();
  }

  /// No kernel accesses `g`, so a rewrite's extra launches cannot change it.
  bool isReadable(LLVM::AddressOfOp g) {
    for (auto launch : launches) {
      WalkResult r = launch->walk([&](enzymexla::Pointer2MemrefOp view) {
        LLVM::AddressOfOp used = globalOf(view.getSource());
        if (used && used.getGlobalName() == g.getGlobalName())
          return WalkResult::interrupt();
        return WalkResult::advance();
      });
      if (r.wasInterrupted())
        return false;
    }
    return true;
  }

  void collectErrorQueries(Region &body) {
    body.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<enzymexla::GPUWrapperOp>(op))
        return WalkResult::skip();
      if (isErrorQuery(op))
        L.errorQueries.push_back(op);
      return WalkResult::advance();
    });
  }

  static bool hostValueOnly(Value v, Region &body) {
    SmallVector<Value> work = {v};
    llvm::SmallPtrSet<Operation *, 8> seen;
    while (!work.empty()) {
      Value x = work.pop_back_val();
      if (!body.isAncestor(x.getParentRegion()))
        continue;
      Operation *def = x.getDefiningOp();
      if (!def)
        continue; // an argument of the loop body or of a region in it
      if (!seen.insert(def).second)
        continue;
      if (def->getNumRegions() || !isMemoryEffectFree(def))
        return false;
      llvm::append_range(work, def->getOperands());
    }
    return true;
  }

  /// The (period, phase) of host op `op`, which runs after the iterations t
  /// with t % period == phase, if it is in the body block or the then-block
  /// of a test iv % p == r or (iv + 1) % p == r. `site` is the op of the body
  /// block that holds `op`.
  std::optional<std::pair<int64_t, int64_t>>
  periodicGuard(Operation *op, Operation *&site) const {
    site = op;
    if (op->getBlock() == forLike->body)
      return std::make_pair(int64_t(1), int64_t(0));
    // t % p == phase for a test of (t + shift) % p == r, shift 0 or 1.
    auto phaseOf = [](int64_t period, int64_t shift,
                      int64_t r) -> std::optional<std::pair<int64_t, int64_t>> {
      if (r < 0 || r >= period)
        return std::nullopt;
      int64_t phase = r - shift;
      return std::make_pair(period, phase < 0 ? phase + period : phase);
    };
    if (auto guard = dyn_cast<affine::AffineIfOp>(op->getParentOp())) {
      if (guard->getBlock() != forLike->body || guard.getNumResults() ||
          guard.hasElse() || op->getBlock() != guard.getThenBlock() ||
          guard.getNumOperands() != 1 || guard.getOperand(0) != forLike->iv)
        return std::nullopt;
      site = guard.getOperation();
      IntegerSet set = guard.getIntegerSet();
      if (set.getNumDims() != 1 || set.getNumSymbols() != 0 ||
          set.getNumConstraints() != 1 || !set.isEq(0))
        return std::nullopt;
      // (d0 + c) mod p + shift == 0, c 0 or 1.
      AffineExpr e = set.getConstraint(0),
                 d0 = getAffineDimExpr(0, L.loop->getContext());
      int64_t shift = 0;
      if (auto add = dyn_cast<AffineBinaryOpExpr>(e);
          add && add.getKind() == AffineExprKind::Add)
        if (auto c = dyn_cast<AffineConstantExpr>(add.getRHS())) {
          shift = c.getValue();
          e = add.getLHS();
        }
      auto mod = dyn_cast<AffineBinaryOpExpr>(e);
      if (!mod || mod.getKind() != AffineExprKind::Mod)
        return std::nullopt;
      auto p = dyn_cast<AffineConstantExpr>(mod.getRHS());
      if (!p || p.getValue() <= 0 || shift == INT64_MIN)
        return std::nullopt;
      int64_t period = p.getValue();
      if (mod.getLHS() == d0)
        return phaseOf(period, 0, -shift);
      if (mod.getLHS() == d0 + 1)
        return phaseOf(period, 1, -shift);
      return std::nullopt;
    }
    auto guard = op->getParentOfType<scf::IfOp>();
    if (!guard || guard->getBlock() != forLike->body ||
        op->getBlock() != guard.thenBlock())
      return std::nullopt;
    site = guard.getOperation();
    auto cmp = guard.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
      return std::nullopt;
    Value remainder = cmp.getLhs();
    auto expected = getConstInt(cmp.getRhs());
    if (!expected) {
      remainder = cmp.getRhs();
      expected = getConstInt(cmp.getLhs());
      if (!expected)
        return std::nullopt;
    }
    Value numerator;
    std::optional<int64_t> period;
    // For a power of two p, x & (p - 1) is x mod p for x >= 0, also on the
    // low bits of x cast to a narrower integer.
    bool lowBits = false;
    if (auto rem = remainder.getDefiningOp<arith::RemUIOp>()) {
      numerator = rem.getLhs();
      period = getConstInt(rem.getRhs());
    } else if (auto rem = remainder.getDefiningOp<arith::RemSIOp>()) {
      numerator = rem.getLhs();
      period = getConstInt(rem.getRhs());
    } else if (auto mask = remainder.getDefiningOp<arith::AndIOp>()) {
      numerator = mask.getLhs();
      std::optional<int64_t> m = getConstInt(mask.getRhs());
      if (!m) {
        numerator = mask.getRhs();
        m = getConstInt(mask.getLhs());
      }
      if (m && *m >= 0 && llvm::isPowerOf2_64(*m + 1)) {
        period = *m + 1;
        lowBits = true;
      }
    } else {
      return std::nullopt;
    }
    if (!period || *period <= 0)
      return std::nullopt;
    Value iv = forLike->iv;
    auto isIV = [&](Value v) {
      if (v == iv)
        return true;
      auto cast = v.getDefiningOp<arith::IndexCastOp>();
      return cast && cast.getIn() == iv &&
             (lowBits || cast.getType().getIntOrFloatBitWidth() >= 64);
    };
    auto isOne = [](Value v) {
      return getConstInt(v) == std::optional<int64_t>(1);
    };
    if (isIV(numerator))
      return phaseOf(*period, 0, *expected);
    if (auto add = numerator.getDefiningOp<arith::AddIOp>())
      if ((isIV(add.getLhs()) && isOne(add.getRhs())) ||
          (isIV(add.getRhs()) && isOne(add.getLhs())))
        return phaseOf(*period, 1, *expected);
    return std::nullopt;
  }

  LoopInfo::OutputWhen outputWhen(Operation *op, Region &body) const {
    LoopInfo::OutputWhen when;
    if (op->getParentRegion() == &body && body.hasOneBlock())
      return when;
    when.conditional = true;
    bool zeroBased = false;
    if (auto loop = dyn_cast<scf::ForOp>(L.loop))
      zeroBased = !loop.getUnsignedCmp() && getConstInt(loop.getLowerBound()) ==
                                                std::optional<int64_t>(0);
    else if (auto loop = dyn_cast<affine::AffineForOp>(L.loop))
      zeroBased =
          loop.hasConstantLowerBound() && loop.getConstantLowerBound() == 0;
    Operation *site = nullptr;
    if (forLike && zeroBased)
      if (auto periodic = periodicGuard(op, site)) {
        when.period = periodic->first;
        when.phase = periodic->second;
        when.conditional = false;
      }
    return when;
  }

  /// The period of `copy`, which must run when (t + 1) % period == 0.
  std::optional<int64_t> readbackPeriod(enzymexla::MemcpyOp copy,
                                        Operation *&site) const {
    auto when = periodicGuard(copy.getOperation(), site);
    if (!when || when->second != when->first - 1)
      return std::nullopt;
    return when->first;
  }

  LogicalResult recoverCarryReadback(enzymexla::MemcpyOp copy) {
    if (L.carry.readback)
      return fail("the loop has more than one intermediate host readback");
    if (L.loop->getParentOfType<async::ExecuteOp>())
      return fail("intermediate host readback needs launches on the default "
                  "stream");
    // The period test uses the IV, which must count logical iterations from 0.
    bool zeroBased = false;
    if (auto loop = dyn_cast<scf::ForOp>(L.loop))
      zeroBased = !loop.getUnsignedCmp() && getConstInt(loop.getLowerBound()) ==
                                                std::optional<int64_t>(0);
    else if (auto loop = dyn_cast<affine::AffineForOp>(L.loop))
      zeroBased =
          loop.hasConstantLowerBound() && loop.getConstantLowerBound() == 0;
    if (!zeroBased || !rotating)
      return fail("intermediate host readback needs a zero-based counted loop "
                  "with rotating state pointers");
    Operation *site = nullptr;
    auto period = readbackPeriod(copy, site);
    if (!period)
      return fail("the host readback is not at a fixed update period");
    if (llvm::any_of(launches, [&](enzymexla::GPUWrapperOp launch) {
          return launch->getBlock() != forLike->body ||
                 !launch->isBeforeInBlock(site);
        }))
      return fail("every launch must run before the host readback");

    auto src = copy.getSource().getDefiningOp<enzymexla::Pointer2MemrefOp>();
    auto dstType = dyn_cast<MemRefType>(copy.getTarget().getType());
    auto bytes = getConstInt(copy.getSize());
    if (copy.getAsyncToken() || !copy.getAsyncDependencies().empty() || !src ||
        src.getSource() != forLike->iterArgs[1] ||
        src.getType().getMemorySpaceAsInt() != 1 ||
        !isUnitStrideView(src.getType()) || !dstType ||
        dstType.getMemorySpaceAsInt() != 0 || !isUnitStrideView(dstType) ||
        !dstType.hasStaticShape() || !dstType.getElementType().isIntOrFloat() ||
        dstType.getElementType() != src.getType().getElementType() ||
        dstType.getElementTypeBitWidth() % 8 != 0 || !bytes || *bytes <= 0 ||
        definedInBody(copy.getTarget()) || !isPrivateSlot(copy.getTarget()))
      return fail("the host readback must synchronously copy a prefix of the "
                  "updated state to a private host stack slot");
    int64_t elementBytes = dstType.getElementTypeBitWidth() / 8;
    int64_t elements = 1 + (*bytes - 1) / elementBytes;
    if (elements > dstType.getDimSize(0) ||
        (!src.getType().isDynamicDim(0) &&
         elements > src.getType().getDimSize(0)))
      return fail("the host readback exceeds its source or destination view");
    L.carry.readback = CarryReadback{copy.getOperation(), *period, *bytes};
    return success();
  }

  LogicalResult checkHostWork() {
    Region *body = loopBodyRegion(L.loop);
    ScenarioEvaluator e = errorScenario(body, -1);
    // A rewrite runs the error path once, after the loop, so it must print
    // nothing the iteration computed but the error's text.
    auto fixed = [&](Value v) {
      return matchPattern(v, m_Constant()) || !definedInBody(v);
    };
    auto isError = [&](Value v) {
      Operation *def = v.getDefiningOp();
      return def && llvm::is_contained(L.errorQueries, def);
    };
    auto readable = [&](LLVM::AddressOfOp g) { return isReadable(g); };
    auto unknown = [](Value) { return std::optional<bool>(); };
    ReportInputs in{fixed, isError, unknown, readable};
    DenseMap<Region *, bool> reports;
    std::string bad;
    body->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<enzymexla::GPUWrapperOp>(op))
        return WalkResult::skip();
      if (isErrorQuery(op) || isHostComputation(op) ||
          isa<scf::ConditionOp, affine::AffineYieldOp>(op))
        return WalkResult::advance();
      // A readback in a result-free affine guard is checked at its copy.
      if (auto guard = dyn_cast<affine::AffineIfOp>(op);
          guard && !guard.getNumResults() && L.errorQueries.empty())
        return WalkResult::advance();
      if (auto copy = dyn_cast<enzymexla::MemcpyOp>(op);
          copy && L.errorQueries.empty())
        return failed(recoverCarryReadback(copy)) ? WalkResult::interrupt()
                                                  : WalkResult::advance();
      if (isHostOutput(op) && L.errorQueries.empty() &&
          llvm::all_of(op->getOperands(),
                       [&](Value v) { return hostValueOnly(v, *body); })) {
        L.hostOutputs.push_back(op);
        L.hostOutputWhen.push_back(outputWhen(op, *body));
        return WalkResult::advance();
      }
      Region *region = op->getParentRegion();
      if (e.executes(region) == std::optional<bool>(false)) {
        auto [it, first] = reports.try_emplace(region, false);
        if (first)
          it->second = reportsAndExits(*region, in);
        if (it->second)
          return WalkResult::skip();
        bad = "after a failed launch the loop body does more than report "
              "the error and exit";
        return WalkResult::interrupt();
      }
      bad =
          "host work in the loop body outside the launches: " + describeOp(op);
      return WalkResult::interrupt();
    });
    if (!bad.empty())
      return fail(bad);
    if (!L.supported())
      return failure();
    if (L.carry.readback && !L.hostOutputs.empty())
      return fail(
          "the loop mixes an intermediate host readback with host output");
    for (auto w : launches)
      if (e.executes(w->getParentRegion()) != std::optional<bool>(true))
        return fail("a launch does not run on every error-free iteration");
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Logical iterations and the state exchange
  //===--------------------------------------------------------------------===//

  unsigned baseIndex(Value v) {
    for (auto [i, b] : llvm::enumerate(L.bases))
      if (b == v)
        return i;
    L.bases.push_back(v);
    L.roles.push_back(BaseRole::Other);
    return L.bases.size() - 1;
  }

  void basesOf(enzymexla::GPUWrapperOp w, llvm::SetVector<Value> &read,
               llvm::SetVector<Value> &written) {
    w->walk([&](Operation *op) {
      if (!isa<affine::AffineLoadOp, affine::AffineStoreOp>(op))
        return;
      if (Value base = viewBase(accessMemref(op), w))
        (isa<affine::AffineStoreOp>(op) ? written : read).insert(base);
    });
  }

  LogicalResult recoverExchange() {
    if (rotating)
      return commitRotatingState(0, 1);

    // Otherwise the body runs the kernel sequence an even number of times,
    // with two base pointers exchanged between consecutive runs.
    unsigned n = launches.size();
    for (unsigned m = 1; 2 * m <= n; ++m) {
      if (n % (2 * m))
        continue;
      llvm::SetVector<Value> read, written;
      for (unsigned j = 0; j < m; ++j)
        basesOf(launches[j], read, written);
      for (Value q : written) {
        for (Value p : read) {
          if (p == q || written.contains(p) || definedInBody(p) ||
              definedInBody(q))
            continue;
          bool ok = true;
          for (unsigned i = 0; ok && i + m < n; ++i) {
            SwapEquivalence eq;
            eq.p = p;
            eq.q = q;
            ok = eq.ops(launches[i], launches[i + m]);
          }
          if (ok)
            return commitState(n / m, p, q, p, q);
        }
      }
    }
    return fail("the body does not exchange two buffers between runs of its "
                "kernel sequence");
  }

  LogicalResult commitState(int64_t unroll, Value init0, Value init1,
                            Value inBody0, Value inBody1) {
    L.unroll = unroll;
    for (unsigned j = 0; j < launches.size() / unroll; ++j)
      L.kernels.push_back({launches[j]});
    L.state[0] = baseIndex(init0);
    L.state[1] = baseIndex(init1);
    if (L.state[0] == L.state[1])
      return fail("the exchanged buffers start as the same pointer");
    L.roles[L.state[0]] = L.roles[L.state[1]] = BaseRole::State;
    L.hasState = true;
    L.stateValue[0] = inBody0;
    L.stateValue[1] = inBody1;
    return checkTemplateOperands();
  }

  LogicalResult commitRotatingState(unsigned a, unsigned b) {
    L.stateArg[0] = a;
    L.stateArg[1] = b;
    return commitState(1, forLike->inits[a], forLike->inits[b],
                       forLike->iterArgs[a], forLike->iterArgs[b]);
  }

  bool definedInBody(Value v) {
    return loopBodyRegion(L.loop)->isAncestor(v.getParentRegion());
  }

  /// Error query `failing` fails first (code 1), earlier ones return 0 and
  /// later ones are unknown. With a negative `failing`, all return 0.
  ScenarioEvaluator errorScenario(Region *body, int failing) {
    ScenarioEvaluator e{body, {}, {}};
    Builder b(L.loop->getContext());
    for (auto [i, q] : llvm::enumerate(L.errorQueries))
      if (failing < 0 || (int)i <= failing)
        e.queries[q] = b.getI32IntegerAttr((int)i == failing ? 1 : 0);
    return e;
  }

  LogicalResult checkTemplateOperands() {
    for (Kernel &k : L.kernels) {
      std::string bad;
      auto ok = [&](Value v) {
        if (!definedInBody(v))
          return true;
        if (k.launch->isAncestor(v.getParentRegion()->getParentOp()))
          return true;
        // Constants are re-created next to every new launch.
        if (Operation *def = v.getDefiningOp())
          if (def->hasTrait<OpTrait::ConstantLike>())
            return true;
        return v == L.stateValue[0] || v == L.stateValue[1];
      };
      for (Value d : k.launch.getBlockDims())
        if (!ok(d))
          bad = "a launch dimension is computed in the loop body";
      k.launch->walk([&](Operation *op) {
        for (Value v : op->getOperands())
          if (!ok(v))
            bad = "a kernel uses a value computed in the loop body";
      });
      if (!bad.empty())
        return fail(bad);
    }
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Kernels
  //===--------------------------------------------------------------------===//

  LogicalResult analyzeKernel(Kernel &k) {
    // Rewrites repartition the source IV space, which GPU register reads and
    // warp ops would not follow.
    WalkResult safe = k.launch->walk([&](Operation *op) {
      StringRef dialect = op->getName().getDialectNamespace();
      if (dialect == "gpu" || dialect == "nvvm" || dialect == "rocdl" ||
          dialect == "amdgpu" ||
          isa<LLVM::InlineAsmOp, LLVM::CallIntrinsicOp>(op)) {
        L.reject("a kernel uses a target-dependent operation: " +
                 op->getName().getStringRef());
        return WalkResult::interrupt();
      }
      if (L.guarded && op->getNumRegions() == 0 &&
          !op->hasTrait<OpTrait::IsTerminator>() && isMemoryEffectFree(op) &&
          !isSpeculatable(op) &&
          op->getName().getStringRef() !=
              "llvm.intr.experimental.noalias.scope.decl") {
        L.reject("a kernel uses an operation that cannot run speculatively: " +
                 op->getName().getStringRef());
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (safe.wasInterrupted())
      return failure();
    Block &body = k.launch.getRegion().front();
    for (Operation &op : body.without_terminator()) {
      if (auto par = dyn_cast<affine::AffineParallelOp>(op)) {
        if (k.par)
          return fail("a kernel body has more than one parallel loop");
        k.par = par;
        continue;
      }
      if (op.getNumRegions() || !isMemoryEffectFree(&op))
        return fail("a kernel body has " + op.getName().getStringRef() +
                    " outside its parallel loop");
    }
    if (!k.par)
      return fail("a kernel body is not a parallel loop");
    if (k.par.getNumResults())
      return fail("a kernel's parallel loop has reductions");
    for (AffineExpr lb : k.par.getLowerBoundsMap().getResults())
      if (auto c = dyn_cast<AffineConstantExpr>(lb); !c || c.getValue() != 0)
        return fail("a kernel's parallel loop does not start at 0");
    std::optional<SmallVector<int64_t, 8>> ranges = k.par.getConstantRanges();
    if (!ranges ||
        llvm::any_of(k.par.getSteps(), [](int64_t s) { return s != 1; }))
      return fail("a kernel's parallel loop has non-constant bounds");
    k.extents.assign(ranges->begin(), ranges->end());
    for (Value d : k.launch.getBlockDims()) {
      auto c = getConstInt(d);
      if (!c) {
        k.launchDims.clear();
        break;
      }
      k.launchDims.push_back(*c);
    }
    if (k.launchDims.size() == 6 && k.launchDims[1] > 1 &&
        k.extents[0] == k.launchDims[0] * k.launchDims[1] &&
        k.launchDims[2] == 1)
      k.planeRows = k.launchDims[0];

    std::string bad;
    k.par.getBody()->walk([&](Operation *op) {
      StringRef name = op->getName().getStringRef();
      if (name.contains("atomic")) {
        bad = "a kernel uses atomics";
        return WalkResult::interrupt();
      }
      if (auto ld = dyn_cast<affine::AffineLoadOp>(op))
        return addAccess(k, op, ld.getMemRef(), ld.getAffineMap(),
                         ld.getMapOperands(), false, bad);
      if (auto st = dyn_cast<affine::AffineStoreOp>(op))
        return addAccess(k, op, st.getMemRef(), st.getAffineMap(),
                         st.getMapOperands(), true, bad);
      if (isa<memref::LoadOp, memref::StoreOp, LLVM::LoadOp, LLVM::StoreOp,
              affine::AffineVectorLoadOp, affine::AffineVectorStoreOp>(op)) {
        bad = "a kernel has a non-affine memory access (" + name.str() + ")";
        return WalkResult::interrupt();
      }
      if (isa<enzymexla::Pointer2MemrefOp, scf::IfOp, scf::YieldOp,
              affine::AffineYieldOp>(op) ||
          name == "llvm.intr.experimental.noalias.scope.decl")
        return WalkResult::advance();
      if (op->getNumRegions() == 0 && isMemoryEffectFree(op))
        return WalkResult::advance();
      if (k.pointwise) {
        k.pointwise = false;
        k.notPointwise = name.str();
      }
      if (isa<enzymexla::BarrierOp, affine::AffineParallelOp,
              affine::AffineForOp, affine::AffineIfOp, scf::ForOp,
              memref::AllocaOp>(op))
        return WalkResult::advance();
      bad = "a kernel has " + name.str() +
            ", whose effects LoopSeam does not model";
      return WalkResult::interrupt();
    });
    if (!bad.empty())
      return fail(bad);
    if (k.accesses.empty())
      return fail("a kernel accesses no memory");
    DenseMap<Operation *, double> inner;
    inner[k.par.getOperation()] = 1;
    k.ops = 0;
    k.par.getBody()->walk<WalkOrder::PreOrder>([&](Operation *op) {
      double runs = inner.lookup(op->getParentOp());
      k.ops += runs;
      if (op->getNumRegions() == 0)
        return;
      if (isa<affine::AffineForOp>(op))
        runs *= loopSteps(op, 0, k);
      else if (auto par = dyn_cast<affine::AffineParallelOp>(op))
        for (unsigned d = 0; d < par.getNumDims(); ++d)
          runs *= loopSteps(op, d, k);
      inner[op] = runs;
    });
    return success();
  }

  /// The affine loop in `k` around `op` with IV `v`, and the IV's dimension.
  static std::optional<std::pair<Operation *, unsigned>>
  nestedLoopOf(Kernel &k, Operation *op, Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg)
      return std::nullopt;
    Operation *owner = arg.getOwner()->getParentOp();
    if (!owner || owner == k.par.getOperation() ||
        !owner->isProperAncestor(op) || !k.par->isProperAncestor(owner))
      return std::nullopt;
    if (auto f = dyn_cast<affine::AffineForOp>(owner))
      if (v == f.getInductionVar())
        return std::make_pair(owner, 0u);
    if (auto par = dyn_cast<affine::AffineParallelOp>(owner))
      if (arg.getArgNumber() < par.getNumDims())
        return std::make_pair(owner, arg.getArgNumber());
    return std::nullopt;
  }

  WalkResult addAccess(Kernel &k, Operation *op, Value memref, AffineMap map,
                       ValueRange operands, bool write, std::string &bad) {
    Value base = viewBase(memref, k.launch);
    if (!base) {
      bad = "a kernel accesses memory that is not a view of a pointer "
            "defined outside it";
      return WalkResult::interrupt();
    }
    auto type = cast<MemRefType>(memref.getType());
    if (!isUnitStrideView(type) || map.getNumResults() != 1 ||
        !type.getElementType().isIntOrFloat() ||
        type.getElementTypeBitWidth() % 8) {
      bad = "a kernel accesses memory through an unsupported view";
      return WalkResult::interrupt();
    }
    Access a;
    a.op = op;
    a.write = write;
    a.elemType = type.getElementType();
    a.elemBytes = type.getElementTypeBitWidth() / 8;
    a.conditional = op->getParentOp() != k.par.getOperation();
    for (Operation *p = op->getParentOp(); p && p != k.par.getOperation();
         p = p->getParentOp())
      if (!isa<affine::AffineForOp, affine::AffineParallelOp,
               affine::AffineIfOp>(p))
        a.dataConditional = true;
    if (base == L.stateValue[0] || base == L.stateValue[1]) {
      a.parity = base == L.stateValue[0] ? 0 : 1;
      a.base = L.state[a.parity];
    } else {
      if (definedInBody(base)) {
        bad = "a kernel accesses a buffer chosen in the loop body";
        return WalkResult::interrupt();
      }
      // When the buffers rotate through iterator arguments, the initial
      // pointers name one fixed buffer, while the state model alternates.
      if (L.stateArg[0] &&
          (base == L.bases[L.state[0]] || base == L.bases[L.state[1]])) {
        bad = "a kernel accesses an exchanged buffer through its initial "
              "pointer instead of the iterator argument";
        return WalkResult::interrupt();
      }
      a.base = baseIndex(base);
    }
    for (Operation *p = op->getParentOp(); p && p != k.par.getOperation();
         p = p->getParentOp()) {
      if (isa<affine::AffineForOp>(p))
        a.runs *= loopSteps(p, 0, k);
      else if (auto par = dyn_cast<affine::AffineParallelOp>(p))
        for (unsigned d = 0; d < par.getNumDims(); ++d)
          a.runs *= loopSteps(p, d, k);
    }
    SmallVector<int64_t> coeffs(map.getNumInputs(), 0);
    int64_t cst = 0;
    a.coeff.assign(k.extents.size(), 0);
    a.linear =
        succeeded(linearize(map.getResult(0), map.getNumDims(), coeffs, cst));
    bool nestedLinear = a.linear;
    SmallVector<Value> nestedIVs;
    if (a.linear) {
      auto ivs = k.par.getIVs();
      for (auto [i, operand] : llvm::enumerate(operands)) {
        if (!coeffs[i])
          continue;
        auto it = llvm::find(ivs, operand);
        if (it != ivs.end()) {
          a.coeff[it - ivs.begin()] += coeffs[i] * a.elemBytes;
          continue;
        }
        if (auto c = getConstInt(operand)) {
          cst += coeffs[i] * *c;
          continue;
        }
        a.linear = false;
        std::optional<std::pair<Operation *, unsigned>> loop =
            nestedLoopOf(k, op, operand);
        if (!loop) {
          nestedLinear = false;
          continue;
        }
        auto at = llvm::find(nestedIVs, operand);
        if (at != nestedIVs.end()) {
          a.nested[at - nestedIVs.begin()].first += coeffs[i] * a.elemBytes;
          continue;
        }
        nestedIVs.push_back(operand);
        a.nested.push_back(
            {coeffs[i] * a.elemBytes, loopSteps(loop->first, loop->second, k)});
      }
      a.cst = cst * a.elemBytes;
    }
    if (!a.linear && nestedLinear && !a.nested.empty()) {
      a.nestedCoeff.assign(a.coeff.begin(), a.coeff.end());
      a.nestedCst = a.cst;
    } else {
      a.nested.clear();
    }
    if (!a.linear)
      a.coeff.clear();
    k.accesses.push_back(a);
    return WalkResult::advance();
  }

  //===--------------------------------------------------------------------===//
  // Relations and host facts
  //===--------------------------------------------------------------------===//

  LogicalResult recoverRelations() {
#ifdef DISABLE_POLYMER
    return fail("built without Polymer, which provides the access relations");
#else
    // Clone one logical iteration into a temporary wrapper so Polymer uses
    // a shared context. Omit alias-scope declarations it cannot model.
    OpBuilder b(launches.front());
    auto temp = enzymexla::GPUWrapperOp::create(b, L.loop->getLoc());
    SmallVector<DenseMap<Operation *, Operation *>> cloneToOrig(
        L.kernels.size());
    OpBuilder inner(temp.getRegion().front().getTerminator());
    for (auto [j, k] : llvm::enumerate(L.kernels)) {
      IRMapping map;
      for (Operation &op : k.launch.getRegion().front().without_terminator()) {
        Operation *clone = inner.clone(op, map);
        SmallVector<Operation *> origOps, cloneOps;
        op.walk<WalkOrder::PreOrder>(
            [&](Operation *o) { origOps.push_back(o); });
        clone->walk<WalkOrder::PreOrder>(
            [&](Operation *o) { cloneOps.push_back(o); });
        for (auto [o, c] : llvm::zip(origOps, cloneOps))
          cloneToOrig[j][c] = o;
      }
    }
    SmallVector<Operation *> decls;
    temp->walk([&](Operation *op) {
      if (op->getName().getStringRef() ==
          "llvm.intr.experimental.noalias.scope.decl")
        decls.push_back(op);
    });
    for (Operation *op : decls)
      op->erase();

    LogicalResult result = success();
    {
      std::unique_ptr<polymer::IslScop> scop = polymer::createIslFromFuncOp(
          temp, /*allowScfIfConditionalWritesAsMay=*/true);
      if (!scop) {
        L.reject("Polymer cannot model the kernels");
        result = failure();
      } else {
        // `fb`'s isl objects must die before the scop, the scop before `temp`.
        FactBuilder fb(L, *scop);
        if (failed(fb.collect(cloneToOrig)) || failed(fb.dependences()) ||
            failed(fb.checkCarryReadback())) {
          result = failure();
        } else {
          fb.readSources();
          fb.injectivity();
          fb.fixedWrites();
          fb.byteRanges();
          fb.replayability();
          fb.extraIterations();
        }
      }
    }
    temp->erase();
    return result;
#endif
  }

  static bool isNoAliasArg(Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg)
      return false;
    auto fn = dyn_cast<FunctionOpInterface>(arg.getOwner()->getParentOp());
    if (!fn || arg.getOwner() != &fn.getFunctionBody().front())
      return false;
    return (bool)fn.getArgAttr(arg.getArgNumber(),
                               LLVM::LLVMDialect::getNoAliasAttrName());
  }

  void recoverSinks() {
    unsigned m = L.kernels.size();
    L.sinkBegin = m;
    int64_t rows = L.kernels[0].extents[0];
    auto unbounded = [](const Dependence &d) {
      return d.minOuter <= INT64_MIN / 8 || d.maxOuter >= INT64_MAX / 8;
    };
    for (unsigned j = 1; j < m && L.sinkBegin == m; ++j) {
      if (L.kernels[j].extents[0] != rows)
        L.sinkBegin = j;
      for (const Dependence &d : L.deps)
        if (std::max(d.producerKernel, d.consumerKernel) == j &&
            d.producerKernel != d.consumerKernel && unbounded(d))
          L.sinkBegin = j;
    }
    auto addPrivate = [&](unsigned base) {
      if (!llvm::is_contained(L.privateBases, base))
        L.privateBases.push_back(base);
    };
    if (L.guarded && L.readback)
      addPrivate(L.readbackBase);
    if (L.sinkBegin == m)
      return;
    auto giveUp = [&](const Twine &why) {
      L.sinksWhyNot = why.str();
      L.sinkBegin = m;
      L.privateBases.clear();
      if (L.guarded && L.readback)
        addPrivate(L.readbackBase);
    };
    SmallVector<bool> sinkWrites(L.bases.size(), false);
    for (unsigned j = L.sinkBegin; j < m; ++j)
      for (const Access &a : L.kernels[j].accesses) {
        BaseRole role = L.roles[a.base];
        if (role == BaseRole::State)
          return giveUp("kernel " + Twine(j) +
                        " cannot run over the slabs and uses the state");
        if (role == BaseRole::Other) {
          addPrivate(a.base);
          if (a.write)
            sinkWrites[a.base] = true;
        }
      }
    for (unsigned j = 0; j < L.sinkBegin; ++j)
      for (const Access &a : L.kernels[j].accesses)
        if (sinkWrites[a.base])
          return giveUp("kernel " + Twine(j) + " uses base " + Twine(a.base) +
                        ", which a kernel after it writes over the whole "
                        "domain");
    for (unsigned base : L.privateBases) {
      std::optional<int64_t> bytes = L.rangeBytes(base);
      if (!bytes)
        return giveUp("the bytes of base " + Twine(base) +
                      " a step uses are not bounded");
      if (*bytes == 0)
        return giveUp("no kernel of a step touches base " + Twine(base));
    }
  }

  void recoverHostFacts() {
    // Distinct no-alias arguments do not overlap. Others need a run-time check.
    bool proven = true;
    for (unsigned a = 0; a < L.bases.size(); ++a)
      for (unsigned b = a + 1; b < L.bases.size(); ++b)
        if (!isNoAliasArg(L.bases[a]) || !isNoAliasArg(L.bases[b]))
          proven = false;
    L.disjointProven = proven;
    if (!proven)
      for (auto [i, r] : llvm::enumerate(L.byteRange))
        if (r.first == INT64_MIN || r.second == INT64_MAX || r.first > r.second)
          L.reject("cannot bound the bytes base " + Twine(i) +
                   " is touched over, for the run-time disjointness check");
  }
};

} // namespace

double mlir::enzyme::loopseam::loopSteps(Operation *loop, unsigned dim,
                                         const Kernel &k) {
  AffineMap lb, ub;
  SmallVector<Value> lbOperands, ubOperands;
  int64_t step = 1;
  if (auto f = dyn_cast<affine::AffineForOp>(loop)) {
    lb = f.getLowerBoundMap();
    ub = f.getUpperBoundMap();
    lbOperands = llvm::to_vector(f.getLowerBoundOperands());
    ubOperands = llvm::to_vector(f.getUpperBoundOperands());
    step = f.getStepAsInt();
  } else if (auto par = dyn_cast<affine::AffineParallelOp>(loop)) {
    if (dim >= par.getNumDims())
      return 1;
    lb = par.getLowerBoundMap(dim);
    ub = par.getUpperBoundMap(dim);
    lbOperands = llvm::to_vector(par.getLowerBoundsOperands());
    ubOperands = llvm::to_vector(par.getUpperBoundsOperands());
    step = par.getSteps()[dim];
  } else {
    return 1;
  }
  if (step <= 0)
    return 1;
  affine::AffineParallelOp kernelPar = k.par;
  auto ivs = kernelPar.getIVs();
  SmallVector<Value> vars;
  DenseMap<Value, std::pair<int64_t, int64_t>> ranges;
  for (Value v : llvm::concat<Value>(lbOperands, ubOperands)) {
    if (ranges.count(v))
      continue;
    if (std::optional<int64_t> c = getConstInt(v)) {
      ranges[v] = {*c, *c};
      continue;
    }
    auto it = llvm::find(ivs, v);
    unsigned d = it - ivs.begin();
    if (it == ivs.end() || d >= k.extents.size() || k.extents[d] <= 0)
      return 1;
    ranges[v] = {0, k.extents[d] - 1};
    vars.push_back(v);
  }
  if (vars.size() > 8)
    return 1;
  MLIRContext *ctx = loop->getContext();
  DenseMap<Value, int64_t> at;
  auto bound = [&](AffineMap map, ArrayRef<Value> operands,
                   bool lower) -> std::optional<int64_t> {
    SmallVector<Attribute> constants;
    for (Value v : operands)
      constants.push_back(IntegerAttr::get(IndexType::get(ctx), at[v]));
    SmallVector<Attribute> results;
    if (failed(map.constantFold(constants, results)) || results.empty())
      return std::nullopt;
    int64_t best = lower ? INT64_MIN : INT64_MAX;
    for (Attribute r : results) {
      auto i = dyn_cast_or_null<IntegerAttr>(r);
      if (!i)
        return std::nullopt;
      best = lower ? std::max(best, i.getInt()) : std::min(best, i.getInt());
    }
    return best;
  };
  double sum = 0;
  int64_t corners = int64_t(1) << vars.size();
  for (int64_t c = 0; c < corners; ++c) {
    for (auto [i, v] : llvm::enumerate(vars))
      at[v] = (c >> i) & 1 ? ranges[v].second : ranges[v].first;
    for (Value v : llvm::concat<Value>(lbOperands, ubOperands))
      if (!llvm::is_contained(vars, v))
        at[v] = ranges[v].first;
    std::optional<int64_t> lo = bound(lb, lbOperands, true);
    std::optional<int64_t> hi = bound(ub, ubOperands, false);
    if (!lo || !hi)
      return 1;
    if (*hi > *lo)
      sum += (double)((*hi - *lo + step - 1) / step);
  }
  return sum / corners;
}

std::optional<int64_t> LoopInfo::rangeBytes(unsigned base) const {
  if (base >= byteRange.size())
    return std::nullopt;
  auto [lo, hi] = byteRange[base];
  if (lo == INT64_MIN || hi == INT64_MAX)
    return std::nullopt;
  if (lo >= hi)
    return 0;
  return llvm::checkedSub(hi, lo);
}

//===----------------------------------------------------------------------===//
// Entry points
//===----------------------------------------------------------------------===//

SmallVector<LoopSite> mlir::enzyme::loopseam::findLoops(ModuleOp module) {
  SmallVector<LoopSite> sites;
  module->walk([&](FunctionOpInterface fn) {
    if (fn.isExternal())
      return;
    llvm::SetVector<Operation *> candidates;
    fn->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (auto w = dyn_cast<enzymexla::GPUWrapperOp>(op)) {
        if (Operation *loop = enclosingHostLoop(w))
          candidates.insert(loop);
        return WalkResult::skip();
      }
      return WalkResult::advance();
    });
    unsigned index = 0;
    for (Operation *loop : candidates)
      sites.push_back({loop, fn.getOperation(), index++});
  });
  return sites;
}

std::unique_ptr<LoopInfo>
mlir::enzyme::loopseam::recoverLoop(const LoopSite &site) {
  auto L = std::make_unique<LoopInfo>();
  L->loop = site.loop;
  L->func = site.func;
  L->indexInFunc = site.indexInFunc;
  Recovery(*L).run();
  buildSourceModel(*L);
  return L;
}

SmallVector<std::unique_ptr<LoopInfo>>
mlir::enzyme::loopseam::recoverLoops(ModuleOp module) {
  SmallVector<std::unique_ptr<LoopInfo>> loops;
  for (const LoopSite &site : findLoops(module))
    loops.push_back(recoverLoop(site));
  return loops;
}

//===----------------------------------------------------------------------===//
// Printing
//===----------------------------------------------------------------------===//

static std::string describeValue(Value v) {
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    Operation *owner = arg.getOwner()->getParentOp();
    if (isa<FunctionOpInterface>(owner))
      return "argument " + std::to_string(arg.getArgNumber());
    return "block argument " + std::to_string(arg.getArgNumber()) + " of " +
           owner->getName().getStringRef().str();
  }
  if (auto c = getConstInt(v))
    return "constant " + std::to_string(*c);
  return "result of " + v.getDefiningOp()->getName().getStringRef().str();
}

static void printList(raw_ostream &os, ArrayRef<int64_t> v) {
  os << "[";
  llvm::interleaveComma(v, os);
  os << "]";
}

void mlir::enzyme::loopseam::printLoopInfo(const LoopInfo &L, raw_ostream &os) {
  StringRef fname = cast<SymbolOpInterface>(L.func).getName();
  os << "loop-seam: @" << fname << " loop " << L.indexInFunc << " ("
     << L.loop->getName() << ")\n";
  if (!L.supported()) {
    for (const std::string &r : L.rejections)
      os << "  rejected: " << r << "\n";
    return;
  }
  os << "  form: " << (L.form == LoopForm::DoWhile ? "do-while" : "for")
     << ", logical iterations per host iteration: " << L.unroll << "\n";
  if (L.tripCount)
    os << "  trip count: " << describeValue(L.tripCount) << "\n";
  os << "  error checks: " << L.errorQueries.size();
  if (!L.errorQueries.empty())
    os << " (" << *cast<LLVM::CallOp>(L.errorQueries.back()).getCallee()
       << "), deferred to the end";
  os << "\n";
  if (!L.hostOutputs.empty())
    os << "  host output: " << L.hostOutputs.size()
       << " call(s), run again in order after the rewritten loop\n";
  if (L.guarded)
    os << "  runs while a decision holds: " << L.readbackBytes
       << " bytes of base " << L.readbackBase << " read back every iteration\n";
  if (const auto &use = L.carry.readback)
    os << "  carry use: host readback of the updated state (" << use->bytes
       << " bytes), every " << use->period << " logical iterations\n";
  os << "  state: buffer 0 = " << describeValue(L.bases[L.state[0]])
     << ", buffer 1 = " << describeValue(L.bases[L.state[1]]) << "\n";
  for (auto [i, b] : llvm::enumerate(L.bases))
    if (L.roles[i] != BaseRole::State)
      os << "  base " << i << ": " << describeValue(b) << ", "
         << (L.roles[i] == BaseRole::Invariant ? "invariant" : "other") << "\n";
  for (auto [j, k] : llvm::enumerate(L.kernels)) {
    os << "  kernel " << j << ": domain ";
    printList(os, k.extents);
    if (k.launchDims.size() == 6)
      os << ", launch (" << k.launchDims[0] << ", " << k.launchDims[1] << ", "
         << k.launchDims[2] << ") x (" << k.launchDims[3] << ", "
         << k.launchDims[4] << ", " << k.launchDims[5] << ")";
    if (k.planeRows)
      os << ", plane rows " << k.planeRows;
    os << (k.pointwise ? ", pointwise"
                       : ", not pointwise (" + k.notPointwise + ")");
    if (!k.pointwise)
      os << ", " << llvm::format("%.6g", k.ops)
         << " operations per instance with its loops";
    os << "\n";
    for (const Access &a : k.accesses) {
      os << "    " << (a.write ? "write " : "read ");
      if (L.roles[a.base] == BaseRole::State)
        os << (a.parity ? "state[t+1]" : "state[t]");
      else
        os << "base " << a.base;
      os << " " << a.elemType;
      if (a.linear) {
        os << " bytes =";
        for (auto [d, c] : llvm::enumerate(a.coeff))
          if (c)
            os << " " << c << "*i" << d << " +";
        os << " " << a.cst;
      } else if (!a.nested.empty()) {
        os << " (not linear; with its loops, bytes =";
        for (auto [d, c] : llvm::enumerate(a.nestedCoeff))
          if (c)
            os << " " << c << "*i" << d << " +";
        for (auto [d, n] : llvm::enumerate(a.nested))
          os << " " << n.first << "*j" << d << " +";
        os << " " << a.nestedCst << ", j over";
        for (auto [d, n] : llvm::enumerate(a.nested))
          os << (d ? ", " : " ") << llvm::format("%.6g", n.second);
        os << " steps)";
      } else {
        os << " (not linear)";
      }
      if (a.conditional)
        os << " conditional";
      if (a.runs != 1)
        os << ", runs " << llvm::format("%.6g", a.runs)
           << " times per instance";
      os << "\n";
    }
  }
  for (const Dependence &d : L.deps) {
    static const char *kinds[] = {"flow", "anti", "output"};
    os << "  " << kinds[d.kind] << " kernel " << d.producerKernel
       << " -> kernel " << d.consumerKernel << ", distance " << d.distance;
    if (d.minOuter == INT64_MIN / 4 || d.maxOuter == INT64_MAX / 4)
      os << ", outer offsets unknown";
    else
      os << ", outer offsets [" << d.minOuter << ", " << d.maxOuter << "]";
    if (d.translationsExact)
      os << ", " << d.translations.size() << " translations";
    os << "\n";
  }
  if (!L.carry.reads.empty()) {
    unsigned fwd = 0, unwritten = 0, ambiguous = 0;
    for (const ReadSource &s : L.carry.reads) {
      if (s.ambiguous)
        ++ambiguous;
      else if (s.write)
        ++fwd;
      else
        ++unwritten;
    }
    os << "  state reads: " << fwd << " from a write one iteration back, "
       << unwritten << " of slots no iteration writes, " << ambiguous
       << " not forwardable\n";
    os << "  radius: ";
    printList(os, L.radius);
    if (!L.kernels.empty() && L.kernels[0].planeRows) {
      os << ", in cells ";
      SmallVector<int64_t> cells(cellExtents(L.kernels[0]).size(), 0);
      for (const ReadSource &s : L.carry.reads)
        if (s.write) {
          auto c = cellOffset(L.kernels[0], s.offset.offset);
          for (auto [i, v] : llvm::enumerate(c))
            cells[i] = std::max(cells[i], std::abs(v));
        }
      printList(os, cells);
    }
    os << "\n";
  }
  os << "  state writes injective and unconditional: "
     << (L.writesInjective ? "yes" : "no") << "\n";
  os << "  replayable from a checkpoint of the buffer holding version t: "
     << (L.replayable ? "yes" : "no") << "\n";
  os << "  writes the same bytes every iteration: "
     << (L.writesFixed ? "yes" : "no") << "\n";
  if (L.guarded) {
    os << "  an iteration past the exit touches only memory the source "
          "touches: "
       << (L.extraIterationsSafe ? "yes" : "no") << "\n";
    os << "  the first band touches only memory iteration 0 touches: "
       << (L.extraFirstSafe ? "yes" : "no, it waits for the first decision")
       << "\n";
    os << "  read back into a private stack slot: "
       << (L.readbackPrivate ? "yes" : "no") << "\n";
  }
  for (auto [i, r] : llvm::enumerate(L.byteRange))
    os << "  bytes of base " << i << ": [" << r.first << ", " << r.second
       << ")\n";
  os << "  bases disjoint: "
     << (L.disjointProven ? "proven" : "checked at run time") << "\n";
  if (L.sinkBegin < L.kernels.size())
    os << "  kernels " << L.sinkBegin << " to " << L.kernels.size() - 1
       << " run after the slabs of a step, over the whole domain\n";
  else if (!L.sinksWhyNot.empty())
    os << "  no kernels after the slabs: " << L.sinksWhyNot << "\n";
  if (!L.privateBases.empty()) {
    os << "  private to a step:";
    for (unsigned b : L.privateBases)
      os << " base " << b;
    os << "\n";
  }
  for (const Observation &o : L.observations)
    os << "  observation: " << o.what << "\n";
}
