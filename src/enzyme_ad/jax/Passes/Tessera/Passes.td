#ifndef ENZYME_AD_JAX_TESSERA_PASSES
#define ENZYME_AD_JAX_TESSERA_PASSES

include "mlir/Pass/PassBase.td"
include "mlir/Interfaces/FunctionInterfaces.td"

def LiftTesseraAnnotationsPass : Pass<"lift-tessera-annotations", "ModuleOp"> {
  let summary = "Extracts tessera_op and tessera_optimize annotations from LLVM global annotations; adds MLIR tessera_op string attributes and optimization rules";
  let description = [{
    This pass finds tessera_op annotations in the LLVM global annotations and turns them MLIR tessera_op attributes on the appropriate function. It also finds tessera_optimize annotations and collects all of the rule strings into a vector which it stores as a module attribute.

    A function annotated `tessera_no_rewrite` gets a `tessera.no_rewrite` attribute, which keeps tessera-apply-pdl from rewriting anything in its body. The pipeline inlines before this pass runs, so such a function must also be noinline.

    A frontend passes the tessera attributes on as they were written, with only what it alone knows added, and every check and every reading of tessera's syntax is made here: the annotation formats are listed at the top of LiftTesseraAnnotations.cpp. A parameter is named as `tessera_params=this,A,M` names it, or by position. A malformed annotation is left out with a warning that says where in the source it was written.

    The `tessera_arg_types=` of a tessera op names, for each argument position, a global whose type is that of the value behind the argument. It becomes `tessera.arg_types` on the function, which llvm-to-tessera lifts arguments as, and the globals are erased. The rules' `tessera_name=MAT_SPD=5` entries give the C names a rule may use their values, which are put in place of each name the rule's left-hand side does not bind.

    `tessera_guarantees=SPD` / `tessera_guarantees=SPD(M)`, `tessera_assumes=SPD(M)` and `tessera_preserves=SPD(M)`: what is always true goes on the definition: a guarantee as `tessera.guarantees = ["SPD"]`, on the result, on the sret parameter of a function returning through one, or on the argument its tessera_op marks val=out or val=inout; an assumption as `tessera.assumes = ["SPD"]` on the parameter. A guarantee on a pointer parameter the function takes as it is (no tessera_op, or one leaving it unmarked) is about the object the pointer is a handle to, and goes on the parameter as `tessera.establishes = ["SPD"]`. `tessera_unchanged=A` (or the older `tessera_keeps=A` or `tessera_readonly=A`) becomes a unit `tessera.unchanged` on the pointer parameter: the function changes no property of the object, nor of anything it holds, though it may write it. `tessera_noescape=A`, which the frontend adds for a parameter marked `__attribute__((noescape))`, becomes a unit `tessera.noescape` on the pointer parameter: the function holds on to no pointer to the object, nor into it, once it returns. A guarantee may hold only under a condition in rule syntax over the parameters, `tessera_guarantees=SPD(C) if FullColumnRank(A) && A == B`; it becomes an entry on the function, with the argument or C value each name stands for: of `tessera.conditional_establishes` for a guarantee about a handle parameter's object, or of `tessera.conditional_guarantees` for one about a value the function returns or writes. A preserves is short for the guarantee whose condition is itself: `tessera_preserves=sorted(this)` is `tessera_guarantees=sorted(this) if sorted(this)`. tessera-propagate-properties turns these into facts on call arguments.
  }];
  let dependentDialects = [
    "LLVM::LLVMDialect",
    "enzyme::tessera::TesseraDialect"
  ];
  let options = [
    Option<"warnUnannotatedHandles", "warn-unannotated-handles", "bool",
           /*default=*/"false",
           "Warn about each handle a tessera op takes without declaring it "
           "unchanged, or given a property, even under a condition or by a preserves. A call to such an op ends "
           "every fact on the handle's object.">
  ];
}

def ParseOptimizationRulesPass : Pass<"parse-optimization-rules", "ModuleOp"> {
  let summary = "Parses the optimization rule strings and converts them into PDL patterns";
  let description = [{
    This pass finds the tessera optimization rules in the module and parses each of them, forming an AST, then walks the AST and creating PDL operations.
  }];
  let dependentDialects = [
    "enzyme::tessera::TesseraDialect",
    "pdl::PDLDialect"
  ];
}

def LLVMToTesseraPass : Pass<"llvm-to-tessera", "ModuleOp"> {
  let summary = "Convert operations in the LLVM Dialect to operations in the Tessera Dialect";
  let description = [{
    This pass checks if an operation is marked with a custom
    annotation and if so, creates a TesseraOp from the LLVMFuncOp.
  }];
  let dependentDialects = [
    "LLVM::LLVMDialect",
    "enzyme::tessera::TesseraDialect"
  ];
}

def TesseraToLLVMPass : Pass<"tessera-to-llvm", "ModuleOp"> {
  let summary = "Convert operations in the Tessera Dialect to operations in the LLVM Dialect";
  let description = [{
    This pass converts a TesseraOp back into a LLVMOp.
  }];
  let dependentDialects = [
    "LLVM::LLVMDialect",
    "enzyme::tessera::TesseraDialect"
  ];
}

def LowerTesseraGuardsPass : Pass<"tessera-lower-guards", "ModuleOp"> {
  let summary = "Turn each tessera.guard into a runtime check and a branch";
  let description = [{
    This pass synthesizes the code that tests the condition recorded on a
    tessera.guard, then replaces the guard with a conditional branch between its
    two regions: the specialized rewrite when the condition holds, the original
    computation when it does not. It runs before tessera-to-llvm, so both
    branches still contain tessera.call ops.

    A condition may call a tessera op that returns one value and writes none of
    its arguments, `mpfr.cmp_d(y, 0.5) == 0`; the call is emitted as a
    tessera.call ahead of the branch. A `&&` or `||` whose right side makes such
    a call short-circuits, as in C, so a rule can make the call safe first.
  }];
  let dependentDialects = [
    "LLVM::LLVMDialect",
    "enzyme::tessera::TesseraDialect"
  ];
  let options = [
    Option<"maxUnrolledElems", "max-unrolled-elems", "int64_t",
           /*default=*/"64",
           "Largest matrix, in elements, whose property check is emitted as "
           "straight-line comparisons. A predicate declines above this rather "
           "than emitting an unreasonable amount of code.">
  ];
}

def TesseraPropagatePropertiesPass : Pass<"tessera-propagate-properties", "ModuleOp"> {
  let summary = "Record on each tessera.call argument the properties known of the value passed there";
  let description = [{
    Derives facts from the declarations lift-tessera-annotations placed -- a `tessera.guarantees` on a definition's output (true on exit), a `tessera.assumes` on its parameter (true on entry), and `tessera.conditional_guarantees` and `tessera.conditional_establishes` on functions (true on exit where the facts at the call prove the condition) -- and records each fact on the tessera.call arguments the value is passed as, as `tessera.property = ["SPD"]` in the call's arg_attrs. A rule's condition, `if SPD(A), ...`, reads these facts. Facts already recorded are kept, and implications (SPD is symmetric) are applied when a fact is read, not written here.

    A handle passed to a tessera.call, loaded for that call alone from the stack slot holding it (as C code does with `Mat A` once `MatCreate(comm, &A)` has taken its address), also gets the properties a `tessera.establishes` call earlier in the function gave the object, provided every call in between that takes the handle takes it `tessera.unchanged`, every call in between given one of its holders takes that holder `tessera.unchanged`, and nothing writes the slot. A holder is a pointer an earlier call, given the handle or another holder, may have stored it in: any call may store any pointer argument not marked `tessera.noescape` or `llvm.nocapture` (see PropertyPropagation.h). A pointer a call returned is treated the same way, starting from that call: what its callee guarantees of it holds until something changes the object, and the call's pointer arguments not marked noescape are its holders, since it may have returned something they hold. The walk back crosses `scf.if` and similar regions, and loops that leave the object alone; it gives up at unstructured control flow. It assumes that only a call given the handle, its slot or one of its holders can change the object: in particular, that no library stores the object in a global and changes it through that later.

    Run it after mem2reg, so that a value flows from the call that produced it to the call that uses it rather than through memory.
  }];
  let dependentDialects = [
    "LLVM::LLVMDialect",
    "enzyme::tessera::TesseraDialect"
  ];
}

def TesseraHoistInvariantPass : Pass<"tessera-hoist-invariant", "ModuleOp"> {
  let summary = "Move calls to pure tessera ops out of loops that leave the objects they read unchanged";
  let description = [{
    Upstream loop-invariant code motion with one more kind of op it may move: a call to a pure tessera op whose operands are defined outside the loop and whose pointer arguments name objects nothing else in the loop may change, as tessera-propagate-properties decides (a call given the object or one of its holders, a write through a pointer into it, or, for a shared object, any write outside the function's stack). A pure op changes no memory and is taken to be safe to run whenever its operands are defined, so it may run before a loop that then runs no iterations.

    A library call that does a loop-invariant setup and a per-use step, such as factoring a matrix and solving with the factors, is split by an ordinary rule into a pure setup op and the step; this pass then moves the setup.
  }];
  let dependentDialects = [
    "enzyme::tessera::TesseraDialect"
  ];
}

def TesseraApplyPDLPass : Pass<"tessera-apply-pdl", "ModuleOp"> {
  let summary = "Apply PDL patterns to Tessera operations";
  let description = [{
    This pass applies PDL patterns to operations in the Tessera dialect.
  }];
  let dependentDialects = [
    "pdl::PDLDialect",
    "pdl_interp::PDLInterpDialect",
    "enzyme::tessera::TesseraDialect"
  ];
}

def TesseraGPUOffloadingPass : Pass<"tessera-gpu-offloading", "ModuleOp"> {
  let summary = "Handle data movement operations to make GPU kernel offloading feasible";
  let dependentDialects = [
    "LLVM::LLVMDialect",
    "enzyme::tessera::TesseraDialect"
  ];
}

#endif // ENZYME_AD_JAX_TESSERA_PASSES
