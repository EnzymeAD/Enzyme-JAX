// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=ORIGINAL --implicit-check-not=stable_sigmoid
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=PRE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-triton-opt | FileCheck %s --check-prefix=PLAIN --implicit-check-not=stable_sigmoid
// RUN: sed 's/cmpf oge/cmpf olt/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/%%one, %%z/%%zero, %%z/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/addf %%z, %%one/addf %%x, %%one/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/%%neg, %%x/%%neg, %%one/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/math.exp /math.exp2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/f32/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=gate outfn=diff argTys=enzyme_dup,enzyme_dupnoneed mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt | FileCheck %s --check-prefix=REV --implicit-check-not=stable_sigmoid
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=gate outfn=diff argTys=enzyme_dup,enzyme_dup mode=ForwardMode" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt | FileCheck %s --check-prefix=FWD --implicit-check-not=stable_sigmoid
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=gate outfn=diff argTys=enzyme_dup,enzyme_dup mode=ReverseModeCombined strongZero=true" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt --cse | FileCheck %s --check-prefix=SHARED --implicit-check-not=stable_sigmoid
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=gate outfn=diff argTys=enzyme_dup,enzyme_dup mode=ForwardMode" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt --cse | sed -n '/tt.func private @diff(/,/tt.return/p' | FileCheck %s --check-prefix=DOUBLE --implicit-check-not=stable_sigmoid --implicit-check-not=math.exp --implicit-check-not=arith.divf
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=gate outfn=diff argTys=enzyme_dup,enzyme_dup mode=ReverseModeCombined strongZero=true" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt --cse | FileCheck %s --check-prefix=SHARED --implicit-check-not=stable_sigmoid

// ORIGINAL-LABEL: tt.func public @gate(
// ORIGINAL: arith.cmpf oge
// ORIGINAL: arith.negf
// ORIGINAL: arith.select
// ORIGINAL: math.exp
// ORIGINAL: arith.divf

// PLAIN-LABEL: tt.func public @gate(
// PLAIN: %[[X:.*]] = tt.load
// PLAIN: %[[P:.*]] = arith.cmpf oge, %[[X]]
// PLAIN: %[[MAG:.*]] = math.absf %[[X]]
// PLAIN: %[[S:.*]] = arith.negf %[[MAG]]
// PLAIN: %[[Z:.*]] = math.exp %[[S]]
// PLAIN: %[[N:.*]] = arith.select %[[P]], %{{.*}}, %[[Z]]
// PLAIN: %[[D:.*]] = arith.addf %[[Z]]
// PLAIN: arith.divf %[[N]], %[[D]]
// KEEP-LABEL: tt.func public @gate(
// KEEP: arith.divf
// PRE-LABEL: tt.func public @gate(
// PRE: %[[X:.*]] = tt.load
// PRE: enzymexla_tt_ext.stable_sigmoid %[[X]]
// PRE-NOT: arith.divf
// PRE: tt.store

// A single bounded exponential suffices even if the primal rounds to 1.
// REV-LABEL: tt.func private @diff(
// REV-NOT: arith.cmpf oge
// REV: %[[ABS:.*]] = math.absf
// REV: %[[NEG:.*]] = arith.negf %[[ABS]]
// REV: %[[Z:.*]] = math.exp %[[NEG]]
// REV: %[[D:.*]] = arith.addf %[[Z]]
// REV: %[[R:.*]] = arith.divf %{{.*}}, %[[D]]
// REV: %[[SQ:.*]] = arith.mulf %[[R]], %[[R]]
// REV: %[[WEIGHT:.*]] = arith.mulf %[[Z]], %[[SQ]]
// REV: arith.mulf %{{.*}}, %[[WEIGHT]]
// REV-NOT: math.exp
// REV: tt.atomic_rmw
// FWD-LABEL: tt.func private @diff(
// FWD: math.absf
// FWD: math.exp
// FWD: arith.divf
// FWD: arith.mulf
// FWD: tt.store

// A single FP64 reciprocal serves both the value and the stable slope.
// DOUBLE-LABEL: tt.func private @diff(
// DOUBLE: %[[Z:.*]] = math.exp {{.*}} : tensor<1024xf64>
// DOUBLE: %[[N:.*]] = arith.select %{{.*}}, %{{.*}}, %[[Z]]
// DOUBLE: %[[D:.*]] = arith.addf %[[Z]],
// DOUBLE: %[[INV:.*]] = arith.divf %{{.*}}, %[[D]]
// DOUBLE: arith.mulf %[[N]], %[[INV]]
// DOUBLE: %[[SQ:.*]] = arith.mulf %[[INV]], %[[INV]]
// DOUBLE: arith.mulf %[[Z]], %[[SQ]]
// DOUBLE: tt.store

// When the primal is kept, both expressions share the exponential.
// SHARED-LABEL: tt.func private @diff(
// SHARED: %[[Z:.*]] = math.exp
// SHARED: arith.select %{{.*}}, %{{.*}}, %[[Z]]
// SHARED: tt.store
// SHARED-NOT: math.exp
// SHARED: arith.mulf %[[Z]],
// SHARED: arith.cmpf oeq
// SHARED: arith.select
// SHARED: tt.atomic_rmw

module {
  tt.func public @gate(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %zero = arith.constant dense<0.0> : tensor<1024xf32>
    %one = arith.constant dense<1.0> : tensor<1024xf32>
    %i = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %xp = tt.splat %input : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %yp = tt.splat %output : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %px = tt.addptr %xp, %i : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %py = tt.addptr %yp, %i : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %x = tt.load %px : tensor<1024x!tt.ptr<f32>>
    %p = arith.cmpf oge, %x, %zero : tensor<1024xf32>
    %neg = arith.negf %x : tensor<1024xf32>
    %s = arith.select %p, %neg, %x : tensor<1024xi1>, tensor<1024xf32>
    %z = math.exp %s : tensor<1024xf32>
    %num = arith.select %p, %one, %z : tensor<1024xi1>, tensor<1024xf32>
    %den = arith.addf %z, %one : tensor<1024xf32>
    %y = arith.divf %num, %den : tensor<1024xf32>
    tt.store %py, %y : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
