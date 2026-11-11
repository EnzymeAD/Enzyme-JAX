// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="frontier=true binding=1,0" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="check-u=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=CHECKU
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="check-u=true batch=4096" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=CHECKU
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="check-u=true batch=7" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=CHECKU
// RUN: sed -n 's|^// AWK: ||p' %s > %t.awk
// RUN: for config in "1 1" "2 4096" "4 1"; do set -- $config; enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="frontier=true binding=1,0 frontier-size=$1 batch=$2" %s 2>&1 >/dev/null | awk -v K=$1 -v B=$2 -f %t.awk; done | FileCheck %s --check-prefix=INVARIANTS --implicit-check-not=violation

// The CHECKU runs explore the keys and check, at every sample of every plan and
// every volume class, that U equals the plan's parts priced one by one. With
// `batch`, the check also covers that batch, including one that is not a power
// of two (7).
// CHECKU-COUNT-4: check-u: checked
// CHECKU-NOT: check-u

// With `frontier`, distributed-print-explore explores each key whose ends are
// admitted and prints the plans its frontier keeps (the format is in the
// PrintExplorePass definition in Passes.td). Prices are matched by shape and
// never pinned, and which plans win is not checked.
//
// The INVARIANTS runs check what must hold for any frontier, at each size K and
// unit batch B:
//   - it keeps between 1 and K plans;
//   - it lists one U per sample for every plan at each volume class (the
//     key's tile and two larger classes, and the unit batch when B is
//     above 1), and the plans' scores, at least 1, never decrease down the
//     list;
//   - no two plans of a frontier are the same (same step, break, child plans);
//   - U at a named binding equals U at the sample on the same axes, when the
//     key samples that binding.
// AWK: function fail(msg) { print "violation: key " keys ": " msg }
// AWK: function flush(   i, j, last) {
// AWK:   if (!inFrontier) return
// AWK:   if (nplans < 1 || nplans > K) fail("plans " nplans " outside 1.." K)
// AWK:   last = 1
// AWK:   for (i = 1; i <= nplans; i++) {
// AWK:     if (count[i] != nsamples) fail("plan " i " lists " count[i] " samples of " nsamples)
// AWK:     if (volumes[i] != (B > 1 ? 3 : 2)) fail("plan " i " lists " volumes[i] " other volume classes")
// AWK:     if (!(i in score)) fail("plan " i " has no score")
// AWK:     if (score[i] < last - 1e-9) fail("plan " i " scores below the plan before it, or below 1")
// AWK:     last = score[i]
// AWK:   }
// AWK:   for (i = 1; i <= nplans; i++) for (j = i + 1; j <= nplans; j++)
// AWK:     if (sig[i] == sig[j]) fail("plans " i " and " j " are the same plan")
// AWK:   checked++; inFrontier = 0
// AWK: }
// AWK: /remark: explore key of/ { flush(); keys++; nsamples = 0; nplans = 0; delete axesOf; delete value; delete count; delete volumes; delete score; delete sig }
// AWK: /^  sample [0-9]+: axes/ { nsamples++; line = $0; sub(/^.*axes /, "", line); axesOf[nsamples] = line }
// AWK: /^frontier / { inFrontier = 1 }
// AWK: /^  plan [0-9]+:/ { nplans++; line = $0; sub(/plan [0-9]+:/, "plan:", line); sig[nplans] = line; inPlan = 1 }
// AWK: /^    / && inPlan { sig[nplans] = sig[nplans] "|" $0 }
// AWK: /^    U at binding/ { inPlan = 0 }
// AWK: /^    U per sample:/ { for (i = 4; i <= NF; i++) { count[nplans]++; value[nplans, count[nplans]] = $i } }
// AWK: /^    U at batch/ { line = $0; sub(/^[^:]*:/, "", line); if (split(line, parts, " ") != nsamples) fail("plan " nplans " lists " split(line, parts, " ") " samples at a volume class of " nsamples); volumes[nplans]++ }
// AWK: /^    score:/ { score[nplans] = $2 + 0 }
// AWK: /^    U at binding/ { line = $0; sub(/^.*binding /, "", line); axes = line; sub(/\]:.*$/, "]", axes); price = line; sub(/^.*: /, "", price)
// AWK:   for (i = 1; i <= nsamples; i++) if (axesOf[i] == axes && value[nplans, i] != price) fail("U at binding " axes " is " price " but sample " i " has " value[nplans, i]) }
// AWK: END { flush(); print "checked", checked + 0, "of", keys + 0 }
// INVARIANTS: checked {{[1-9]}} of 5
// INVARIANTS: checked {{[1-9]}} of 5
// INVARIANTS: checked {{[1-9]}} of 5

// A 16-point dft with two mesh digits, each holding one input digit and one
// output digit. The plan is a rule step, so the checks cover its relayout's
// collective, its child plans, U at each sample, U at each batch class, and U
// at the binding [1 0].
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: mesh digit 0: extent 2 in 0:2@2 out 1:2@4
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@4 out 1:2@2
// CHECK: frontier {{[1-4]}}
// CHECK-NEXT: plan {{[0-9]+}}: block(array<i64: {{[0-9]+}}>)
// CHECK-NEXT: relayout {{[0-9]+}} in [{{.*}}] out [{{.*}}]
// CHECK: child 0 dft plan {{[0-9]+}} batch 2
// CHECK: child 1 twiddle plan {{[0-9]+}} batch {{[0-9]+}}
// CHECK: child 3 dft plan {{[0-9]+}} batch 2
// CHECK-NEXT: summary: kernels {{[0-9.e+-]+}} collectives {{[1-9]}}
// CHECK: collective: mesh digits [{{[0-9 ]+}}] payload {{[0-9]+}} bytes batch 1
// A dft child carries a digit of the parent as batch, so the collectives it
// contributes repeat over that digit's elements: they show the child's batch
// as their local batch, while the payload stays per batch element.
// CHECK: collective: mesh digits [{{[0-9 ]+}}] payload {{[0-9]+}} bytes batch 2
// CHECK: U per sample: {{[0-9.e+-]+}} {{[0-9.e+-]+}}
// CHECK-NEXT: U at binding [1 0]: {{[0-9.e+-]+}}
// CHECK-NEXT: U at batch {{[0-9]+}}: {{[0-9.e+-]+}} {{[0-9.e+-]+}}
// CHECK-NEXT: U at batch {{[0-9]+}}: {{[0-9.e+-]+}} {{[0-9.e+-]+}}
// CHECK-NEXT: score: {{[0-9.e+-]+}}

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft16_two_digits(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 2>, array<i64: 0, 1>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 1>, array<i64: 0, 2>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// An 8-point dft with two mesh digits: one holds nothing at either end and
// still counts in the key, the other holds a digit at each end.
// CHECK: remark: explore key of dft roles {{.*}}{i=8, j=8}
// CHECK: mesh digit 0: extent 2 in none out none
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@1 out 1:2@1
// CHECK: frontier {{[1-4]}}
// CHECK: plan {{[0-9]+}}:
// CHECK: summary: kernels {{[0-9.e+-]+}}
// CHECK: U per sample: {{[0-9.e+-]+}} {{[0-9.e+-]+}}
// CHECK-NEXT: U at binding [1 0]: {{[0-9.e+-]+}}

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft8_one_digit(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64: 0, 2>]}],
    outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64: 0, 2>]}]}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// With nothing held the base step is a plan with no collectives, and its U
// does not depend on the binding.
// CHECK: remark: explore key of dft roles {{.*}}{i=8, j=8}
// CHECK: samples 1
// CHECK: frontier {{[1-4]}}
// CHECK: plan {{[0-9]+}}: base
// CHECK-NEXT: summary: kernels {{[0-9.e+-]+}} collectives 0
// CHECK-NEXT: U per sample: {{[0-9.e+-]+}}
// CHECK-NEXT: U at binding [1 0]: {{[0-9.e+-]+}}

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft8_nothing_held(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64>]}]}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// A 4x4 dft, whose two axes are each cut by one mesh digit: the plan's relayout
// moves both digits, and the children are two-axis sub-problems.
// CHECK: remark: explore key of dft roles {{.*}}{i=4, j=4, k=4, l=4}
// CHECK: mesh digit 0: extent 2 in 0:2@1 out 3:2@1
// CHECK-NEXT: mesh digit 1: extent 2 in 1:2@1 out 2:2@1
// CHECK: frontier {{[1-4]}}
// CHECK: plan {{[0-9]+}}:
// CHECK-NEXT: relayout {{[0-9]+}} in [{{.*}}] out [{{.*}}]
// CHECK: summary: kernels {{[0-9.e+-]+}} collectives {{[1-9]}}
// CHECK: U per sample: {{[0-9.e+-]+}} {{[0-9.e+-]+}}
// CHECK-NEXT: U at binding [1 0]: {{[0-9.e+-]+}}

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft4x4_two_digits(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 1>, array<i64: 1, 1>]}],
    outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 1>, array<i64: 0, 1>]}]}} : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}

// -----

// A key whose ends no derivation admits is not explored.
// CHECK: remark: explore key of dft roles {{.*}}{i=8, j=8}
// CHECK: legality: not admitted
// CHECK-NOT: {{^frontier}}

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_not_admitted(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 2>]}],
    outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 2>, array<i64: 0, 0>]}]}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
