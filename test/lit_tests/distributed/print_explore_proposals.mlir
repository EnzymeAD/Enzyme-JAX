// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore=proposals=true %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="proposals=true explore-applications=1 explore-layouts=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ONE
// RUN: sed -n 's|^// AWK: ||p' %s > %t.awk
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="proposals=true batch=4096" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=BATCHED
// RUN: for config in "3 2 1" "1 1 4096" "2 4 7"; do set -- $config; enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="proposals=true explore-applications=$1 explore-layouts=$2 batch=$3" %s 2>&1 >/dev/null | awk -v N=$1 -v T=$2 -v B=$3 -f %t.awk; done | FileCheck %s --check-prefix=INVARIANTS --implicit-check-not=violation

// With `proposals`, distributed-print-explore also reports the break candidates
// of a key (the format is in the PrintExplorePass definition in Passes.td).
//
// The INVARIANTS runs check what must hold for any key, in each run's
// configuration (N applications expanded, T layouts chosen, unit batch B):
//   - the survivors are the pool's candidates at its least excess, and their
//     header names that excess;
//   - survivors are ranked by ascending surrogate, which is at least 1;
//   - each survivor reports its ratio at every volume class (three, and the
//     unit batch when B is above 1), each at least 1; for a key with one
//     sample the best survivor of each volume class is at 1;
//   - the chosen are the first T survivors;
//   - the slots a candidate names exist in its application's slot list.
// AWK: function fail(msg) { print "violation: key " keys ": " msg }
// AWK: function flush(   i, j, expected) {
// AWK:   if (keys == 0 || !havePool) return
// AWK:   if (npool == 0) { if (nsurv != 0 || nchosen != 0) fail("survivors without a pool"); return }
// AWK:   if (leastExcess != survivorExcess) fail("pool least excess " leastExcess " but survivors at " survivorExcess)
// AWK:   expected = 0
// AWK:   for (i = 1; i <= npool; i++) if (poolExcess[i] == leastExcess) { expected++; if (!(poolLine[i] in survivor)) fail("pool candidate at least excess is not a survivor: " poolLine[i]) }
// AWK:   if (expected != nsurv) fail("survivors " nsurv " but " expected " pool candidates at the least excess")
// AWK:   for (i = 1; i <= nsurv; i++) {
// AWK:     if (surrogate[i] < 1 - 1e-9) fail("surrogate below 1 at " survivorLine[i])
// AWK:     if (nratios[i] != (B > 1 ? 4 : 3)) fail(nratios[i] " ratios at " survivorLine[i])
// AWK:     for (j = 1; j <= nratios[i]; j++) {
// AWK:       if (ratio[i, j] < 1 - 1e-9) fail("ratio below 1 at " survivorLine[i])
// AWK:       if (i == 1 || ratio[i, j] < least[j]) least[j] = ratio[i, j]
// AWK:     }
// AWK:   }
// AWK:   if (nsurv > 0 && nsamples == 1) for (j = 1; j <= nratios[1]; j++) if (least[j] > 1 + 1e-9) fail("best ratio at volume " j " is " least[j])
// AWK:   for (i = 2; i <= nsurv; i++) if (surrogate[i] < surrogate[i - 1]) fail("survivors not ranked by surrogate at " survivorLine[i])
// AWK:   expected = nsurv < T ? nsurv : T
// AWK:   if (nchosen != expected) fail("chosen " nchosen " but expected " expected)
// AWK:   for (i = 1; i <= nchosen; i++) if (chosenLine[i] != survivorLine[i]) fail("chosen " i " is not survivor " i)
// AWK:   checked++
// AWK: }
// AWK: function reset() { havePool = 0; npool = 0; nsurv = 0; nchosen = 0; delete survivor; delete nratios; delete ratio; delete least; section = ""; nsamples = 0 }
// AWK: /remark: explore key of/ { flush(); keys++; reset() }
// AWK: /^samples / { nsamples = $2 }
// AWK: section == "survivors" && /^    ratio at / { nratios[nsurv]++; ratio[nsurv, nratios[nsurv]] = $NF + 0; next }
// AWK: /^pool / { havePool = 1; section = "pool"; next }
// AWK: /^survivors / { section = "survivors"; survivorExcess = $NF; next }
// AWK: /^chosen / { section = "chosen"; next }
// AWK: /^applications/ { section = ""; next }
// AWK: /^slots of/ { section = ""; next }
// AWK: /^no candidate/ { section = "" ; next }
// AWK: section != "" && /excess [0-9]+/ {
// AWK:   match($0, /excess [0-9]+/); excess = substr($0, RSTART + 7, RLENGTH - 7) + 0
// AWK:   line = $0; sub(/ surrogate.*$/, "", line)
// AWK:   if (section == "pool") { npool++; poolLine[npool] = line; poolExcess[npool] = excess; if (npool == 1 || excess < leastExcess) leastExcess = excess }
// AWK:   else if (section == "survivors") { nsurv++; survivorLine[nsurv] = line; survivor[line] = 1; value = $NF; surrogate[nsurv] = value == "inf" ? 1e30 : value + 0 }
// AWK:   else { nchosen++; chosenLine[nchosen] = line }
// AWK: }
// AWK: END { flush(); print "checked", checked + 0, "of", keys + 0 }
// INVARIANTS: checked {{[1-9]}} of 6
// INVARIANTS: checked {{[1-9]}} of 6
// INVARIANTS: checked {{[1-9]}} of 6

// A 16-point dft with two mesh digits, each holding an input and an output
// digit. The applications are checked only as a set (the CHECK-DAG lines), and
// the first explore-applications of them, in charge order, are expanded.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: mesh digit 0: extent 2 in 0:2@2 out 1:2@4
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@4 out 1:2@2
// A batch-free run names the three volume classes the survivors are ranked at,
// and a run given the unit's batch adds it as a fourth that is only reported.
// CHECK: volumes
// CHECK-NEXT: batch 1
// CHECK-NEXT: batch {{[0-9]+}}
// CHECK-NEXT: batch {{[0-9]+}}
// CHECK-NEXT: applications
// BATCHED: volumes
// BATCHED-NEXT: batch 1
// BATCHED-NEXT: batch {{[0-9]+}}
// BATCHED-NEXT: batch {{[0-9]+}}
// BATCHED-NEXT: batch 4096 (unit)
// BATCHED: survivors {{[0-9]+}} at excess
// BATCHED: surrogate {{[0-9.e+-]+}}
// BATCHED-NEXT: ratio at batch 1: {{[0-9.e+-]+}}
// BATCHED-NEXT: ratio at batch {{[0-9]+}}: {{[0-9.e+-]+}}
// BATCHED-NEXT: ratio at batch {{[0-9]+}}: {{[0-9.e+-]+}}
// BATCHED-NEXT: ratio at unit batch 4096: {{[0-9.e+-]+}}
// CHECK-DAG: expand block(array<i64: 4>)
// CHECK-DAG: expand block(array<i64: 2>)
// CHECK-DAG: expand block(array<i64: 8>)
// CHECK: slots of block(array<i64: 4>)
// CHECK-NEXT: slot 0: in 0:2@8 out 1:2@2 class 0
// CHECK-NEXT: slot 1: in 0:2@4 out 1:2@1 class 0
// CHECK-NEXT: slot 2: in 0:2@2 out 1:2@8 class 1
// CHECK-NEXT: slot 3: in 0:2@1 out 1:2@4 class 1
// On block(4)'s input side, mesh digit 0 holds slot 2 and mesh digit 1 holds
// slot 1.
// CHECK: pool {{[0-9]+}}
// CHECK: block(array<i64: 4>) relayout 2 in [2 1] out [{{.*}}] excess {{[0-9]+}}
// CHECK: survivors {{[0-9]+}} at excess {{[0-9]+}}
// CHECK: chosen 2
// ONE: applications
// ONE-NEXT: expand block
// ONE-NEXT: skip block
// ONE-NEXT: skip block
// ONE: chosen 1
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft16_two_digits(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 2>, array<i64: 0, 1>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 1>, array<i64: 0, 2>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// An 8-point dft whose input holds the digit 0:2@1 (slot 2 of both blocks) and
// whose output holds 1:2@2 (slot 0 of block(4)), on different mesh digits.
// Breaks are placed and scored on the application's own stages:
//   - a break whose stage after the relayout cannot bring the output digit to a
//     mesh digit that holds nothing there is never proposed;
//   - the break holding that digit's slot at the relayout output is proposed.
// CHECK: remark: explore key of dft roles {{.*}}{i=8, j=8}
// CHECK: mesh digit 0: extent 2 in none out 1:2@2
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@1 out none
// CHECK: slots of block(array<i64: 4>)
// CHECK: slot 2: in 0:2@1 out 1:2@4 class 1
// CHECK: pool {{[0-9]+}}
// CHECK-NOT: block(array<i64: 4>) relayout 2 in [none 2] out [none none]
// CHECK: block(array<i64: 4>) relayout 2 in [none 2] out [0 none]
// CHECK-NOT: block(array<i64: 4>) relayout 2 in [none 2] out [none none]
// CHECK: survivors
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft8_break_the_stage_cannot_carry(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64: 0, 2>]}],
    outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 1>, array<i64>]}]}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// A key whose ends no derivation admits gets no proposals, and neither does a
// key with no rule steps (a 2-point dft is its own base case).
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: legality: not admitted
// CHECK-NOT: applications
// CHECK: remark: explore key of dft roles {{.*}}{i=2, j=2}
// CHECK-NOT: applications
// CHECK-NOT: pool
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_not_admitted(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 0>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
func.func @negative_no_rule_steps(%a: tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [2] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2>], layout = [array<i64>, array<i64>]}],
    outputs = [{dims = [array<i64: 2>], layout = [array<i64>, array<i64>]}]}} : (tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f32>>
  return %0 : tensor<2xcomplex<f32>>
}

// -----

// A 12-point dft with a mesh digit of extent 3 holding the input's 3-digit.
// Block 3 and block 6 cut the axis so that the held sub-digit is not one of
// theirs, so the charges count it unsupported there and rank block 4 and
// block 2, which hold it, before them. With one application expanded, it is
// one of those two.
// CHECK: remark: explore key of dft roles {{.*}}{i=12, j=12}
// CHECK: applications
// CHECK-DAG: expand block(array<i64: {{[24]}}>)
// CHECK-DAG: expand block(array<i64: {{[24]}}>)
// CHECK: {{expand|skip}} block(array<i64: {{[36]}}>)
// CHECK-NEXT: {{expand|skip}} block(array<i64: {{[36]}}>)
// A candidate for an application that has no slot for the held digit is never
// made, though the application is expanded.
// CHECK: slots of block(array<i64: 4>)
// CHECK: slot 2: in 0:3@1 out 1:3@4 class 1
// CHECK-NOT: slots of block(array<i64: 3>)
// CHECK: pool {{[0-9]+}}
// CHECK-NOT: block(array<i64: 3>) relayout
// CHECK: survivors
// ONE: remark: explore key of dft roles {{.*}}{i=12, j=12}
// ONE: applications
// ONE-NEXT: expand block(array<i64: {{[24]}}>)
// ONE-NEXT: skip block(array<i64: {{[24]}}>)
!p0 = !distributed.physical_comm_axis<3, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh6 device_target "cpu" axes [!p0, !p1]
func.func @fft12_three_digit(%a: tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [12] {distributed.term_assignment = {mesh = @mesh6, digits = [array<i64: 0, 1, 3>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 3>], layout = [array<i64: 0, 2>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2, 3>], layout = [array<i64>, array<i64>]}]}} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
  return %0 : tensor<12xcomplex<f32>>
}

// -----

// The mesh digit holding the input digit 0:2@4 and the output digit 1:2@1 is
// block(4)'s slot 1, which the stages after the relayout carry only as batch.
// Holding the slot through the relayout is then a layout those stages admit, so
// the end copy is proposed. It is in the pool of the run that expands all three
// applications, though other applications move the digit with less excess and
// are the survivors.
// CHECK: mesh digit 1: extent 2 in 0:2@4 out 1:2@1
// CHECK: slot 1: in 0:2@4 out 1:2@1 class 0
// CHECK: pool
// CHECK: block(array<i64: 4>) relayout 2 in [none 1] out [none 1] excess {{[0-9]+}}
// CHECK: survivors
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft16_end_copy(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 1>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 3>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
