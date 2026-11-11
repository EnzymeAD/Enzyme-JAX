// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=evict-by-local frontier-size=8" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=WAVE
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=evict-by-local frontier-size=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=K1
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=evict-by-local frontier-size=2" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=K2
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=pointwise-min frontier-size=4" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=MIN
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=evict-by-local frontier-size=8 depth=root" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ROOT
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=evict-by-local frontier-size=8 candidates=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=CANDIDATES
// RUN: sed -n 's|^// AWK: ||p' %s > %t.awk
// RUN: for config in "pointwise-min 4" "evict-by-local 1" "evict-by-local 2" "evict-by-local 64"; do set -- $config; for depth in recursive root; do enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=$1 frontier-size=$2 depth=$depth candidates=true estimates=true" %s 2>&1 >/dev/null | awk -v K=$2 -v policy=$1 -v P=2 -f %t.awk | sed "s/^/$1 $2 $depth: /"; done; done | FileCheck %s --check-prefix=INVARIANTS --implicit-check-not=violation

// distributed-print-charges reports the charge frontier of each op's (or
// grammar term's) key: the summaries, each with its all-local cost, a move
// count per end sub-digit written <axis>:<extent>@<stride>, and the steps it
// stands for. The count pricer charges 1 per non-relayout key, so a block
// application with two dfts and a twiddle costs 3.
//
// The numbers of the entries depend on the provisional entry rule, so only the
// 16-point dft's square wave under evict-by-local is
// pinned here: each block application charges a move for the sub-digits its
// first dft uses at the input and its second uses at the output, and none for
// the sub-digits the dfts batch. Everything else checks the shape of the
// frontier: its size, which summaries a policy keeps, and the invariants that
// the awk program below verifies over the six keys the remarks print (the ops' own keys) under each policy, size and
// depth (K is the frontier size):
//   - the frontier holds between 1 and K summaries;
//   - best local is the least local cost over all candidates, whatever was
//     dropped;
//   - pointwise-min is a single summary no greater than every candidate in
//     local cost and in every entry;
//   - evict-by-local keeps the candidates with the K least local costs;
//   - the estimate at a held sub-digit is the least, over the frontier's
//     summaries, of local plus move price times the entry (move price 2);
//   - the applications ordered at a held sub-digit are ascending, and none is
//     cheaper than the estimate when the frontier is the pointwise-min
//     lower bound or holds every candidate.
// A mutation that charges batch sub-digits changes the square wave below.
// AWK: function num(t) { sub(/^[^=]*=/, "", t); return t == "inf" ? 1e18 : t + 0 }
// AWK: function near(a, b,   d) { d = a - b; if (d < 0) d = -d; return d <= 1e-6 * (1 + (a < 0 ? -a : a)) }
// AWK: function fail(msg) { print "violation: key " keys ": " msg }
// AWK: function flush(   i, j, k, s, tmp, n, best, want, h, m, v, lo) {
// AWK:   if (keys == 0) return
// AWK:   if (ns < 1 || ns > K) fail("frontier size " ns " not in [1," K "]")
// AWK:   lo = 1e18
// AWK:   for (i = 1; i <= nc; i++) if (cl[i] < lo) lo = cl[i]
// AWK:   if (nc == 0) fail("no candidates printed")
// AWK:   if (!near(bestLocal, lo)) fail("best local " bestLocal " is not the least candidate local " lo)
// AWK:   if (policy == "pointwise-min") {
// AWK:     for (i = 1; i <= nc; i++) {
// AWK:       if (sl[1] > cl[i]) fail("pointwise-min local above candidate " i)
// AWK:       for (j = 1; j <= nin + nout; j++) if (sv[1, j] > cv[i, j]) fail("pointwise-min entry " j " above candidate " i)
// AWK:     }
// AWK:   } else {
// AWK:     for (i = 1; i <= nc; i++) srt[i] = cl[i]
// AWK:     for (i = 2; i <= nc; i++) { tmp = srt[i]; for (j = i - 1; j >= 1 && srt[j] > tmp; j--) srt[j + 1] = srt[j]; srt[j + 1] = tmp }
// AWK:     for (i = 1; i <= ns; i++) if (!near(sl[i], srt[i])) fail("summary " i " local " sl[i] " is not the " i "-th least candidate local " srt[i])
// AWK:   }
// AWK:   for (h in est) {
// AWK:     split(h, hp, SUBSEP); pos = (hp[1] == "input" ? 0 : nin) + idx[hp[1], hp[2]]
// AWK:     want = 1e18
// AWK:     for (i = 1; i <= ns; i++) { v = sv[i, pos] >= 1e18 ? 1e18 : sl[i] + P * sv[i, pos]; if (v < want) want = v }
// AWK:     if (!near(est[h], want)) fail("estimate at " hp[1] " " hp[2] " is " est[h] ", the minimum over summaries is " want)
// AWK:     if (h in firstOrder && (policy == "pointwise-min" || K >= nc) && firstOrder[h] < want) fail("an application at " hp[1] " " hp[2] " is cheaper than the estimate")
// AWK:   }
// AWK:   checked++
// AWK: }
// AWK: /remark: (charges|candidates) of/ {
// AWK:   flush(); keys++; ns = nc = nin = nout = 0; delete est; delete lastOrder; delete firstOrder; delete idx; delete sl; delete cl; delete sv; delete cv; delete srt
// AWK:   best = $0; sub(/.*best local /, "", best); bestLocal = best + 0; next
// AWK: }
// AWK: /^  (summary|candidate) local/ {
// AWK:   kind = $1; if (kind == "summary") { ns++; cur = ns; sl[cur] = $3 + 0 } else { nc++; cur = nc; cl[cur] = $3 + 0 }
// AWK:   next
// AWK: }
// AWK: /^    (input|output):/ {
// AWK:   side = $1; n = NF - 1
// AWK:   for (i = 2; i <= NF; i++) {
// AWK:     v = num($i)
// AWK:     if (side == "input:") { p = i - 1; nin = (cur == 1 && kind == "summary") ? n : nin; name = $i; sub(/=.*/, "", name); idx["input", name] = p }
// AWK:     else { nout = (cur == 1 && kind == "summary") ? n : nout; p = nin + i - 1; name = $i; sub(/=.*/, "", name); idx["output", name] = i - 1 }
// AWK:     if (kind == "summary") sv[cur, p] = v; else cv[cur, p] = v
// AWK:   }
// AWK:   next
// AWK: }
// AWK: /^  estimate (input|output)/ { id = $3; sub(/:$/, "", id); est[$2, id] = ($4 == "inf" ? 1e18 : $4 + 0); next }
// AWK: /^  order (input|output)/ {
// AWK:   id = $3; c = $NF + 0; if ($NF == "inf") c = 1e18
// AWK:   if (($2, id) in lastOrder && c < lastOrder[$2, id]) fail("order at " $2 " " id " is not ascending")
// AWK:   if (!(($2, id) in firstOrder)) firstOrder[$2, id] = c
// AWK:   lastOrder[$2, id] = c; next
// AWK: }
// AWK: END { flush(); print "checked " checked " keys" }

// 16-point dft: three applications, each a square wave over its first dft's
// input digits and its second dft's output digits.
// WAVE: charges of dft roles {{.*}}{i=16, j=16}{{.*}}: best local 1
// WAVE-NEXT: summary local 1 from base
// WAVE: summary local 3 from block(array<i64: 4>)
// WAVE-NEXT: input: 0:2@8=1 0:2@4=1 0:2@2=0 0:2@1=0
// WAVE-NEXT: output: 1:2@8=1 1:2@4=1 1:2@2=0 1:2@1=0
// WAVE: summary local 3 from block(array<i64: 2>)
// WAVE-NEXT: input: 0:2@8=1 0:2@4=0 0:2@2=0 0:2@1=0
// WAVE-NEXT: output: 1:2@8=1 1:2@4=1 1:2@2=1 1:2@1=0
// WAVE: summary local 3 from block(array<i64: 8>)
// WAVE-NEXT: input: 0:2@8=1 0:2@4=1 0:2@2=1 0:2@1=0
// WAVE-NEXT: output: 1:2@8=1 1:2@4=0 1:2@2=0 1:2@1=0

// A frontier of one summary under evict-by-local is the base step, the least
// local cost; of two, the base and the first block. Every key holds at most
// K summaries.
// K1: charges of dft roles {{.*}}{i=8, j=8}{{.*}}: best local 1
// K1-NEXT: summary local 1 from base
// K1-NEXT: input:
// K1-NEXT: output:
// K1-NEXT: %0 = stablehlo.fft
// K2: charges of dft roles {{.*}}{i=8, j=8}{{.*}}: best local 1
// K2-NEXT: summary local 1 from base
// K2-NEXT: input:
// K2-NEXT: output:
// K2-NEXT: summary local 3 from block
// K2-NEXT: input:
// K2-NEXT: output:
// K2-NEXT: %0 = stablehlo.fft

// Pointwise-min keeps one summary per key whatever the size, whose local cost
// is the best local cost, standing for several steps.
// MIN: charges of dft roles {{.*}}{i=8, j=8}{{.*}}: best local 1
// MIN-NEXT: summary local 1 from base*{{[0-9.]+}}, block
// MIN-NEXT: input:
// MIN-NEXT: output:
// MIN-NEXT: %0 = stablehlo.fft

// At the root depth the candidates are one per application, and the best
// local cost is the same.
// ROOT: charges of dft roles {{.*}}{i=16, j=16}{{.*}}: best local 1
// ROOT-NEXT: summary local 1 from base
// ROOT: summary local 3 from block

// With candidates, the candidates the frontier was reduced from follow it.
// CANDIDATES: candidates of dft roles {{.*}}{i=8, j=8}{{.*}}: best local 1
// CANDIDATES: summary local
// CANDIDATES: candidate local 1 from base
// CANDIDATES: candidate local 3 from block

// All six keys are checked under each of the eight configurations.
// INVARIANTS-COUNT-8: checked 6 keys

// A small power-of-two dft.
func.func @dft_8(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// The 16-point dft the WAVE checks pin.
func.func @dft_16(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// A larger power-of-two dft, with deeper recursion through its blocks.
func.func @dft_64(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// A two-dimensional dft.
func.func @dft_4x4(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}

// -----

// A dft over the minor dimension with a batch dimension.
func.func @dft_16_batched(%a: tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0 : tensor<4x16xcomplex<f32>>
}

// -----

// A mixed-radix dft.
func.func @dft_12(%a: tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [12] : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
  return %0 : tensor<12xcomplex<f32>>
}
