// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="check-legality=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SUPPORT
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="depth=root" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ROOT
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="candidates=true blame=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ITEMS
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="candidates=true blame=true link-price=3" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LINK
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="estimates=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ESTIMATE
// RUN: sed -n 's|^// AWK: ||p' %s > %t.awk
// RUN: for depth in recursive root; do for link in 1 3; do enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="depth=$depth link-price=$link candidates=true blame=true estimates=true" %s 2>&1 >/dev/null | awk -f %t.awk | sed "s/^/$depth $link: /"; done; done | FileCheck %s --check-prefix=INVARIANTS --implicit-check-not=violation

// distributed-print-charges reports the charge frontier of each op's (or
// grammar term's) key under the `all` policy: every candidate derivation of
// the key, each with the sub-digits it supports and its overhead itemized by
// the sub-digits that force it. A sub-digit is `in/` or `out/` and then
// <axis>:<extent>@<stride> of the key's axis. The element pricer charges a key
// its element count, so the overheads below are hand-derived from those.
//
// Support: a sub-digit is supported when some candidate can hold it, and the
// printer checks that against Legality::admits for each sub-digit of extent 2
// held alone. A 1-D dft of N points always transforms its top input
// sub-digit in the first stage and writes its top output sub-digit in the
// last, so those two are the unsupported ones. With a second transformed
// dimension a block can transform each dimension in a separate stage, and
// every sub-digit is supported.
//
// Items: the items of one block candidate, the overhead of holding each
// sub-digit alone, and of holding a pair: a pair pays the overhead both force
// once, so it costs less than the sum of its singletons.
//
// Invariants: over every printed key, at both depths and two link prices (the
// awk program below):
//   - the seats are distinct candidates, and all of them under `all`;
//   - every item lies inside its candidate's support;
//   - a held pair costs at least the more expensive singleton and at most
//     their sum;
//   - the estimate at a held sub-digit is the least (unsupported, cost) over
//     the candidates, and the applications ordered at it are ascending and none
//     is below the estimate;
//   - no amount is infinite.
// AWK: function fail(msg) { print "violation: key " keys ": " msg }
// AWK: function less(u1, c1, u2, c2) { return u1 < u2 || (u1 == u2 && c1 < c2 - 1e-9) }
// AWK: function near(a, b) { return (a - b) < 1e-9 && (b - a) < 1e-9 }
// AWK: function flush(   c, h, s, u, v, bu, bc) {
// AWK:   if (keys == 0) return
// AWK:   if (nseats != nc) fail("seats " nseats " are not all " nc " candidates under all")
// AWK:   for (s in seat) if (s + 0 >= nc) fail("seat " s " is not a candidate")
// AWK:   for (h in estU) {
// AWK:     bu = 2; bc = 0
// AWK:     for (c = 0; c < nc; c++) {
// AWK:       if (!((c, h) in single)) continue
// AWK:       v = single[c, h]
// AWK:       if (v < 0) { u = 1; v = 0 } else u = 0
// AWK:       if (bu == 2 || less(u, v, bu, bc)) { bu = u; bc = v }
// AWK:     }
// AWK:     if (bu != estU[h] || !near(bc, estC[h])) fail("estimate at " h " is (" estU[h] ", " estC[h] "), the least candidate is (" bu ", " bc ")")
// AWK:     if (less(firstU[h], firstC[h], estU[h], estC[h])) fail("an application at " h " is below the estimate")
// AWK:   }
// AWK:   checked++
// AWK: }
// AWK: / inf( |$)/ { fail("infinite amount") }
// AWK: /remark: charges of/ { flush(); keys++; nseats = nc = 0; delete seat; delete single; delete estU; delete estC; delete firstU; delete firstC; delete lastU; delete lastC; delete sup; next }
// AWK: /^  seats:/ { for (i = 2; i <= NF; i++) { if ($i in seat) fail("seat " $i " twice"); seat[$i] = 1; nseats++ } next }
// AWK: /^  candidate / { c = nc++; delete sup; next }
// AWK: /^    support:/ { for (i = 2; i <= NF; i++) sup[$i] = 1; next }
// AWK: /^    (compute|communication) / { for (i = 4; i <= NF; i++) if (!($i in sup)) fail("candidate " c " item over " $i " is outside its support"); if ($2 + 0 == 0) fail("zero item"); next }
// AWK: /^    blame / { single[c, $2] = ($3 == "unsupported" ? -1 : $3 + 0); next }
// AWK: /^    held / { a = single[c, $2]; b = single[c, $3]; h = $4 + 0; hi = a + b; lo = (a > b ? a : b); if (a < 0 || b < 0) fail("pair of an unsupported sub-digit"); if (h < lo - 1e-9 || h > hi + 1e-9) fail("pair " $2 " " $3 " costs " h " outside [" lo ", " hi "]"); next }
// AWK: /^  estimate / { id = $2; sub(/:$/, "", id); estU[id] = $4 + 0; estC[id] = $6 + 0; next }
// AWK: /^  order / { id = $2; u = $(NF - 2) + 0; v = $NF + 0; if (!(id in firstU)) { firstU[id] = u; firstC[id] = v } else if (less(u, v, lastU[id], lastC[id])) fail("order at " id " is not ascending"); lastU[id] = u; lastC[id] = v; next }
// AWK: END { flush(); print "checked " checked " keys" }

// The seven keys below are checked under each of the four configurations.
// INVARIANTS-COUNT-4: checked 7 keys

// A 16-point dft: the top sub-digit of each end is unsupported.
// SUPPORT: charges of dft roles {{.*}}{i=16, j=16}{{.*}}: local 16 candidates {{[0-9]+}}
// SUPPORT-NEXT: seats:
// SUPPORT-NEXT: supported: in/0:2@4 in/0:2@2 in/0:2@1 out/1:2@4 out/1:2@2 out/1:2@1
// SUPPORT-NEXT: unsupported: in/0:2@8 out/1:2@8
// SUPPORT: check-legality: checked 8
// At the root depth the children offer only their base candidates, which hold
// nothing, so a block supports only the sub-digits it batches.
// ROOT: charges of dft roles {{.*}}{i=16, j=16}{{.*}}: local 16 candidates {{[0-9]+}}
// ROOT-NEXT: seats:
// ROOT-NEXT: supported: in/0:2@4 in/0:2@2 in/0:2@1 out/1:2@4 out/1:2@2 out/1:2@1
// ROOT-NEXT: unsupported: in/0:2@8 out/1:2@8
func.func @dft_16(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// An 8-point dft. Its block(2) candidate transforms the top input sub-digit in
// a 2-point stage, so it supports the two below it and, at the output, only
// the lowest. Everything it charges is one rule overhead (the stages cost 32
// where the dft costs 8: two stages of 8, a twiddle of 8 and a relayout of 8)
// and one exchange of the relayout's 8 elements, each paid once whatever is
// held.
// ITEMS: charges of dft roles {{.*}}{i=8, j=8}{{.*}}: local 8 candidates {{[0-9]+}}
// ITEMS: candidate {{[0-9]+}} from block(array<i64: 2>)
// ITEMS-NEXT: support: in/0:2@2 in/0:2@1 out/1:2@1
// ITEMS-NEXT: compute 24 over: in/0:2@2 in/0:2@1 out/1:2@1
// ITEMS-NEXT: communication 8 over: in/0:2@2 in/0:2@1 out/1:2@1
// ITEMS-NEXT: blame in/0:2@4 unsupported
// ITEMS-NEXT: blame in/0:2@2 32
// ITEMS-NEXT: blame in/0:2@1 32
// ITEMS-NEXT: blame out/1:2@4 unsupported
// ITEMS-NEXT: blame out/1:2@2 unsupported
// ITEMS-NEXT: blame out/1:2@1 32
// Holding two sub-digits pays the same overhead as holding one, so the pair
// costs 32, below the sum of its singletons (64).
// ITEMS-NEXT: held in/0:2@2 in/0:2@1 32
// A candidate whose 4-point stage is itself a block carries that block's
// overhead on the sub-digits it holds, so holding one of them costs more.
// ITEMS: compute 24 over: out/1:2@2
// ITEMS: blame out/1:2@2 64
// At link price 3 the exchange is paid three times over: 24 + 3 * 8.
// LINK: candidate {{[0-9]+}} from block(array<i64: 2>)
// LINK: blame in/0:2@2 48
func.func @dft_8(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// Estimates at single held sub-digits: a sub-digit no candidate supports
// counts as unsupported (one) whatever the candidates cost, and the
// applications are ordered by it, fewest unsupported first.
// ESTIMATE: charges of dft roles {{.*}}{i=16, j=16}{{.*}}
// ESTIMATE: estimate in/0:2@8: unsupported 1
// ESTIMATE: order in/0:2@8 step block{{.*}} unsupported 1
// ESTIMATE: estimate in/0:2@1: unsupported 0
func.func @dft_16_estimates(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// A larger power-of-two dft, with deeper recursion through its blocks.
// SUPPORT: charges of dft roles {{.*}}{i=64, j=64}{{.*}}
// SUPPORT-NEXT: seats:
// SUPPORT-NEXT: supported:
// SUPPORT-NEXT: unsupported: in/0:2@32 out/1:2@32
// SUPPORT: check-legality: checked 12
func.func @dft_64(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// A two-dimensional dft: a block may transform one dimension in each stage, so
// every sub-digit is supported, as the legality check agrees.
// SUPPORT: charges of dft roles {{.*}}{i=4, j=4, k=4, l=4}{{.*}}
// SUPPORT-NEXT: seats:
// SUPPORT-NEXT: supported: in/0:2@2 in/0:2@1 in/1:2@2 in/1:2@1 out/2:2@2 out/2:2@1 out/3:2@2 out/3:2@1
// SUPPORT-NEXT: unsupported:{{$}}
// SUPPORT: check-legality: checked 8
func.func @dft_4x4(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}

// -----

// A dft over the minor dimension with a batch dimension: the batch is peeled,
// so the key is the 16-point one.
// SUPPORT: charges of dft roles {{.*}}{i=16, j=16}{{.*}}
// SUPPORT-NEXT: seats:
// SUPPORT-NEXT: supported:
// SUPPORT-NEXT: unsupported: in/0:2@8 out/1:2@8
func.func @dft_16_batched(%a: tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0 : tensor<4x16xcomplex<f32>>
}

// -----

// A mixed-radix dft.
// SUPPORT: charges of dft roles {{.*}}{i=12, j=12}{{.*}}
// SUPPORT: check-legality: checked
func.func @dft_12(%a: tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [12] : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
  return %0 : tensor<12xcomplex<f32>>
}
