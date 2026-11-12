// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="check-legality=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SUPPORT
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="check-legality=true policy=all" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SUPPORT
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="check-legality=true policy=strict frontier-size=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SUPPORT
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="depth=root" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ROOT
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=all candidates=true blame=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ITEMS
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=all candidates=true blame=true link-price=3" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LINK
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="estimates=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ESTIMATE
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=strict frontier-size=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=STRICT1
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=strict frontier-size=4" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=STRICT4
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=soft-cover frontier-size=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SOFT1
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="policy=soft-cover frontier-size=4" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SOFT4
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="check-greedy=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=GREEDY
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="max-items=1 check-legality=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SUPPORT
// RUN: sed -n 's|^// AWK: ||p' %s > %t.awk
// RUN: for depth in recursive root; do for link in 1 3; do for config in "soft-cover 1" "soft-cover 4" "strict 1" "strict 4" "all 8"; do set -- $config; enzymexlamlir-opt --split-input-file --verify-each --distributed-print-charges="depth=$depth link-price=$link policy=$1 frontier-size=$2 candidates=true blame=true estimates=true" %s 2>&1 >/dev/null | awk -v policy=$1 -v size=$2 -f %t.awk | sed "s/^/$depth $link $1 $2: /"; done; done; done | FileCheck %s --check-prefix=INVARIANTS --implicit-check-not=violation

// distributed-print-charges reports the charge frontier of each op's (or
// grammar term's) key: candidate derivations of the key, each with the
// sub-digits it supports and its overhead itemized by the sub-digits that
// force it, and per level of held sub-digits the best score and the seats. A
// sub-digit is `in/` or `out/` and then <axis>:<extent>@<stride> of the key's
// axis. The element pricer charges a key its element count, so the overheads
// below are hand-derived from those.
//
// Support: a sub-digit is supported when some candidate can hold it, and the
// printer checks that against Legality::admits for each sub-digit of extent 2
// held alone, under every policy: a bounded frontier loses no sub-digit. A 1-D
// dft of N points always transforms its top input sub-digit in the first stage
// and writes its top output sub-digit in the last, so those two are the
// unsupported ones. With a second transformed dimension a block can transform
// each dimension in a separate stage, and every sub-digit is supported.
//
// Items: the items of one block candidate, the overhead of holding each
// sub-digit alone, and of holding a pair: a pair pays the overhead both force
// once, so it costs less than the sum of its singletons. Coefficients are the
// volume and number of the relayouts a sub-digit takes part in.
//
// Policies: under `strict` and `soft-cover` a level keeps at most
// `frontier-size` seats; `all` keeps every candidate that scores there.
//
// Invariants: over every printed key, at both depths, two link prices and each
// policy (the awk program below):
//   - every seat is a candidate, and a level has at most `size` seats unless
//     the policy is `all`;
//   - a level's best is the least score over the candidates, checked at the
//     levels of one or two held sub-digits (1,0), (0,1) and (1,1);
//   - every item lies inside its candidate's support;
//   - a held pair costs at least the more expensive singleton and at most
//     their sum;
//   - the estimate at a held sub-digit is the least (unsupported, cost) over
//     the seats of every level, and the applications ordered at it ascend;
//   - no amount is infinite.
// AWK: function fail(msg) { print "violation: key " keys ": " msg }
// AWK: function less(u1, c1, u2, c2) { return u1 < u2 || (u1 == u2 && c1 < c2 - 1e-9) }
// AWK: function near(a, b) { return (a - b) < 1e-9 && (b - a) < 1e-9 }
// AWK: function check(level, got, want) { if (want == "") { if (got != "") fail("level " level " has a best but no candidate scores there") } else if (got == "" || !near(got + 0, want + 0)) fail("level " level " best " got " is not the least score " want) }
// AWK: function flush(   c, h, s, u, v, bu, bc, n, best) {
// AWK:   if (keys == 0) return
// AWK:   for (s in seatAny) if (s + 0 >= nc) fail("seat " s " is not a candidate")
// AWK:   check("1,0", bestOf["1,0"], b10); check("0,1", bestOf["0,1"], b01); check("1,1", bestOf["1,1"], b11)
// AWK:   for (h in estU) {
// AWK:     bu = 2; bc = 0; n = 0
// AWK:     for (c = 0; c < nc; c++) {
// AWK:       if (nseatAny > 0 && !(c in seatAny)) continue
// AWK:       if (!((c, h) in single)) continue
// AWK:       v = single[c, h]
// AWK:       if (v < 0) { u = 1; v = 0 } else u = 0
// AWK:       if (bu == 2 || less(u, v, bu, bc)) { bu = u; bc = v }
// AWK:     }
// AWK:     if (bu != estU[h] || !near(bc, estC[h])) fail("estimate at " h " is (" estU[h] ", " estC[h] "), the least seat is (" bu ", " bc ")")
// AWK:   }
// AWK:   checked++
// AWK: }
// AWK: / inf( |$)/ { fail("infinite amount") }
// AWK: /remark: charges of/ { flush(); keys++; nc = nseatAny = 0; b10 = b01 = b11 = ""; delete seatAny; delete notHeld; delete bestOf; delete single; delete estU; delete estC; delete firstU; delete firstC; delete lastU; delete lastC; delete sup; next }
// AWK: /^  level / { lv = $2; sub(/:$/, "", lv); bestOf[lv] = $4; n = 0; for (i = 6; i <= NF; i++) { n++; if (!($i in seatAny)) { seatAny[$i] = 1; nseatAny++ } } if (policy != "all" && n > size) fail("level " lv " has " n " seats, more than " size); if (n == 0) fail("level " lv " has no seat"); next }
// AWK: /^  candidate / { c = nc++; delete sup; next }
// AWK: /^    support:/ { for (i = 2; i <= NF; i++) sup[$i] = 1; next }
// AWK: /^    (compute|communication) / { for (i = 4; i <= NF; i++) if (!($i in sup)) fail("candidate " c " item over " $i " is outside its support"); if ($2 + 0 == 0) fail("zero item"); next }
// AWK: /^    blame / { single[c, $2] = ($3 == "unsupported" ? -1 : $3 + 0); if ($4 == "not-held") notHeld[$2] = 1; if ($3 != "unsupported" && $2 ~ /:2@/ && $4 != "not-held") { if ($2 ~ /^in\// && (b10 == "" || $3 + 0 < b10 + 0)) b10 = $3; if ($2 ~ /^out\// && (b01 == "" || $3 + 0 < b01 + 0)) b01 = $3 } next }
// AWK: /^    held / { a = single[c, $2]; b = single[c, $3]; h = $4 + 0; hi = a + b; lo = (a > b ? a : b); if (a < 0 || b < 0) fail("pair of an unsupported sub-digit"); if (h < lo - 1e-9 || h > hi + 1e-9) fail("pair " $2 " " $3 " costs " h " outside [" lo ", " hi "]"); if ($2 ~ /^in\// && $3 ~ /^out\// && $2 ~ /:2@/ && $3 ~ /:2@/ && !($2 in notHeld) && !($3 in notHeld) && (b11 == "" || h < b11 + 0)) b11 = h; next }
// AWK: /^  estimate / { id = $2; sub(/:$/, "", id); estU[id] = $4 + 0; estC[id] = $6 + 0; next }
// AWK: /^  order / { id = $2; u = $(NF - 2) + 0; v = $NF + 0; if (!(id in firstU)) { firstU[id] = u; firstC[id] = v } else if (less(u, v, lastU[id], lastC[id])) fail("order at " id " is not ascending"); lastU[id] = u; lastC[id] = v; next }
// AWK: END { flush(); print "checked " checked " keys" }

// The keys below are checked under each of the twenty configurations.
// INVARIANTS-COUNT-20: checked 7 keys

// A 16-point dft: the top sub-digit of each end is unsupported.
// SUPPORT: charges of dft roles {{.*}}{i=16, j=16}{{.*}}: local 16 candidates {{[0-9]+}}
// SUPPORT: supported: in/0:2@4 in/0:2@2 in/0:2@1 out/1:2@4 out/1:2@2 out/1:2@1
// SUPPORT-NEXT: unsupported: in/0:2@8 out/1:2@8
// SUPPORT: check-legality: checked 8
// At the root depth the children offer only their base candidates, which hold
// nothing, so a block supports only the sub-digits it batches.
// ROOT: charges of dft roles {{.*}}{i=16, j=16}{{.*}}: local 16 candidates {{[0-9]+}}
// ROOT: supported: in/0:2@4 in/0:2@2 in/0:2@1 out/1:2@4 out/1:2@2 out/1:2@1
// ROOT-NEXT: unsupported: in/0:2@8 out/1:2@8
func.func @dft_16(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// An 8-point dft under `all`, whose block(2) candidate transforms the top input
// sub-digit in a 2-point stage. The stages cost 32 where the dft costs 8: two
// stages of 8, a twiddle of 8 and a relayout of 8, so the rule overhead is 24,
// and its relayout exchanges 8 elements once whatever is held. The candidate
// also takes the 4-point stage's seat, which brings that stage's own overhead
// and exchange on out/1:2@2.
// ITEMS: charges of dft roles {{.*}}{i=8, j=8}{{.*}}: local 8 candidates {{[0-9]+}}
// ITEMS: candidate {{[0-9]+}} from block(array<i64: 2>)
// ITEMS-NEXT: support: in/0:2@2 in/0:2@1 out/1:2@2 out/1:2@1
// ITEMS-NEXT: compute 24 over: in/0:2@2 in/0:2@1 out/1:2@2 out/1:2@1
// ITEMS-NEXT: compute 24 over: out/1:2@2
// ITEMS-NEXT: communication 8 over: in/0:2@2 in/0:2@1 out/1:2@2 out/1:2@1
// ITEMS-NEXT: communication 8 over: out/1:2@2
// The coefficients count the relayouts a sub-digit takes part in: the one
// relayout of the rule for all of them, and the child's for out/1:2@2.
// ITEMS-NEXT: coefficient in/0:2@2 volume 8 latency 1
// ITEMS-NEXT: coefficient in/0:2@1 volume 8 latency 1
// ITEMS-NEXT: coefficient out/1:2@2 volume 16 latency 2
// ITEMS-NEXT: coefficient out/1:2@1 volume 8 latency 1
// ITEMS-NEXT: blame in/0:2@4 unsupported
// ITEMS-NEXT: blame in/0:2@2 32
// ITEMS-NEXT: blame in/0:2@1 32
// ITEMS-NEXT: blame out/1:2@4 unsupported
// Holding the sub-digit that the child's stage also charges costs more.
// ITEMS-NEXT: blame out/1:2@2 64
// ITEMS-NEXT: blame out/1:2@1 32
// Holding two sub-digits pays the same overhead as holding one, so the pair
// costs 32, below the sum of its singletons (64).
// ITEMS-NEXT: held in/0:2@2 in/0:2@1 32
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
// SUPPORT: supported:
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
// SUPPORT: supported: in/0:2@2 in/0:2@1 in/1:2@2 in/1:2@1 out/2:2@2 out/2:2@1 out/3:2@2 out/3:2@1
// SUPPORT-NEXT: unsupported:{{$}}
// SUPPORT: check-legality: checked 8
// Seats per level, at frontier sizes 1 and 4. At size 1 `strict` and
// `soft-cover` each keep one seat per level. At size 4 `strict` fills the level
// with the best pool leaders, while
// `soft-cover` stops once the leaders' regions are covered, so it keeps more
// than one and at most four.
// STRICT1: charges of dft roles {{.*}}{i=4, j=4, k=4, l=4}{{.*}}
// STRICT1: level 0,1: best {{[0-9.]+}} seats: {{[0-9]+$}}
// STRICT1: level 3,3: best {{[0-9.]+}} seats: {{[0-9]+$}}
// STRICT4: charges of dft roles {{.*}}{i=4, j=4, k=4, l=4}{{.*}}
// STRICT4: level 0,1: best {{[0-9.]+}} seats: {{[0-9]+ [0-9]+ [0-9]+ [0-9]+$}}
// SOFT1: charges of dft roles {{.*}}{i=4, j=4, k=4, l=4}{{.*}}
// SOFT1: level 0,1: best {{[0-9.]+}} seats: {{[0-9]+$}}
// SOFT1: level 3,3: best {{[0-9.]+}} seats: {{[0-9]+$}}
// SOFT4: charges of dft roles {{.*}}{i=4, j=4, k=4, l=4}{{.*}}
// SOFT4: level 0,1: best {{[0-9.]+}} seats: {{[0-9]+ [0-9]+( [0-9]+){0,2}$}}
// The greedy scores and pools of every candidate equal exhaustive enumeration.
// GREEDY: charges of dft roles {{.*}}{i=4, j=4, k=4, l=4}{{.*}}
// GREEDY-NOT: differs
// GREEDY: check-greedy: checked {{[1-9][0-9]*}}
// GREEDY: check-greedy over every built key: compared {{[1-9][0-9]*}} standings on {{[1-9][0-9]*}} keys
func.func @dft_4x4(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}

// -----

// A dft over the minor dimension with a batch dimension: the batch is peeled,
// so the key is the 16-point one.
// SUPPORT: charges of dft roles {{.*}}{i=16, j=16}{{.*}}
// SUPPORT: supported:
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
