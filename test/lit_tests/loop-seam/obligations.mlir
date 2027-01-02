// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='carries=true' -o /dev/null | FileCheck %s --check-prefix=MODEL
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" obligations=true' -o /dev/null | FileCheck %s --check-prefix=LEDGER
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" near-miss=in-place-output' -o /dev/null | FileCheck %s --check-prefix=INPLACE
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" near-miss=unwritten-from-input' -o /dev/null | FileCheck %s --check-prefix=UNWRITTEN
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" near-miss=halo-short' -o /dev/null | FileCheck %s --check-prefix=HALO
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" near-miss=no-tail' -o /dev/null | FileCheck %s --check-prefix=NOTAIL
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" near-miss=odd-band-count' -o /dev/null | FileCheck %s --check-prefix=ODDBANDS
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" near-miss=publish-version-buffer' -o /dev/null | FileCheck %s --check-prefix=PUBLISH
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" near-miss=late-publish' -o /dev/null | FileCheck %s --check-prefix=LATE
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G slab-rows=8" near-miss=reverse-publish' -o /dev/null | FileCheck %s --check-prefix=ORDER
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G slab-rows=8" near-miss=host-every-plus-one' -o /dev/null | FileCheck %s --check-prefix=INTERVAL
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=L2 slab-rows=8 band=2 backpressure=2 protocol=graph" near-miss=drop-edge' -o /dev/null | FileCheck %s --check-prefix=EDGE
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G horizon=4" near-miss=checkpoint-two-buffers' -o /dev/null | FileCheck %s --check-prefix=CKPT

// A near miss changes one decision of a plan and must be rejected with the
// failed obligation and a witness. @every2 and @every4 read a 1-D stencil back
// every 2 or 4 iterations, @plain never, and @counter while a decision holds.

#first = affine_set<(d0) : (d0 == 0)>
module {
  llvm.func @every2(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cp = arith.constant 2 : index
    %cq = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 1] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %phase = arith.remui %t, %cp : index
      %observe = arith.cmpi eq, %phase, %cq : index
      scf.if %observe {
        %from = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy %host, %from, %c4 : memref<1xf32>, memref<?xf32, 1>
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %seen = memref.load %host[%c0] : memref<1xf32>
    llvm.return %seen : f32
  }

  llvm.func @every4(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cp = arith.constant 4 : index
    %cq = arith.constant 3 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 1] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %phase = arith.remui %t, %cp : index
      %observe = arith.cmpi eq, %phase, %cq : index
      scf.if %observe {
        %from = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy %host, %from, %c4 : memref<1xf32>, memref<?xf32, 1>
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %seen = memref.load %host[%c0] : memref<1xf32>
    llvm.return %seen : f32
  }

  llvm.func @plain(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 1] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %seen = memref.load %host[%c0] : memref<1xf32>
    llvm.return %seen : f32
  }

  llvm.func @counter(%tmax: i32, %tol: f32, %a: !llvm.ptr, %b: !llvm.ptr, %res: !llvm.ptr, %mark: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %half = arith.constant 5.000000e-01 : f32
    %true = arith.constant true
    %false = arith.constant false
    %host = memref.alloca() : memref<1xf32>
    %n = arith.index_cast %tmax : i32 to index
    %r:5 = affine.for %t = 0 to %n iter_args(%src = %a, %dst = %b, %steps = %c0_i32, %all = %c0_i32, %go = %true) -> (!llvm.ptr, !llvm.ptr, i32, i32, i1) {
      %s2 = arith.select %go, %dst, %src : !llvm.ptr
      %d2 = arith.select %go, %src, %dst : !llvm.ptr
      %inc = arith.addi %steps, %c1_i32 : i32
      %k = arith.select %go, %inc, %steps : i32
      %every = arith.addi %all, %c1_i32 : i32
      %next = scf.if %go -> (i1) {
        %w0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%i) = (0) to (32) {
            %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
            %l = affine.load %in[%i] : memref<?xf32>
            %h = affine.load %in[%i + 2] : memref<?xf32>
            %s = arith.addf %l, %h : f32
            %v = arith.mulf %s, %half : f32
            affine.store %v, %out[%i + 1] : memref<?xf32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %w1 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%i) = (0) to (32) {
            affine.if #first(%i) {
              %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
              %x = affine.load %out[1] : memref<?xf32>
              %rv = "enzymexla.pointer2memref"(%res) : (!llvm.ptr) -> memref<?xf32>
              affine.store %x, %rv[0] : memref<?xf32>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %dv = "enzymexla.pointer2memref"(%res) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy  %host, %dv, %c4 : memref<1xf32>, memref<?xf32, 1>
        %got = affine.load %host[0] : memref<1xf32>
        %more = arith.cmpf ogt, %got, %tol : f32
        scf.yield %more : i1
      } else {
        scf.yield %false : i1
      }
      affine.yield %s2, %d2, %k, %every, %next : !llvm.ptr, !llvm.ptr, i32, i32, i1
    }
    llvm.return %r#3 : i32
  }

}

// LEDGER-LABEL: loop-seam: @plain
// LEDGER:       verdict: accepted
// LEDGER:       obligation L1.iterations discharged by simulation:
// LEDGER:       obligation L2.entry discharged by simulation:
// LEDGER:       obligation L2.unwritten discharged by simulation:
// LEDGER:       obligation L3.alias discharged by run-time guard: the bases do not overlap [guards: byte ranges of the bases checked at run time]
// LEDGER:       obligation L6.bind#u3 discharged by simulation: after the loop the other buffer holds F^(T - 1) [u3 bind: {{.*}}]
// LEDGER:       obligation L1.temporal-body discharged by checkTemporalPlan:
// LEDGER:       obligation L1.tiles discharged by template: emitTemporalKernel has one block per tile
// LEDGER:       obligation L2.forward discharged by checkTemporalPlan: {{.*}} [facts: 2 state reads from a write one iteration back
// LEDGER:       obligation L2.halo discharged by checkHalo:
// LEDGER:       obligation L2.box discharged by checkBoxes:
// LEDGER:       obligation L3.block-output discharged by checkTemporalPlan, simulation:
// LEDGER:       obligation L5.barriers discharged by template:
// LEDGER-NOT:   obligation {{.*}} open

// INPLACE-LABEL: loop-seam: @plain
// INPLACE:       near miss in-place-output: applied
// INPLACE-NEXT:  verdict: rejected
// INPLACE:       failed L3.block-output legality failure (simulation): {{.*}}: T = 5: R band [0, 2) stores its last level into buffer 0, the buffer its blocks read level 1 from: a block may overwrite cells of its tile that a neighbouring block still reads as halo, and nothing orders the blocks of one launch

// Unwritten slots must be read from their version's buffer, not the band input.
// UNWRITTEN-LABEL: loop-seam: @plain
// UNWRITTEN:       near miss unwritten-from-input: applied
// UNWRITTEN-NEXT:  verdict: rejected
// UNWRITTEN-NEXT:  failed L2.unwritten requirement unsupplied (simulation): {{.*}}: T = 5: R band [0, 2) (level 2) reads the slots no iteration writes of F^1 from buffer 0, which hold the initial contents of buffer 0; the source reads them from buffer 1

// HALO-LABEL: loop-seam: @plain
// HALO:       near miss halo-short: applied
// HALO-NEXT:  verdict: rejected
// HALO-NEXT:  failed L2.halo legality failure (checkHalo): {{.*}}: level 2 reads the producer of use u1 at cell offset 1 in dimension 0, so it needs level 1 up to 1 cells past the tile, which computes only 0

// NOTAIL-LABEL: loop-seam: @plain
// NOTAIL:       near miss no-tail: applied
// NOTAIL-NEXT:  verdict: rejected
// NOTAIL-NEXT:  failed L6.bind#u3 requirement unsupplied (simulation): {{.*}}: T = 4: after the loop buffer 1 must hold F^3 (the other buffer), it holds F^2

// After an odd number of bands the state is not where the source reads it.
// ODDBANDS-LABEL: loop-seam: @plain
// ODDBANDS:       near miss odd-band-count: applied
// ODDBANDS-NEXT:  verdict: rejected
// ODDBANDS-NEXT:  failed L2.entry requirement unsupplied (simulation): {{.*}}: T = 3: source iteration 2 (its reads) reads F^2 from buffer 0, which holds F^0 (at the switch: bands to the source iterations

// A version seen after a band is in the band's output, not the source buffer.
// PUBLISH-LABEL: loop-seam: @every2
// PUBLISH:       near miss publish-version-buffer: applied
// PUBLISH-NEXT:  verdict: rejected
// PUBLISH-NEXT:  failed L6.observe#u2 requirement unsupplied (simulation): {{.*}}: T = 5: the host point after R band [0, 2) reads buffer 0, which holds F^0, not F^2

// LATE-LABEL: loop-seam: @every4
// LATE:       near miss late-publish: applied
// LATE-NEXT:  verdict: rejected
// LATE-NEXT:  failed L3.published legality failure (simulation): {{.*}}: T = 6: the host point after source iteration 5 reads F^4 from buffer 0, which holds F^6, F^4 was there from R band [2, 4) until source iteration 5 wrote F^6

// ORDER-LABEL: loop-seam: @every4
// ORDER:       near miss reverse-publish: applied
// ORDER-NEXT:  verdict: rejected
// ORDER-NEXT:  failed L6.observe#u2 legality failure (simulation): {{.*}}: T = 8: the host receives F^8 before F^4; the source reads them the other way

// Host points one iteration further apart than the period never publish F^4.
// INTERVAL-LABEL: loop-seam: @every4
// INTERVAL:       near miss host-every-plus-one: applied
// INTERVAL-NEXT:  verdict: rejected
// INTERVAL-NEXT:  failed L6.observe#u2 requirement unsupplied (simulation): {{.*}}: T = 4: F^4 never reaches the host

// EDGE-LABEL: loop-seam: @plain
// EDGE:       near miss drop-edge: applied
// EDGE-NEXT:  verdict: rejected
// EDGE-NEXT:  failed L5.edges legality failure (checkEdges): {{.*}}: the anti dependence kernel 0 -> kernel 0 at distance 1 orders the launch 1 phase steps back on slab s - 1 before the one on slab s, but the captured band has no edge (1, -1); the write could overwrite a value the read still needs

// CKPT-LABEL: loop-seam: @counter
// CKPT:       near miss checkpoint-two-buffers: applied
// CKPT-NEXT:  verdict: rejected
// CKPT:       failed L6.C5-restore legality failure (simulation): {{.*}}: T = 2: speculative band 0 after its first iteration [1, 2) overwrites its checkpoint F^0 in buffer 0 with F^2 before the band's decisions are read; an exit inside the band could not restore it

// The source model lists producers, uses, host events, and carries over them.
// MODEL-LABEL: loop-seam: @every4
// MODEL:       source model: 3 producers, 5 uses, 2 host events
// MODEL-NEXT:    producer p0 write 2 of kernel 0, F^(t + 1)
// MODEL-NEXT:    producer p1 initial contents of state buffer 0
// MODEL-NEXT:    producer p2 initial contents of state buffer 1
// MODEL-NEXT:    event e0 host read back of the state, after iteration t when (t + 1) % 4 == 0, reads u2
// MODEL-NEXT:    event e1 after the loop: the loop's results and both state buffers, reads u3 u4
// MODEL-NEXT:    carry c0 the state (buffers 0 and 1): producers p0 p1 p2, uses u0 u1 u2 u3 u4
// MODEL-NEXT:      use u0 compute: read 0 of kernel 0 <- p0 at offset [0], F^t
// MODEL-NEXT:      use u1 compute: read 1 of kernel 0 <- p0 at offset [1], F^t; at the domain's edge the initial contents of its buffer
// MODEL-NEXT:      use u2 observe: F^v for v = p, 2p, ... (p = 4), first 4 bytes (e0)
// MODEL-NEXT:      use u3 bind: after the loop the buffer of version T holds F^T (e1, operand 0)
// MODEL-NEXT:      use u4 bind: after the loop the other buffer holds F^(T - 1) (e1, operand 1)
// MODEL-LABEL: loop-seam: @counter
// MODEL:         producer p3 write 1 of kernel 1 to base 2
// MODEL-NEXT:    event e0 decision to go on, after every iteration, reads u2
// MODEL-NEXT:    event e1 after the loop: the loop's results and both state buffers, and the bases outside the state the loop writes, reads u3 u4 u5
// MODEL:           use u0 compute: kernel 1 reads what kernel 0 wrote 0 iteration(s) back, F^(t + 1)
// MODEL-NEXT:      use u1 compute: kernel 0 reads what kernel 0 wrote 1 iteration(s) back, F^t
// MODEL-NEXT:      use u2 control: the decision after iteration t reads 4 bytes of base 2 computed from F^(t + 1) (e0)
// MODEL:         carry c1 base 2, outside the state: producers p3, uses u5
// MODEL-NEXT:      use u5 bind: after the loop base 2 holds the last value the loop writes to each byte, and its entry contents in the bytes no iteration writes (e1, operand 2)
// MODEL:         stated, not checked: the bases outside the state the loop writes are read after the loop
// MODEL-NOT:     stated, not checked
