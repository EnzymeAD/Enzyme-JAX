// RUN: enzymexlamlir-opt --distributed-print-cost-backends %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --distributed-print-cost-backends %s -o /dev/null 2>&1 | FileCheck %s %if cost-backend-echo %{--check-prefix=ECHO%} %else %{--check-prefix=NO-ECHO%}
// RUN: enzymexlamlir-opt --distributed-print-cost-backends %s -o /dev/null 2>&1 | FileCheck %s %if cost-backend-xla-gpu %{--check-prefix=XLA-GPU%} %else %{--check-prefix=NO-XLA-GPU%}

// The binary lists the in-house backend's names, plus an optional backend's
// name only when its build flag linked it in.
// CHECK: remark: cost backends: cpu, {{(.*, )?}}roofline{{(, .*)?$}}
// ECHO: remark: cost backends: {{.*}}echo
// NO-ECHO-NOT: echo
// XLA-GPU: remark: cost backends: {{.*}}xla_gpu
// NO-XLA-GPU-NOT: xla_gpu
module {
}
