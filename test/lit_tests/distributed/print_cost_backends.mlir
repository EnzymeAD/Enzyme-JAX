// RUN: enzymexlamlir-opt --distributed-print-cost-backends %s -o /dev/null 2>&1 | FileCheck %s %if cost-backend-echo %{--check-prefix=ECHO%} %else %{--check-prefix=DEFAULT%}

// The binary lists the in-house backend's names, plus an optional backend's
// name only when its build flag linked it in.
// DEFAULT: remark: cost backends: cpu, roofline{{$}}
// ECHO: remark: cost backends: cpu, echo, roofline{{$}}
module {
}
