#pragma once

#include <utility>

/// Disables indirect-call Control Flow Integrity (CFI / kCFI) checks on the
/// annotated function. Used only for narrow wrappers invoking foreign-language,
/// dynamically resolved, or JIT-compiled function pointers that lack
/// compiler-emitted CFI type metadata.
#if defined(__clang__) && !defined(__apple_build_version__) &&                 \
    __clang_major__ >= 16
#define ENZYMEXLA_NO_SANITIZE_CFI __attribute__((no_sanitize("cfi", "kcfi")))
#elif defined(__clang__) && defined(__has_attribute)
#if __has_attribute(no_sanitize)
#define ENZYMEXLA_NO_SANITIZE_CFI __attribute__((no_sanitize("cfi")))
#else
#define ENZYMEXLA_NO_SANITIZE_CFI
#endif
#else
#define ENZYMEXLA_NO_SANITIZE_CFI
#endif

namespace enzymexla {
namespace detail {

/// Non-deduced identity helper (C++17-compatible equivalent of
/// `std::type_identity`).
template <typename T> struct TypeIdentity {
  using type = T;
};

}  // namespace detail

/// Invokes a foreign-language, dynamically resolved, or JIT-compiled function
/// pointer without indirect-call CFI checks. Parameter types are placed in a
/// non-deduced context so array/VLA arguments decay cleanly to pointer types.
template <typename R, typename... Params>
ENZYMEXLA_NO_SANITIZE_CFI inline R
noCfiCall(R (*fn)(Params...),
          typename detail::TypeIdentity<Params>::type... args) {
  return fn(std::forward<Params>(args)...);
}

}  // namespace enzymexla
