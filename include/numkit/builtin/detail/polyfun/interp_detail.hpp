// include/numkit/builtin/detail/polyfun/interp_detail.hpp — shared detail
// declarations between polyfun/interpolation.cpp and register/math_interp.cpp.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

enum class Interp1Extrap { Default, Method, Const };

[[nodiscard]] Value interp1Dispatch(const Value &x, const Value &y, const Value &xq,
                                    keel::StringRef method, Interp1Extrap mode,
                                    keel::f64 fill, keel::Allocator *mr);

} // namespace numkit::builtin::detail
