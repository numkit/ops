// include/numkit/builtin/detail/datatypes/types_detail.hpp — shared detail
// declaration between datatypes/types.cpp and register/lang_types.cpp.
#pragma once

#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

[[nodiscard]] bool valuesEqual(const Value &a, const Value &b, bool nanEqual);

} // namespace numkit::builtin::detail
