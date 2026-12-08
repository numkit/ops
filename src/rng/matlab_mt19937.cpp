// toolboxes/builtin/src/math/random/matlab_mt19937.cpp
//
// reference engine-canonical MT19937 RNG delegating to keel::random::Mt19937.

#include <keel/core.h>
#include <numkit/ops/matlab_mt19937.hpp>

namespace numkit::ops {

keel::u32 MatlabMT19937::genUint32()
{
    return mt_.next_u32();
}

keel::f64 MatlabMT19937::genRes53()
{
    return mt_.next_f64_open();
}

void MatlabMT19937::getState(keel::u32 out[STATE_SIZE], keel::i32 &outIndex) const
{
    const auto res = mt_.get_state(keel::MutArrayRef<keel::u32>(out, STATE_SIZE));
    outIndex = res.is_ok() ? keel::as<keel::i32>(*res) : 0;
}

void MatlabMT19937::setState(const keel::u32 in[STATE_SIZE], keel::i32 inIndex)
{
    const keel::usize idx = (inIndex < 0) ? STATE_SIZE : keel::as<keel::usize>(inIndex);
    (void)mt_.set_state(keel::ArrayRef<keel::u32>(in, STATE_SIZE), idx);
}

} // namespace numkit::ops
