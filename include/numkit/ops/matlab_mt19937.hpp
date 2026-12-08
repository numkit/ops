// toolboxes/builtin/src/math/random/matlab_mt19937.hpp
//
// reference engine-canonical MT19937 RNG.
//
// Reference: Matsumoto & Nishimura, "Mersenne Twister: A 623-Dimensionally
// Equidistributed Uniform Pseudo-Random Number Generator", 1998.
// http://www.math.sci.hiroshima-u.ac.jp/~m-mat/MT/MT2002/CODES/mt19937ar.c
//
// reference engine's `rng(seed, 'twister')` (the default since R2011a) seeds via
// `init_by_array(seed_as_length_1_array)` and generates uniform doubles
// via `genrand_res53` (53-bit precision: combine two uint32 draws).
//
// Why not std::mt19937?
//   - std::mt19937 is the same algorithm but the seed-to-state mapping
//     differs from reference engine's init_by_array (std uses a single-uint32
//     seed expansion that is implementation-defined between libstdc++
//     / libc++ / MSVC).
//   - std::uniform_real_distribution's uint32 -> double conversion is
//     implementation-defined too.
//
// This implementation IS bit-identical with reference engine R2025b's rng() +
// rand() chain on probed seeds (0, 42, 12345).

#pragma once

#include <keel/core.h>
#include <keel/random.h>

namespace numkit::ops {

class MatlabMT19937 {
public:
    // ── UniformRandomBitGenerator concept ─────────────────────────
    using result_type = keel::u32;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return 0xFFFFFFFFUL; }
    result_type operator()() { return genUint32(); }

    // Default constructor seeds with reference engine's rng('default').
    // reference engine silently maps seed=0 to MT default seed=5489 (the
    // historic Matsumoto-Nishimura "magic" default), so the actual
    // state[0] is 5489 even though state.Seed reports 0.
    MatlabMT19937() { seed(0); }

    // Seed via single uint32. Bit-identical with reference engine R2025b's
    // `rng(seed, 'twister')`:
    //   rng(0)    -> initGenrand(5489)  [reference engine's seed=0 special case]
    //   rng(N>0)  -> initGenrand(N)     [direct]
    void seed(keel::u32 s) {
        // reference engine's quirk: seed 0 maps to MT default 5489.
        // (Verified empirically: rng(0); rand() == 0.8147236863931789
        //  which matches initGenrand(5489), not initGenrand(0).)
        mt_.seed(s == 0 ? 5489u : s);
    }

    // Generate next uint32 from the MT stream.
    keel::u32 genUint32();

    // Generate next 53-bit double in (0, 1) -- two uint32 draws combined.
    // This is what reference engine's rand() returns under 'twister'.
    keel::f64 genRes53();

    // State serialisation -- 624 uint32 state words + the index pointer.
    // Used by rng() to snapshot/restore.
    static constexpr keel::usize STATE_SIZE = keel::random::Mt19937::kStateSize;
    void getState(keel::u32 out[STATE_SIZE], keel::i32 &outIndex) const;
    void setState(const keel::u32 in[STATE_SIZE], keel::i32 inIndex);

private:
    keel::random::Mt19937 mt_;
};

} // namespace numkit::ops
