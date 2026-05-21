#ifndef NNET_MXFP_H_
#define NNET_MXFP_H_

#include "ap_fixed.h"
#include "ap_int.h"

namespace nnet {

enum MxRoundMode { RCEIL, RFLOOR, RNE };

/**
 * OCP Microscaling (MX) element with per-block shared exponent.
 *
 * Template parameters:
 *   E - bits for block shared exponent (scale field)
 *   M - mantissa bits per element (encoded in value fixed-point)
 *   B - microscaling block size (metadata; scale is shared per block of B weights)
 *   R - block-scale rounding mode (metadata for quantization on host)
 */
template <int E, int M, int B, MxRoundMode R> struct mxfp {
    static const int exp_bits = E;
    static const int mant_bits = M;
    static const int block_size = B;
    static const int element_width = 1 + E + M;

    typedef ap_int<E> scale_t;
    typedef ap_fixed<element_width, 2> value_t;

    scale_t scale;
    value_t value;

    mxfp() : scale(0), value(0) {}

    mxfp(scale_t s, value_t v) : scale(s), value(v) {}

    template <class T> mxfp(scale_t s, T v) : scale(s), value(v) {}

    static value_t decode(scale_t sc, value_t mant) {
#pragma HLS INLINE
        if (sc >= 0) {
            return mant << sc;
        } else {
            return mant >> (-sc);
        }
    }

    value_t decoded() const {
#pragma HLS INLINE
        return decode(scale, value);
    }

    operator value_t() const {
#pragma HLS INLINE
        return decoded();
    }
};

} // namespace nnet

#endif
