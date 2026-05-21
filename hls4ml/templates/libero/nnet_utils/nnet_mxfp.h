#ifndef NNET_MXFP_H_
#define NNET_MXFP_H_

#include <hls/ap_fixpt.h>
#include <hls/ap_int.h>

namespace nnet {

enum MxRoundMode { RCEIL, RFLOOR, RNE };

template <int E, int M, int B, MxRoundMode R> struct mxfp {
    static const int exp_bits = E;
    static const int mant_bits = M;
    static const int block_size = B;
    static const int element_width = 1 + E + M;

    typedef hls::ap_int<E> scale_t;
    typedef hls::ap_fixpt<element_width, 2> value_t;

    scale_t scale;
    value_t value;

    mxfp() : scale(0), value(0) {}

    mxfp(scale_t s, value_t v) : scale(s), value(v) {}

    template <class T> mxfp(scale_t s, T v) : scale(s), value(v) {}

    static value_t decode(scale_t sc, value_t mant) {
        if (sc >= 0) {
            return mant << sc;
        } else {
            return mant >> (-sc);
        }
    }

    value_t decoded() const { return decode(scale, value); }

    operator value_t() const { return decoded(); }
};

} // namespace nnet

#endif
