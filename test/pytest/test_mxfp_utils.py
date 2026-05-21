import numpy as np

from hls4ml.model.types import MxfpPrecisionType
from hls4ml.utils.mxfp_utils import mxfp_cpp_initializer, pack_mxfp_array, suggested_accum_type


def test_mxfp_pack_block_scale():
    p = MxfpPrecisionType(4, 3, 4, 'RNE')
    data = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float32)
    decoded, packed = pack_mxfp_array(data, p)
    assert len(packed) == 4
    assert packed[0].scale == packed[1].scale == packed[2].scale == packed[3].scale
    assert decoded[3] > decoded[0]


def test_mxfp_cpp_initializer_format():
    from hls4ml.utils.mxfp_utils import MxfpPackedElement

    s = mxfp_cpp_initializer(MxfpPackedElement(scale=2, mantissa=0.5))
    assert s.startswith('{')
    assert '2' in s
    assert '5.000000000000e-01' in s


def test_suggested_accum_type():
    w = MxfpPrecisionType(4, 3, 32)
    assert suggested_accum_type(w, data_width=16, data_int=6) == 'fixed<34,10>'
