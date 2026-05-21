from pathlib import Path

import numpy as np
import pytest
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

import hls4ml

test_root_path = Path(__file__).parent


@pytest.fixture(scope='module')
def model():
    model = Sequential()
    model.add(Dense(4, input_shape=(8,), name='linear'))
    model.compile()
    np.random.seed(0)
    model.layers[0].set_weights(
        [np.random.randn(8, 4).astype(np.float32), np.random.randn(4).astype(np.float32)]
    )
    return model


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_mxfp_layername_config(test_case_id, model, backend):
    """LayerName mxfp precision is parsed and emitted in defines.h typedefs."""
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    config['LayerName']['linear']['Precision']['weight'] = 'mxfp<4,3,32,RCEIL>'
    config['LayerName']['linear']['Precision']['result'] = 'mxfp<4,3,32,RCEIL>'
    config['Model']['Precision'] = 'fixed<16,6>'

    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        backend=backend,
        hls_config=config,
        io_type='io_parallel',
        output_dir=output_dir,
    )
    hls_model.write()

    hls_layer = [l for l in hls_model.get_layers() if l.name == 'linear'][0]
    assert 'nnet::mxfp<4, 3, 32, nnet::RCEIL>' in hls_layer.attributes['weight_t'].precision.definition_cpp()
    assert 'nnet::mxfp<4, 3, 32, nnet::RCEIL>' in hls_layer.attributes['result_t'].precision.definition_cpp()

    defines_path = Path(output_dir) / 'firmware' / 'defines.h'
    defines = defines_path.read_text()
    assert 'nnet_utils/nnet_mxfp.h' in defines
    assert 'nnet::mxfp<4, 3, 32, nnet::RCEIL>' in defines

    w2 = Path(output_dir) / 'firmware' / 'weights' / 'w2.h'
    w2_text = w2.read_text()
    assert '{' in w2_text and '}' in w2_text
