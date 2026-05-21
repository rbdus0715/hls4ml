MX (Microscaling) precision
===========================

hls4ml supports OCP-style microscaling block floating-point via ``mxfp<E,M,B[,ROUND]>`` in ``HLSConfig``.

Syntax
------

``mxfp<4,3,32,RCEIL>`` means:

- **E=4** — block shared exponent bit-width (scale field)
- **M=3** — per-element mantissa bits (E4M3-style element)
- **B=32** — microscaling block size (one shared exponent per 32 consecutive weights)
- **ROUND** — block quantization rounding: ``RCEIL``, ``RFLOOR``, or ``RNE`` (default)

Example (Keras)
---------------

.. code-block:: python

   import hls4ml

   config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
   config['LayerName']['dense']['Precision'] = {
       'weight': 'mxfp<4,3,32,RCEIL>',
       'result': 'mxfp<4,3,32,RCEIL>',
       'bias': 'fixed<16,6>',
       'accum': 'fixed<32,16>',
   }

See ``examples/mxfp_dense_example.py`` for a runnable script.

Generated C++
-------------

- ``defines.h``: ``typedef nnet::mxfp<4, 3, 32, nnet::RCEIL> dense_weight_t;``
- ``parameters.h``: ``using product = nnet::product::mxfp_mult<...>``
- ``weights/*.h``: brace init ``{scale, mantissa}`` per MX element
- ``nnet_mxfp.h``: struct with ``decode()`` applying block scale

Python quantizer
----------------

.. code-block:: python

   from hls4ml.model.quantizers import MxfpQuantizer

   q = MxfpQuantizer(exp_bits=4, mant_bits=3, block_size=32, rounding_mode='RCEIL')
   quantized = q(numpy_weights)

Auto precision
--------------

``Precision: auto`` does **not** infer MX types. Use explicit ``mxfp<...>`` per layer.

Backends
--------

Vivado, Vitis, oneAPI, Quartus, Catapult, and Libero include ``nnet_mxfp.h`` and ``mxfp_mult``.

Building with Xilinx tools
--------------------------

Code generation (``write()``) does not require Vitis/Vivado. ``build(csim=True)`` needs HLS in ``PATH``:

.. code-block:: bash

   export PATH=$XILINX_VITIS/bin:$PATH
   hls_model.build(csim=True, synth=False)
