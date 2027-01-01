# Examples

`shrink_a_decoder.py` decodes a photo it never saw (Grace Hopper, public domain, shipped with matplotlib) with the
full TAESD-XL decoder and with two 3-bit versions of the same size: careless rounding, made on the spot, and ours,
made by the full study and stored in `taesdxl_3bit_ours.safetensors` (0.48 MB). It runs in about 15 seconds on a
laptop processor after a 10 MB download. `shrink_a_decoder.ipynb` is the same with its output saved.

With `--tune` it also runs our method from scratch on 12 small crops of the lower half of the photo, one pass, and
judges it on the face. That is a small real case, several minutes on a laptop processor. The study tuned on 256
pictures with four passes on a graphics card.

## With your own network

```python
from kround.shrink import shrink

small = shrink(net, inputs, bits=3, method="ours")
small.net                        # a rounded copy, ready to run
small.save("net_3bit.safetensors")
```

| You supply | Form |
|---|---|
| `net` | a PyTorch module. Every `Conv2d` and `Linear` layer in it is rounded; other layers stay as they are |
| `inputs` | a few hundred typical inputs to the network, as one tensor or a list of batches. The rounding keeps the network's output on them close to the full network's output |
| `bits` | 2 to 8. The study used 3 and 4 |
| `method` | `"careless"` (nearest value), `"gptq"` (layer by layer, Frantar and others, 2023) or `"ours"` |

`"ours"` starts from GPTQ and then changes whole numbers one layer at a time. It keeps a change only if the
squared error of the final output falls. One eighth of `inputs` is held back as a check, so give at least two
batches. `passes` sets how often it goes over all layers (4 in the study). To load a saved file:
`net.load_state_dict(kround.pack.load(path))`.

## What it cannot take

- **Grouped or depthwise convolutions.** They stop with an error.
- **Very wide layers on a small computer.** For each layer it builds two square matrices: one as wide as the
  layer's outputs, one as wide as its inputs times the kernel area. A 3x3 convolution with 512 input channels needs
  a 4608 x 4608 matrix.
- **Faster arithmetic.** Only the stored weights get smaller. The network still computes in 32-bit floating
  point. For speed, use 8-bit integer arithmetic (a standard method, not ours;
  [measurements](../docs/DETAILS.md#faster-on-a-cpu-standard-8-bit-integers-not-our-method)).
- **Other kinds of network.** It was tested on one picture decoder and one small classifier only.
