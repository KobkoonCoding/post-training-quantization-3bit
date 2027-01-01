# Shrink an image model {{dec_ratio}}× and keep the picture

Post-training quantization in PyTorch: the trained weights of an image decoder and a small classifier rounded to
3 bits by a new method, with its proofs and six published methods for comparison.

**What it is good for:** storing an image network in a tenth of the space, for a phone, a browser or a small chip,
while its pictures change as little as possible. The decoder tested here, TAESD, draws the live previews of widely
used image generators ([who needs this](docs/DETAILS.md#who-needs-this)).

![A dark card. Project 05, post-training quantization, PyTorch. In large yellow letters: Shrink an image model {{dec_ratio}} times; below it: and keep the picture. Four versions of one unseen photo of a baseball player: the full model; careless 3-bit rounding, stained, {{photo_careless}} dB; NWQ, {{photo_nwq}} dB; NWQ then ours, {{photo_combo}} dB. A box with the goal NWQ and ours share, the damage to the final picture, and what is new: whole-number steps that follow its slope and bend, kept only if it falls. Three numbers: {{dec_ratio}} times smaller, plus {{control_gain_1}} dB after NWQ against NWQ run at least as long, 5,000 unseen photos. Five lines of code.](docs/images/card.png)

By Kobkoon Janngam, mathematician and machine learning researcher, [kobkoon.optimizecoe.com](https://kobkoon.optimizecoe.com)

## Three numbers

- **{{dec_ratio}} times smaller:** {{dec_float_mb}} MB becomes {{dec_w3_mb}} MB. On 5000 unseen photos ours scores {{dec_kgn}} dB of closeness to
  the full model's pictures (higher is closer); careless rounding {{dec_rtn}} dB.
- **+{{control_gain}} dB** when ours runs after NWQ, the strongest of the six published methods tested, against NWQ run at least as long
  (8000 steps: {{dec_after}} against {{dec_nwq8000}} dB).
- **Six published methods** on the classifier and four on the decoder, with equal step budgets and three runs each,
  judged on 5000 unseen photos and the 10,000 CIFAR-10 test images.

## What this project shows

- **Turning compression into optimization:** a search over whole numbers with second-order steps that provably
  never raise the error they are tuned on ([theory](docs/THEORY.md), [code](src/kround/kgn.py)).
- **Comparing fairly:** six published methods with equal step budgets; our AdaRound and BRECQ match the authors'
  code ([check](results/checks/brecq_port.txt)).
- **Reproducible:** `python reproduce.py --report` rebuilds every number on this page from the stored results.
- **Explaining why** with exact measurements ([diagnosis](docs/THEORY.md#6-why-expand-beats-reduce-on-resnet-8-measured-explained)).
- **Matching a published number:** the MLPerf Tiny classifier scores {{r8_perf200}}%, as published
  ([record](results/checks/float_accuracy.json)).

## Try it

With Python 3.12 and a new environment:

```
git clone https://github.com/KobkoonCoding/post-training-quantization-3bit
cd post-training-quantization-3bit
pip install -r requirements.txt -e .
python examples/shrink_a_decoder.py
```

In about 15 seconds on a laptop processor, after a 10 MB download, it decodes an unseen photo with the
full decoder and two 3-bit decoders:

![Three versions of the face of Grace Hopper: the full decoder, sharp; careless 3-bit rounding, smeared with false colors; our 3-bit rounding, clean but softer.](examples/shrunk_decoder.png)

With your own network and a few hundred typical inputs:

```python
from kround.shrink import shrink

small = shrink(net, inputs, bits=3, method="ours")
small.net                          # a rounded copy, ready to run
small.save("net_3bit.safetensors")
```

[What you must supply, and what it cannot take](examples/README.md) · [the same example as a notebook](examples/shrink_a_decoder.ipynb)

## How does it work?

**A weight becomes a 3-bit number.** Each layer stores one scale per row and whole numbers:

```math
W_q = \text{diag}(s)\, Z, \qquad Z_{jk} \in \{-4, -3, \dots, 3\}
```

$W$ are the weights of one layer, $s$ one scale per output channel, $Z$ the stored whole numbers. Choosing $Z$ is the
whole problem: 8 choices for each of {{dec_weights_m}} million weights.

**The usual way looks at one layer at a time.** GPTQ and others keep each layer's output close on the tuning inputs
$X$ it receives:

```math
\min_{Z}\ \lVert (W - W_q)\, X \rVert^2
```

This counts every change equally, seen in the picture or not. Careless rounding ignores even $X$.

**NWQ and ours measure the damage on the final picture**, over $N$ tuning inputs $`x_n`$ of the network $f$:

```math
\min_{Z}\ \frac{1}{N} \sum_{n=1}^{N} \lVert f(x_n; W_q) - f(x_n; W) \rVert^2
```

NWQ (2022) has the same goal, plus a term for the inner layers, and learns a soft rounding by gradient descent.
Ours searches differently: whole-number steps, each kept only if the damage falls, also on inputs set aside for
checking.

**Each step follows the damage's slope and bend.** Changing one layer's whole numbers by $D$ changes its
weights by $E = \text{diag}(s) D$ and the damage by about

```math
\underbrace{\langle g, E \rangle}_{\text{slope}} \;+\; c\; \underbrace{\text{tr}\left(G\, E\, H\, E^\top\right)}_{\text{bend}}
```

$g$ is the exact slope at the present rounded weights, $H$ describes the layer's inputs, $G$ how strongly the final
picture reacts to each of its outputs, and $c$ grows after a failed step. Measured from the full weights instead,
$g$ is $0$; if also $G$ treated all outputs alike ($G = I$), this would be the usual objective, up to a constant.
**$G$ and $g$ make the difference:** they tell each layer which errors the picture will show. Layer by layer, four
passes, starting from GPTQ ([proofs and measurements](docs/THEORY.md)).

## Results

All weights at 3 bits; means of 3 runs. Decoder: closeness in dB on 5000 unseen COCO photos and LPIPS, a
measure of visible difference (lower is better). Classifier (MLPerf Tiny ResNet-8): accuracy on the 10,000 CIFAR-10
test images, {{r8_full}}% at full size.

| Method | Decoder, dB | Decoder, LPIPS | Classifier |
|---|---|---|---|
| Careless rounding | {{dec_rtn}} | {{dec_rtn_lpips}} | {{r8w3_rtn}}% |
| GPTQ, layer by layer (2023) | {{dec_gptq}} | {{dec_gptq_lpips}} | {{r8w3_gptq}}% |
| YAQA, curvature in one shot (2025) | {{dec_kron1}} | {{dec_kron1_lpips}} | {{r8w3_kron1}}% |
| AdaRound (2020) | | | {{r8w3_adaround}}% |
| PV-Tuning, simplified (2024) | | | {{r8w3_pv}}% |
| BRECQ, block by block (2021) | {{dec_brecq}} | {{dec_brecq_lpips}} | {{r8w3_brecq}}% |
| NWQ, whole network (2022) | {{dec_nwq}} | {{dec_nwq_lpips}} | {{r8w3_nwq}}% |
| **Ours** | {{dec_kgn}} | {{dec_kgn_lpips}} | {{r8w3_kgn}}% |
| **NWQ, then ours** | **{{dec_after}}** | **{{dec_after_lpips}}** | **{{r8w3_after}}%** |
| NWQ with 4 times the steps, as long as NWQ then ours | {{dec_nwq8000}} | {{dec_nwq8000_lpips}} | |

Empty cells were not run. NWQ's longer run kept the settings chosen for 2000 steps (not tuned
again). `python reproduce.py --report` rebuilds this table from the stored results in about a
minute; `python reproduce.py` reruns every run of the study, about a day on one GPU.
[All results](docs/DETAILS.md)

## Scope

The study rounds weights only: one image decoder (TAESD-XL) at 3 bits and one classifier (MLPerf Tiny ResNet-8) at
3 and 4 bits, three runs each. The rounded files are smaller while the arithmetic stays 32-bit; for speed, the
standard 8-bit route runs the decoder {{i8_dec_speed1}} times faster on one laptop thread. Other measures, run times
and all conditions: [scope and conditions](docs/DETAILS.md#scope-and-conditions).

## Built on

Baselines: GPTQ ([Frantar and others](https://arxiv.org/abs/2210.17323)), AdaRound
([Nagel and others](https://arxiv.org/abs/2004.10568)), BRECQ ([Li and others](https://arxiv.org/abs/2102.05426)),
NWQ ([Wang and others](https://proceedings.neurips.cc/paper_files/paper/2022/hash/2c570b0f9938c7a58a612e5b00af9cc0-Abstract-Conference.html)),
YAQA ([Tseng and others](https://arxiv.org/abs/2505.22988)). $G$ and $H$ are K-FAC, a standard compact estimate of
curvature ([Martens and Grosse](https://arxiv.org/abs/1503.05671)). Slope terms also appear in [PV-Tuning](https://arxiv.org/abs/2405.14852) and [G2PTQ](https://arxiv.org/abs/2609.31009), for language models.
New here: that search and this comparison on a picture decoder. Networks:
[TAESD](https://github.com/madebyollin/taesd) (MIT), [MLPerf Tiny ResNet-8](https://github.com/mlcommons/tiny)
(Apache 2.0). COCO, CIFAR-10 and Imagenette are downloaded by script; the card's photo has no known copyright
restrictions ([source]({{photo_flickr}})). [All sources](docs/REFERENCES.md)

```bibtex
@software{janngam2026rounding,
  author = {Janngam, Kobkoon},
  title  = {Shrink an image model {{dec_ratio}}× and keep the picture},
  year   = {2026},
  url    = {https://github.com/KobkoonCoding/post-training-quantization-3bit}
}
```

License: [MIT](LICENSE)
