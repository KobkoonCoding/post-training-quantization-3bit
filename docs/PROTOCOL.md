# Protocol

This protocol was fixed before any held-out data were opened. Changes made later, and what was run, are listed in
[DETAILS, scope and conditions](DETAILS.md#scope-and-conditions); every claim below is reported with its outcome in
the first table of [DETAILS, result](DETAILS.md#result).

## Question

**Does re-linearizing the network output error at the current low-bit weights, with Kronecker-factored
Gauss-Newton curvature and damped integer steps on the weight codes ("KGN"), round the weights of small image
networks to 4 and 3 bits better than AdaRound, BRECQ, network-wise soft rounding (NWQ) and one-shot Kronecker
rounding (the YAQA objective), with the same calibration images?**

This is weight-only quantization with float activations: it makes the model file several times **smaller**, not
faster. We report the real packed size (codes, scales, biases) of a file that loads back to the identical network
(`src/kround/pack.py`, `tests/test_pack.py`).

## Setting

Post-training, weight-only quantization. Every convolution and linear layer, first and last included, gets
symmetric per-output-channel integer weights (W4: codes -8..7, W3: -4..3; W2 as a secondary stress test on
ResNet-8). Scales are fixed in advance by minimizing the weight error of nearest rounding and are the same for
every method, so methods differ only in the integer codes. Calibration data carry no labels.

Networks: the TAESD tiny image decoders (github.com/madebyollin/taesd, MIT; 1.22 M weights in 35 convolution
layers), which turn diffusion latents into pictures in browsers and on CPUs, and the MLPerf Tiny
image-classification ResNet-8 (78 k weights). Our PyTorch port of ResNet-8 reproduces the published 87.0% on the
200 official samples (MLPerf Tiny v0.7, arXiv 2106.07597) and gets 87.19% on the full CIFAR-10 test set. TAESD has
been run with 4-bit weights inside a whole diffusion pipeline with Winograd convolutions (Pan et al., CVPR 2025,
arXiv 2412.19867), without a study of the rounding itself.

## Method

Start from GPTQ. Then repeat: measure the true gradient g of the output squared error at the current quantized
weights, and per layer the Kronecker factors H (input second moment) and G (output-side Gauss-Newton, from random
probes). Lower <g, E> + c tr(G E H E') over integer code changes by exact one-coordinate moves. Keep the step only
if the loss falls on the fitting part of the calibration set and does not rise on the held-back part (1/8 of the
calibration images, the guard against overfitting); adapt the damping c by the Levenberg-Marquardt rule.
Variants, chosen on development data only: steps for all layers at once or layer by layer (block Gauss-Seidel);
K-FAC-expand or K-FAC-reduce (Eschenhagen et al., NeurIPS 2023).

At 3 bits the error of earlier layers changes what later layers should do. A one-shot curvature at the float
model cannot see that; the gradient at the quantized point can.

## Closest prior work

- AdaRound (Nagel et al. 2020) and BRECQ (Li et al. 2021) relax rounding to a soft variable and fit layer or block
  outputs; NWQ (Wang et al. 2022) fits the whole network output. All use Adam over 20,000 iterations per unit.
- YAQA (Tseng et al. 2025) and KronQ (2026) round with a Kronecker curvature of the end loss, measured once at the
  float model, without a first-order term. GuidedQuant (2025) weights layer errors by squared end-loss gradients.
  G2PTQ (2026) adds a signed gradient term, of a block-local loss, with a GPTQ solver. PV-Tuning (2024) uses the
  true loss gradient on codes, with a scalar step size.
- ReQuant (2026) and COMQ (2024) move integer codes one at a time against the layer error.
- None of these re-linearizes the whole-network output error at the low-bit point with Kronecker curvature and
  checks each integer step against the measured loss, and the Kronecker and gradient methods are tested on language
  models. Sources: [REFERENCES.md](REFERENCES.md).

## Measures

- Decoders, primary: per-image PSNR of the quantized decoder output against the float decoder output, paired by
  image. Secondary: LPIPS (AlexNet) against the float output; FID and KID (5000 images, Inception-v3) of the
  reconstructions against the original pictures; PSNR against the original pictures.
- ResNet-8, primary: top-1 accuracy on the CIFAR-10 test set (10,000 images). Secondary: agreement with the float
  model's predictions; accuracy on the 200 MLPerf samples.
- Cost: calibration wall time on the same device. Size: packed file bytes.

## Rivals and controls (same scales, same calibration images)

- Round to nearest; GPTQ (activation order, damping 0.01, layers in order with quantized inputs).
- One-shot Kronecker: the YAQA objective with G, H at the float model, solved by the same integer descent.
- PV-Tuning-style code step: true gradient, one scalar step, started from GPTQ.
- AdaRound and BRECQ: a port of the official BRECQ code. `tests/test_brecq_port.py` runs the official code
  (in `tests/third_party/brecq`, MIT) and the port on the same ResNet-8 layer, scales, data and settings, and
  requires the same reconstruction error within 10%.
- NWQ rounding part (annealed softmax, layer-wise activation regularization).
- Controls for what KGN adds: KGN with each code limited to rounding the float weight down or up; NWQ on the pure
  output loss, started from GPTQ codes (candidates code-1, code, code+1); KGN started from the best soft-rounding
  result.

**Equal tuning effort.** Each of AdaRound, BRECQ, NWQ and KGN gets 4 settings on development data, chosen per
network family (decoder: `taesd` at W3, used for both widths; classifier: ResNet-8, per width):
- AdaRound and BRECQ: the official loss with penalty 0.01; and the loss divided by its value at nearest rounding
  with the mean penalty weighted 0.01, 0.1 or 1;
- NWQ: learning rate 0.001, 0.003, 0.01 (published), 0.03;
- KGN: joint or layer by layer, expand or reduce.

**Iterations and crops.** Soft methods use batch 32 and 20,000 iterations per unit on ResNet-8. On decoders, BRECQ
and NWQ with their chosen settings run on development data at 2000, 5000 and 20,000 iterations, and held-out runs
use the smallest count whose development PSNR is within 0.1 dB of the 20,000-iteration run; AdaRound uses BRECQ's
count. On decoders, AdaRound and BRECQ use 32x32 windows of the unit inputs and take the loss on the window
interior, where the unit output is exact (`tests/test_baselines.py::test_crop_interior_is_exact_for_decoder_units`);
NWQ uses 8x8 latent windows (64x64 pictures).

## Data

- Development (all tuning): decoder `taesd` with Imagenette (calibration: train folder; evaluation: 500 val
  images at 128x128). ResNet-8: calibration pool CIFAR-10 train 0-44,999, evaluation train 45,000-49,999.
- Held-out, run once per method and setting chosen on development data: decoders `taesdxl`, `taef1`, `taesd3`,
  `taesd` on the 5000 COCO val2017 images center-cropped to 256x256; ResNet-8 on the CIFAR-10 test set.
- Calibration: 256 Imagenette train images at 128x128 for decoders (never COCO), 1024 CIFAR-10 train images for
  ResNet-8. Seeds 0, 1, 2.

## Claims and decision rule

Primary comparison: decoders `taesdxl` and `taef1` (every rival and control) and ResNet-8, at W3 and at W4. In
each setting KGN **wins** against a rival if (a) its mean primary measure over the three seeds is higher by at
least 0.2 dB PSNR (decoders) or 0.5 accuracy points (ResNet-8), and (b) the 95% paired bootstrap interval of the
difference (resampling held-out images, each image's difference averaged over seeds) lies above zero.

1. KGN wins against every rival (not the controls) in at least 5 of the 6 primary settings.
2. Its calibration time is no more than AdaRound's on the same device.
3. Every held-out number is in `results/` and regenerated by one command.

`taesd` and `taesd3` are secondary: GPTQ, one-shot Kronecker, PV step and KGN only, reported in full.
