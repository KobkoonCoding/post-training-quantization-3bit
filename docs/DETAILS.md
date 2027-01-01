# KGN: Gauss-Newton rounding of image-network weights to 3 and 4 bits

**Question.** Post-training, weight-only quantization chooses an integer code for every weight. Does
re-linearizing the *network output* error at the current low-bit weights, with Kronecker-factored Gauss-Newton
curvature and damped integer steps on the codes ("KGN"), round small image networks better than AdaRound,
BRECQ, network-wise soft rounding (NWQ) and one-shot Kronecker rounding (the YAQA objective), with the same
calibration images? The protocol (question, data, splits, rivals, measures and claims) is in
[`PROTOCOL.md`](PROTOCOL.md); it was fixed before any held-out data were opened.

This is weight-only quantization with float activations: models become several times **smaller**, not faster.
Speed on a CPU comes from a different, standard route, measured separately below ("Faster on a CPU").

## Who needs this

- **Image generation on ordinary machines.** TAESD is the live-preview decoder of
  [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/10365) and
  [ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/master/latent_preview.py), and ships in
  [Hugging Face Diffusers](https://huggingface.co/docs/diffusers/main/en/api/models/autoencoder_tiny).
- **Machine learning on microcontrollers.** At 3 bits the classifier's file shrinks from 312 kB to 34 kB. ResNet-8
  is the image-classification model of [MLPerf Tiny](https://arxiv.org/abs/2106.07597), the standard benchmark for
  chips with a few hundred kilobytes of memory: there, every weight bit counts.

## The evidence in short

- **Size of the study.** 195 rounding runs, development and held-out, on four networks, about 40 hours of computing, judged on 5000 held-out
  COCO photos and the 10,000 CIFAR-10 test images ([all results](../results/)).
- **Rivals.** Six published approaches on the classifier, four of them also on the decoder: AdaRound, BRECQ, NWQ,
  GPTQ, the one-shot Kronecker rounding of YAQA and a simplified version of the code steps of PV-Tuning; careless
  (nearest) rounding is the floor. "Soft rounding" (AdaRound, BRECQ, NWQ) lets each value slide between its two
  neighbors while it is learned, then fixes it. Our AdaRound and BRECQ code picks exactly the same rounded weights
  as the authors' code on the units we compared ([check](../results/checks/brecq_port.txt)).
- **A published number, reproduced before anything else.** Our copy of the MLPerf Tiny classifier scores 87.0% on
  the benchmark's 200 official test images, exactly the published figure, and 87.19% on all 10,000 test images
  ([record](../results/checks/float_accuracy.json)).
- **Claims fixed in advance**, each with its outcome, are in the first table under "Result".
- **What is proved, and what is measured.** By construction the method never makes the error on its tuning pictures
  worse; why one curvature estimate guides it better than another is measured, not assumed ([THEORY.md](THEORY.md)).
- **The pictures on the page** are chosen by rule, not by eye: of the held-out photos whose license allows showing
  them anywhere, the one where our gain over careless rounding is the median (`scripts/page_data.py`). Only five of the 5000
  carry such a license, so this photo is the median of five, not of all: our gain over careless rounding is 9.8 dB
  on it against 7.4 dB for the median of all 5000, and NWQ leads by 1.2 dB on it against 0.3 dB on average.
  NWQ then ours, shown on the card, is 1.7 dB above NWQ on this photo and 1.4 dB on average.

## Result

<!-- results:start -->
Claims fixed in advance, with their outcome:

| claim | fixed | decision rule | outcome |
|---|---|---|---|
| `kgnseq-expand` beats every rival, by at least 0.2 dB on the decoder and 0.5 points on the classifier | before the held-out data were opened | wins in 5 of the 6 settings named in the protocol | settings won: 0 of 3 ([table](../results/tables/claim_heldout.md)) |
| `kgnseq-expand-after-nwq` run after NWQ, beats NWQ given the same total time (8000 steps), by at least 0.2 dB on the decoder | before its own result | a win against both NWQ runs in this setting | settings won: 1 of 1 ([table](../results/tables/claim_heldout_control.md)) |

Held-out means over calibration seeds (± standard deviation). Decoders: PSNR (dB) of the quantized decoder against the float decoder on 5000 COCO val2017 pictures at 256x256. ResNet-8: CIFAR-10 test accuracy (%).

| taesdxl (PSNR dB) | W3 |
|---|---|
| rtn | 15.65 (n=1) |
| gptq | 19.29 ± 0.08 (n=3) |
| kron1 | 19.06 ± 0.21 (n=3) |
| brecq-official-i2000 | 23.13 ± 0.07 (n=3) |
| nwq-lr0.03-i2000 | 23.52 ± 0.11 (n=3) |
| nwq-lr0.03-i8000 | 23.23 ± 0.33 (n=3) |
| kgnseq-expand | 23.22 ± 0.25 (n=3) |
| kgnseq-expand-after-nwq | 24.97 ± 0.19 (n=3) |

| taef1 (PSNR dB) | W3 |
|---|---|
| rtn | 17.14 (n=1) |
| gptq | 23.26 (n=1) |
| kron1 | 21.53 (n=1) |
| brecq-official-i2000 | 24.45 (n=1) |
| nwq-lr0.03-i2000 | 26.02 (n=1) |
| kgnseq-expand | 25.21 (n=1) |

Other measures on `taesdxl` W3 (held-out, means over seeds), and calibration time on the same kind of GPU (Kaggle, NVIDIA):

| method | n | PSNR dB (higher better) | LPIPS (lower better) | FID vs photos (lower better) | calibration seconds |
|---|---|---|---|---|---|
| rtn | 1 | 15.65 | 0.538 | 202.8 | 0 |
| gptq | 3 | 19.29 | 0.258 | 83.5 | 72 |
| kron1 | 3 | 19.06 | 0.315 | 93.2 | 18 |
| brecq-official-i2000 | 3 | 23.13 | 0.258 | 51.6 | 256 |
| nwq-lr0.03-i2000 | 3 | 23.52 | 0.191 | 44.1 | 358 |
| nwq-lr0.03-i8000 | 3 | 23.23 | 0.193 | 44.5 | 1553 |
| kgnseq-expand | 3 | 23.22 | 0.270 | 53.5 | 1129 |
| kgnseq-expand-after-nwq | 3 | 24.97 | 0.173 | 36.6 | 1026 |

| resnet8 (accuracy %) | W3 | W4 |
|---|---|---|
| rtn | 23.31 (n=1) | 69.88 (n=1) |
| gptq | 82.56 ± 0.73 (n=3) | 85.67 ± 0.36 (n=3) |
| kron1 | 77.18 ± 1.12 (n=3) | 83.98 ± 0.10 (n=3) |
| kron1-from-gptq | 83.29 ± 0.49 (n=3) | 85.89 ± 0.64 (n=3) |
| pv | 82.94 ± 0.20 (n=3) | 85.67 ± 0.36 (n=3) |
| adaround-norm1 | 82.42 ± 1.19 (n=3) | 86.13 ± 0.29 (n=3) |
| brecq-norm1 | 84.26 ± 0.56 (n=3) |  |
| brecq-official |  | 86.07 ± 0.15 (n=3) |
| nwq-lr0.03 | 86.00 ± 0.39 (n=3) | 86.62 ± 0.26 (n=3) |
| kgnseq-expand | 84.20 ± 0.32 (n=3) | 86.52 ± 0.02 (n=3) |
| kgnseq-expand-after-nwq | 86.17 ± 0.21 (n=3) | 86.65 ± 0.17 (n=3) |

<!-- results:end -->

## Faster on a CPU: standard 8-bit integers (not our method)

Our method makes files small but keeps the arithmetic in floating point. To run faster on an ordinary CPU, the usual
route is 8-bit integers for both weights and activations. We followed the ONNX Runtime quantization guide: static quantization in QDQ format, per-channel weight scales, 8-bit unsigned activations
and signed weights (the guide's signed-signed default left 6 of the 9 ResNet-8 convolutions in floating point after
the runtime's graph fusion; the test CPU has the VNNI instructions that avoid the saturation the guide warns of). The
calibration images are those of the rest of the project. The calibration rule (min-max, percentile 99.999 or entropy)
was chosen on development data only: percentile for both networks. Entropy produced files byte-identical to min-max
in this ONNX Runtime version.

The float baseline is the same exported graph after the same pre-processing (layer fusion), run by the same runtime
with the same settings, not plain PyTorch. After the runtime's own graph fusion the 8-bit graphs hold integer
kernels only (ResNet-8: 9 integer convolutions, 3 integer additions, an integer matrix product; decoder: 35 integer
convolutions; `results/int8/build_*.json`); `tests/test_int8.py` checks this. Timing: an Intel Core Ultra
7 255H laptop processor (ONNX Runtime 1.32, CPU only), alone on the machine, one picture at a time, 1 and 4 threads, 20 warm-up runs,
then 7 repeats with float and 8-bit alternating and the order flipped every repeat. Median and range over the 7
repeats; ResNet-8 is timed on 1000 test pictures, the decoder on 100 latents (time multiplied by 10). Quality on the
held-out data: all 10,000 CIFAR-10 test images, and the 5000 COCO pictures against the float decoder's picture.

<!-- int8:start -->
| network | version | file | 1 thread, s per 1000 pictures | 4 threads, s per 1000 pictures | held-out quality |
|---|---|---|---|---|---|
| ResNet-8 | float32 (same runtime) | 316 kB | 0.28 (0.26 to 0.35) | 0.14 (0.12 to 0.16) | accuracy 87.19% |
| ResNet-8 | 8-bit integer | 100 kB | 0.16 (0.14 to 0.22) | 0.15 (0.12 to 0.18) | accuracy 87.09%, same answer as float on 98.63% |
| | 8-bit against float | 3.2x smaller | 1.9x faster (ratio 1.3 to 2.1) | no measurable difference (ratio 0.7 to 1.1) | |
| TAESD-XL decoder | float32 (same runtime) | 4.91 MB | 927 (551 to 1047) | 228 (143 to 278) | reference |
| TAESD-XL decoder | 8-bit integer | 1.32 MB | 215 (157 to 332) | 85 (30 to 95) | PSNR 33.1 dB, LPIPS 0.015 against the float picture |
| | 8-bit against float | 3.7x smaller | 3.3x faster (ratio 2.7 to 4.9) | 2.8x faster (ratio 2.4 to 4.8) | |
<!-- int8:end -->

Speed-ups are the median of the 7 paired ratios (float time over 8-bit time, measured back to back), with their
range. Reading: the 8-bit decoder was faster in every repeat, about 3 times, and its pictures stay 33 dB from the
float decoder's (for comparison, our 3-bit files reach 23 to 25 dB, with float arithmetic). ResNet-8 gains about 2
times on one thread and nothing on four: it needs only 0.3 ms per picture, four threads halve the float time but no
longer help the 8-bit one, so at that size the arithmetic is no longer what limits it. Where the time goes (one
thread, profiled in separate runs that are not timed, `results/int8/profile_*.json`): convolutions take 99% of the
float decoder's time and 87% of float ResNet-8's; in the 8-bit versions the integer convolutions take 94% and 75%,
the rest is upsampling, additions and the conversions between float and integers at the edges. The timed outputs
are checked: the 8-bit ResNet-8 gives the float answer on 98.4% of the 1000 timed pictures, the decoder's timed
pictures are 33.4 dB from the float ones.

The CPU mixes fast and slow cores, so single-thread times depend on where the system places the thread; the ranges
show how much. Reproduce: `python reproduce.py` runs these steps (`scripts/int8_cpu.py`); numbers in
`results/int8/`.

## Method in one paragraph

Start from GPTQ codes. Sweep over the layers; for layer *l* measure the true gradient *g* of the output squared
error at the current low-bit weights, the input second moment *H* and the output-side Gauss-Newton factor *G*
(random probes), then lower `<g, E> + c tr(G E H E')` over integer code changes *E* by exact one-coordinate moves.
Keep the step only if the measured loss falls on the fitting images and does not rise on 1/8 of the calibration
images held back; adapt the damping *c* by the Levenberg-Marquardt rule. The calibration loss never increases.
Layer-by-layer steps (block Gauss-Seidel) matter: per-layer K-FAC is accurate on the decoder (exact Gauss-Newton term
0.54 to 1.47 times the K-FAC term on all 35 layers), but stepping all layers at once overshoots.

## How to run

```
pip install -r requirements.txt -e .   # Python 3.12; the file names the CPU build of PyTorch
python scripts/fetch_models.py          # official weights and the MLPerf sample list, SHA-256 checked
python scripts/prepare_data.py          # downloads and checks COCO val2017, Imagenette and CIFAR-10
python scripts/quick.py                 # quick path: ResNet-8, W3, a few minutes on a CPU
python reproduce.py                     # every run of the study, then tables and pages (about a day on one GPU)
```

## Scope and conditions

- **Settings run.** The protocol named six settings. Three were run on held-out data: the TAESD-XL decoder at 3
  bits (seeds 0-2, plus TAEF1 with seed 0) and ResNet-8 at 3 and 4 bits. Not run: 4-bit decoders, TAESD and TAESD3,
  AdaRound and the PV step on decoders, the control "KGN limited to rounding each weight down or up", NWQ on the pure
  output loss started from GPTQ, the check of the chosen soft-rounding setting against the runner-up at the final
  length, and point 2 of the protocol (calibration time no more than AdaRound's) on decoders. This choice and the
  step budget below were fixed before any held-out decoder result.
- **Step budget.** Every soft-rounding method gets the same budget: 2000 steps per unit on decoders (the papers use
  20,000) and 20,000 on ResNet-8. This replaces the protocol's iteration-curve rule. Longer runs may help the soft
  methods on the decoder.
- **Against NWQ alone.** NWQ scores higher than KGN alone: by 0.3 dB on the decoder (all three seeds) and by 1.8
  points on the classifier at 3 bits. Run after NWQ, KGN adds +1.39, +1.33 and +1.63 dB in the three seeds, also
  better by LPIPS and FID, for NWQ's time plus about 17 minutes. In the equal-time comparison NWQ alone with 8000
  steps scored lower than with 2000; the combination is ahead of it by +1.74 dB [1.72, 1.76], in all three seeds,
  with less total time. NWQ kept the learning rate chosen for 2000 steps (0.03, not tuned again for 8000), and its
  loss on its own tuning pictures was higher in two of three runs: the comparison shows that more steps at the same
  settings do not help NWQ, while the KGN step does (`results/tables/claim_heldout_control.md`).
- **Against BRECQ.** Seed by seed on the decoder, KGN against BRECQ is +0.14, -0.13 and +0.24 dB, a tie; on the
  classifier at 3 bits the two are within 0.1 points. The intervals resample held-out pictures, not calibration sets.
- **Perceptual measure.** On TAESD-XL, KGN alone is behind GPTQ by LPIPS in all three seeds, and behind BRECQ on average: it removes
  stains but smooths fine detail, which squared error rewards. On TAEF1 KGN is ahead of GPTQ by LPIPS. PSNR is the
  primary measure of the protocol, LPIPS the secondary one.
- **Time.** On decoders, on one kind of GPU, KGN takes about three times as long as NWQ (table above). On ResNet-8
  KGN took about 2 minutes against 15 to 85 for the soft methods, on different machines, so no time comparison is
  claimed there.
- **Where the held-out decoder numbers were computed.** On Kaggle's NVIDIA GPUs, with this repository's code and
  the same arguments. Four seed-0 runs were repeated on a laptop's Intel GPU as a check across machines
  (`results/crosscheck/`); GPTQ gives 19.384 dB there and 19.374 dB on Kaggle.
- **Rival settings.** NWQ's best learning rate (0.03) is the largest of the four tried, on both networks, and
  BRECQ's best penalty on ResNet-8 at 3 bits is also at the edge of its grid; both might score higher with a wider
  search. PV-Tuning is run in a simplified form: its code step (true gradient, one scalar step, started
  from GPTQ), without the rest of that method.
- **Variant.** KGN chooses its variant on development data (layer by layer, K-FAC-expand) and runs 4 sweeps.
- **Development-only runs.** `results/tables/dev.md` also lists the timing runs that set the step budget (tags
  `t200`, `t200c8`, `t200c32`, `cpu-t100c8`, `cpu-t100c32`), KGN started from NWQ, and an extension that was not
  carried to held-out data: K-FAC steps on relaxed codes (`knwq`, `src/kround/knwq.py`).
- **Size, not speed.** Weight-only quantization gives smaller files; the arithmetic stays in floating point. The
  8-bit speed above is the standard route, not this method.

## Credits and licenses

TAESD (Ollin Boer Bohan, MIT); MLPerf Tiny ResNet-8 (MLCommons, Apache-2.0); BRECQ official code (Yuhang Li,
MIT), vendored only for the port test; LPIPS (Zhang et al., BSD-2); pytorch-fid (Seitzer, Apache-2.0).

This repository contains rounded copies of other people's weights: `examples/taesdxl_3bit_ours.safetensors` and the
stored codes of the TAESD decoders in `results/` are TAESD weights rounded by us, under TAESD's MIT license
([text and copyright line](licenses/TAESD-MIT.txt), from [madebyollin/taesd](https://github.com/madebyollin/taesd)).
The stored codes of ResNet-8 in `results/` are MLPerf Tiny weights rounded by us, under the Apache License 2.0
([text](licenses/MLPerf-Tiny-Apache-2.0.txt), from [mlcommons/tiny](https://github.com/mlcommons/tiny)). Rounding
to fewer bits is our only change to those weights.

Data are downloaded by `scripts/prepare_data.py`, never copied into this repository: COCO val2017 (annotations
CC BY 4.0; every image keeps the Flickr license its photographer chose), CIFAR-10 and Imagenette. The page shows one COCO
photo whose license entry reads "No known copyright restrictions" (`results/page/licenses.json`, made by
`scripts/photo_licenses.py` from the official annotations). The example's photo of Grace Hopper ships with
matplotlib (US Navy, public domain).
Papers: see [`REFERENCES.md`](REFERENCES.md).
