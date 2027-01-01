# Sources

## Methods compared here

| Source | What it does, and how it relates here | Code license |
|---|---|---|
| GPTQ, Frantar et al. 2023, https://arxiv.org/abs/2210.17323 | rounds one layer at a time, keeping its own output close; our starting point | see https://github.com/IST-DASLab/gptq |
| AdaRound, Nagel et al. 2020, https://arxiv.org/abs/2004.10568 | learns a soft rounding, layer by layer | paper only |
| BRECQ, Li et al. 2021, https://arxiv.org/abs/2102.05426 | soft rounding block by block; reports that fitting the whole network overfits (Table 1) | MIT, https://github.com/yhhhli/BRECQ |
| NWQ, Wang et al. 2022, [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/2c570b0f9938c7a58a612e5b00af9cc0-Abstract-Conference.html) | soft rounding of the whole network at once, goal = error of the final output plus a term for the inner layers (section 3.1); the same goal as ours | see paper |
| YAQA, Tseng et al. 2025, https://arxiv.org/abs/2505.22988 | end-to-end closeness, Kronecker curvature taken once at the full weights, first-order term dropped, each layer rounded once; language models | GPL-3.0 |
| PV-Tuning 2024, https://arxiv.org/abs/2405.14852 | true loss gradient on the codes, one scalar step, few codes per step; language models (run here in a simplified form) | see paper |

## Closest other work (cited, not run)

| Source | What it does, and how it differs |
|---|---|
| G2PTQ, Liu et al. 2026, https://arxiv.org/abs/2609.31009 | signed first-order term at the partly rounded model, but of a block-local loss, with a GPTQ solver and no measured acceptance; language models |
| GuidedQuant, Kim et al. 2025, https://arxiv.org/abs/2505.07004 | layer output error weighted by squared end-loss gradients; no signed first-order term; language models |
| FOEM, Zheng et al. 2026, https://arxiv.org/abs/2507.11017 | first-order term approximated inside layer-wise GPTQ, no backpropagation; language models |
| KronQ, Lee et al. 2026, https://arxiv.org/abs/2607.07964 | Kronecker output factor times input factor, computed once; GPTQ-style solver; language models |
| ReQuant 2026, https://arxiv.org/abs/2608.07019 | exact one-coordinate moves on integer codes, but on the layer error only; language models |
| COMQ 2024, https://arxiv.org/abs/2403.07134 | layer-wise coordinate descent, no backpropagation |
| GPTQ-2D 2026, https://arxiv.org/abs/2607.27042 | two-sided measure tr(G E H E^T) for language models |
| JointQ 2026, https://arxiv.org/abs/2611.20384 | local search over codes and scale, input side only; language models |

## Mathematics

| Source | Used for |
|---|---|
| K-FAC, Martens and Grosse 2015, https://arxiv.org/abs/1503.05671 | the compact curvature estimate G, H |
| K-FAC for convolutions, Grosse and Martens 2016, https://arxiv.org/abs/1602.01407 | the convolution factors of G, H |
| K-FAC-expand and K-FAC-reduce, Eschenhagen et al. 2023, https://arxiv.org/abs/2311.00636 | the two variants compared on development data |
| Nocedal and Wright, *Numerical Optimization*, 2nd ed., Springer 2006 | the damping rule (chapters 4 and 10) |
| Murray and Ng 2010, an algorithm for nonlinear optimization problems with binary variables | the penalty continuation in `src/kround/knwq.py` |

## Measures

| Source | Used for |
|---|---|
| LPIPS, Zhang et al. 2018, https://arxiv.org/abs/1801.03924 | the perceptual measure (AlexNet, v0.1) |
| FID, Heusel et al. 2017, https://arxiv.org/abs/1706.08500 | the distance of the reconstructions to the photos |

## Other work on TAESD

| Source | Relation |
|---|---|
| Pan et al., CVPR 2025, https://arxiv.org/abs/2412.19867 | TAESD with 4-bit weights inside a whole diffusion pipeline, without a study of the rounding |

## Networks and reference numbers

| Source | Used for | License |
|---|---|---|
| TAESD, https://github.com/madebyollin/taesd | the tiny image decoders | MIT |
| MLPerf Tiny 2021, https://arxiv.org/abs/2106.07597 and https://github.com/mlcommons/tiny | the ResNet-8 classifier; reference 87.0% on its 200 performance samples, reproduced here | Apache-2.0 |
