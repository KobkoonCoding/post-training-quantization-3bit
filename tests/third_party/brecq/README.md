Official BRECQ code (github.com/yhhhli/BRECQ, MIT license in LICENSE, commit in COMMIT), `quant/` package only.
Used only by `tests/test_brecq_port.py` to check that our AdaRound/BRECQ port reaches the same reconstruction error.
Patches: stub modules in `models/` (quant_block.py imports their class names only); `device = 'cuda'` replaced by the device of the calibration data in layer_recon.py and block_recon.py;
`linklink` (multi-GPU helper) replaced by a stub module. Nothing else changed.
