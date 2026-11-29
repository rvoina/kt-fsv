# kt-fsv

Version 0.2.2.

Feature Selective Validation (FSV) for paired, real-valued one-dimensional
responses, with multi-DOF component combination and plotting tools.

Implements selected methods from IEEE Std 1597.1-2022; full IEEE conformance
is not claimed.

Requires Python 3.13.5+, NumPy 2.5.2+ and Matplotlib 3.10.1+.

Install from this directory:

```bash
python -m pip install .
```

From a repository checkout, run the transmission-line example using scikit-rf:
equal-length 50 Ω and 45 Ω lines, comparing S11 magnitude in dB and unwrapped
phase in degrees. The script is not included in the wheel or source archive.

```bash
python -m pip install ".[examples]"
python examples/multidof_transmission_line.py --output-dir outputs/multidof
```

The `examples` extra selects scikit-rf 2.2.0. Its corrected coaxial model
generates different inputs and FSV results from earlier runs using 1.8.0.
Retain the complete environment specification when reproducing a particular
run; the RF-library version alone does not fix every dependency.

MIT License. See [LICENSE](LICENSE).
