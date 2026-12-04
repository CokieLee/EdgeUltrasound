# Run the supplied example
Extract the two folders side by side. From their parent folder in PowerShell:
```powershell
py -m pip install -r .\sos_estimator\requirements.txt
py .\sos_estimator\estimate.py .\dummy_data_and_examples\dummy_fsa.mat --inspect
py .\sos_estimator\estimate.py .\dummy_data_and_examples\dummy_fsa.mat --frames all --out .\dummy_results
```
The MAT file contains two complete RF frames, with 16 single-element transmits, 16 receivers and 900 time samples per trace. The same point scatterers are observed twice with independent additive noise. The forward model uses 1540 m/s and a 4 MHz Gaussian-windowed pulse. To regenerate it, run `py .\dummy_data_and_examples\make_dummy.py`. The included reference_output folder holds the actual outputs for the supplied data and default grid. The estimator reads only the signals, time axis and aperture, never the ground truth.

Compare frames.csv with the reference CSV. Small numerical differences are possible. The spread across frames measures repeatability in this stationary toy scene. Compare the mean with 1540 to assess error. A homogeneous simulation does not validate inversion through real tissue layers.

## Sweep sensitivity check
With the supplied default sweep, the two frames give 1531.58 and 1531.62 m/s (mean 1531.60 versus truth 1540). A second check generated the same scene at 1580 m/s. Frame 1 gave 1549.20 m/s with defaults and 1575.41 m/s with 31 lateral points and a 1460–1660 m/s sweep. This sensitivity is one reason to inspect depth profiles before reporting tissue estimates. Repeated-frame agreement alone is insufficient for an accuracy claim.
