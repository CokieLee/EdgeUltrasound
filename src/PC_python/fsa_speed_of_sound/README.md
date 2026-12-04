# Coherence-factor sound-speed estimation for FSA RF
Run the commands from the directory containing both extracted folders. Python 3.10+ with NumPy and SciPy. See the sibling examples folder for a Python-only first run.

## Your Stanford Rat1 file
```powershell
py -m pip install -r .\sos_estimator\requirements.txt
$rat = 'C:\Users\ethan\Documents\Duke\Classes\Neuromorphic\Stanford_Murine_RawRFData\Rat1\DATA_FSA_20190318_100446.mat'
py .\sos_estimator\estimate.py "$rat" --inspect
```
The native Python reader uses h5py for the original v7.3 Rat1 acquisition.
```powershell
py .\sos_estimator\estimate.py "$rat" --frames 1 --stride 4 --out .\rat1_quick
py .\sos_estimator\estimate.py "$rat" --frames all --stride 4 --out .\rat1_repeats
```
Use stride 1 for all elements. Stride 4 is a reduced-aperture sampling run (48 of 192 elements across the aperture). The input stays on disk and the decoder loads the receive window of one firing at a time. Each selected frame is decoded independently. The authors' ProcessDataFSA_L12_3v.m selects frame 1, pairs two receive apertures per transmit, rotates hardware channels and averages the overlap. Python extends it to selectable frames. Real RF is combined before the time-axis Hilbert transform; linearity gives the same analytic traces up to floating-point rounding. The geometry, sample interval, waveform-peak and two-way lens offsets follow the supplied MATLAB function. The raw decoder is specific to this sequence. It checks sample limits, frame ordering and aperture-pair layout. Optional --loader-dir selects the older MATLAB adapter for a reference comparison. Use identical grid and stride for that comparison.

## Pure Python input
A decoded MATLAB v5/v7 MAT (not v7.3) can be read directly. Required variables: channelData of shape [time, receive element, transmit element] or [time, receive element, transmit element, frame]; t in seconds with the correct acquisition timing offset; apt of shape [element, 3] in metres. TX and RX are the same physical array in the same order. Pass a decoded file named e.g. scan_channelData.mat. Complex analytic traces are supported directly. A saved frame sum has no repeat axis and cannot be split into original frames. SNN crops, flattened features and B-mode images do not preserve this input layout.

## What is calculated
At every trial speed we apply transmit-plus-receive geometric delays to each focal location, interpolate complex RF samples, sum over transmit events and compute the normalized coherence factor over receive channels. Valid aperture membership is fixed across candidate speeds at each pixel. We average CF laterally, select a maximizing speed for each depth and smooth that path-average profile using a third-difference penalty. The interval speed is delta(z)/delta(z/c_avg), using the smoothed profile. The reported scalar is the mean of local speeds with midpoints from 5 to 15 mm. The program applies the Hilbert transform once per real RF trace to generate analytic samples. The repeated speed sweep uses indexing, interpolation, additions and absolute squares.

This exploratory implementation uses a coarse grid for CPU use. Defaults: 9 lateral positions in a central strip, 43 depths from 3 to 17 mm and 1460–1620 m/s in 4 m/s increments. Use --nx, --nz, --speeds MIN MAX STEP, --smoothing and --stride to change them. Stride 4 uses every fourth TX and RX for a quick run, which may introduce spatial aliasing. Use stride 1 to evaluate the full aperture. Smoothing strength depends on depth sampling. Run comparisons at consistent settings and check sensitivity to refinement. The study used a much larger spatial grid and a wider lateral field. The example is an independent implementation, not a reproduction of the study's reported values.

## Reading the results
frames.csv contains one row per selected frame. A frame NPZ contains the CF surface indexed by depth and trial speed, raw and smoothed path-average speeds, and local speeds at depth midpoints. The boundary fraction indicates how often the maximizing speed landed at the first or last candidate. Frequent boundary hits, implausible local speeds, or substantial changes between repeats merit inspecting CF versus speed and checking timing, sampling, motion and aperture geometry. The program prints the arithmetic mean and (for multiple repeats) sample SD. Each invocation writes the CSV and selected NPZs; use a fresh --out folder to keep settings separate.

Frames are numbered **from 1**. One complete FSA frame contains a sequence of transmit events and all corresponding receive data. A single transmit event is insufficient for this implementation. Repeat frames at a location can be processed separately. The study's ten independent locations per rat are a different level of replication. For multiple files/locations, first summarize good repeats within each file, then summarize locations per rat, recording which location each file represents.

Method: Ali et al., https://doi.org/10.1109/TUFFC.2021.3124479
Author examples: https://github.com/rehmanali1994/DixInversion4MedicalUltrasound
Rat study: Telichko et al., https://doi.org/10.1088/1361-6560/ac4562
Raw data: https://doi.org/10.25452/figshare.plus.28291985
