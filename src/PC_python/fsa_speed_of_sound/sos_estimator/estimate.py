"""Estimate sound speed from a complete, decoded full synthetic aperture frame."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.signal import hilbert


def estimate(data, speeds, nx, nz, stride, smoothing):
    # Stanford loader output uses seconds, metres and [sample, receive, transmit].
    t = np.asarray(data["t"], dtype=float).ravel()
    apt = np.asarray(data["apt"], dtype=float)
    rf = np.asarray(data["channelData"])
    if (apt.ndim != 2 or apt.shape[1] != 3 or rf.shape != (t.size, len(apt), len(apt))
            or len(t) < 3 or not np.isfinite(apt).all() or not np.isfinite(t).all()):
        raise ValueError("Expected channelData[sample,rx,tx], t[sample], apt[element,3].")
    dt = (t[-1] - t[0]) / (len(t) - 1)
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=0.002, atol=1e-14):
        raise ValueError("t must increase uniformly, in seconds.")
    apt = apt[::stride]
    if len(apt) < 2:
        raise ValueError("Channel stride leaves fewer than two elements.")
    sig = np.ascontiguousarray(rf[:, ::stride, ::stride].T)
    if not np.isfinite(sig).all():
        raise ValueError("Nonfinite channel samples.")
    if np.iscomplexobj(sig):
        sig = sig.astype(np.complex64)
    else:
        sig = hilbert(sig.astype(np.float32), axis=-1)
    # Use a central strip and depths extending beyond the 5–15 mm reporting ROI.
    z = np.linspace(0.003, 0.017, nz)
    center = np.mean(apt[:, 0])
    half_width = min(0.004, np.ptp(apt[:, 0]) / 4)
    x = np.linspace(center-half_width, center+half_width, nx) if nx > 1 else np.array([center])
    points = np.array([(xx, 0, zz) for zz in z for xx in x])
    dist = np.linalg.norm(points[:, None, :] - apt, axis=-1)
    curves = np.full((nz,len(speeds)), np.nan)
    rx = np.arange(len(apt))[None, :]
    # At a pixel use the same elements at every trial speed. Exclude elements
    # whose two-way delay can fall outside the recorded time window.
    aperture = (2*dist/speeds[-1] >= t[0]) & (2*dist/speeds[0] < t[-1])
    n_active = aperture.sum(axis=1)
    valid_pixel = n_active >= 2
    if not valid_pixel.reshape(nz,nx).any(axis=1).all():
        raise ValueError("Incomplete time coverage. Check t, units and acquisition depth.")
    for j, speed in enumerate(speeds):
        focused = np.zeros(dist.shape, np.complex64)
        for tx in range(len(apt)):
            sample = ((dist + dist[:,tx,None]) / speed - t[0]) / dt
            sample = np.clip(sample, 0, len(t)-1.00001)
            i = sample.astype(np.intp)
            frac = (sample-i).astype(np.float32)
            a = sig[tx,rx,i]
            focused += (a + frac*(sig[tx,rx,i+1]-a)) * aperture[:,tx,None]
        focused *= aperture
        energy = n_active * np.sum(abs(focused)**2, axis=1)
        power = abs(focused.sum(axis=1))**2
        cf = np.divide(power, energy, out=np.full_like(power,np.nan),
                       where=(energy > 0) & valid_pixel)
        curves[:,j] = np.nanmean(cf.reshape(nz,nx), axis=1)
    if not np.isfinite(curves).all() or np.any(np.ptp(curves,axis=1)<1e-10):
        raise ValueError("One or more depths have no identifiable coherence peak.")
    peak = np.argmax(curves,axis=1)
    c_avg = speeds[peak]
    # Penalize third differences of average speed, then invert depth / speed.
    D = np.diff(np.eye(nz), n=3, axis=0)
    smooth = np.linalg.solve(np.eye(nz)+smoothing*(D.T@D), c_avg)
    delta_time = np.diff(z/smooth)
    if np.any(delta_time <= 0):
        raise ValueError("Unphysical interval travel time; inspect grid, timing and smoothing.")
    local = np.diff(z)/delta_time
    mid = (z[1:]+z[:-1])/2
    roi = (mid >= .005) & (mid <= .015)
    return dict(z_m=z, x_m=x, speeds_m_s=speeds, cf=curves, avg_m_s=c_avg,
                smooth_avg_m_s=smooth, local_z_m=mid, local_m_s=local,
                roi_mean_m_s=np.mean(local[roi]), boundary_fraction=np.mean((peak==0)|(peak==len(speeds)-1)))


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--frames", default="1", help="1-based frame number or all")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--loader-dir", type=Path, help="directory containing Stanford's ProcessDataFSA_L12_3v.m")
    p.add_argument("--out", type=Path, default=Path("sos_results"))
    p.add_argument("--stride", type=int, default=1, help="take every nth transmit and receive")
    p.add_argument("--nx", type=int, default=9)
    p.add_argument("--nz", type=int, default=43)
    p.add_argument("--speeds", nargs=3, type=float, default=[1460,1620,4], metavar=("MIN","MAX","STEP"))
    p.add_argument("--smoothing", type=float, default=1000)
    args = p.parse_args()
    lo, hi, step = args.speeds
    if not (0 < lo < hi and 0 < step <= (hi-lo)/2 and args.nx >= 1 and args.nz >= 8 and args.stride >= 1 and args.smoothing >= 0):
        p.error("invalid sweep, grid, stride or smoothing")
    if not args.input.is_file():
        p.error(f"File missing: {args.input}")
    frame = args.frames
    if frame != "all" and (not frame.isdecimal() or int(frame)<1):
        p.error("--frames expects all or a positive 1-based index")
    raw = args.input.name.startswith(("DATA_FSA_", "DATA_L12_3v_FSA_")) and not args.input.name.endswith("_channelData.mat")
    if raw and args.inspect:
        from inspect_raw import inspect_raw
        inspect_raw(args.input)
        return
    with ExitStack() as resources:
        native_raw = raw and args.loader_dir is None
        if native_raw:
            import h5py
            from stanford_fsa import StanfordFSA
            if not h5py.is_hdf5(args.input):
                p.error("Native raw reader expects MATLAB v7.3. Use --loader-dir for a classic raw MAT.")
            reader = StanfordFSA(resources.enter_context(h5py.File(args.input, "r")))
            indices = range(1,reader.n_frames+1) if frame=="all" else [int(frame)]
            inputs = [(i,None) for i in indices]
        elif raw:
            tmp = resources.enter_context(tempfile.TemporaryDirectory())
            matlab = shutil.which("matlab")
            if not matlab:
                p.error("Raw decoding needs MATLAB on PATH and Stanford's L12-3v loader. For a decoded MAT use channelData,t,apt.")
            env = dict(os.environ, SOS_INPUT=str(args.input.resolve()), SOS_TMP=tmp,
                       SOS_FRAMES=frame, SOS_INSPECT=str(int(args.inspect)),
                       SOS_LOADER=str(args.loader_dir.resolve()) if args.loader_dir else "")
            subprocess.run([matlab,"-batch","export_raw"], cwd=Path(__file__).resolve().parent,
                           check=True, env=env)
            if args.inspect:
                return
            inputs = [(int(f.stem.split('_')[1]), f) for f in sorted(Path(tmp).glob("frame_*.mat"))]
            if not inputs:
                raise ValueError("Raw decoder produced no frames.")
        else:
            shapes = {name:shape for name,shape,_ in whosmat(args.input)}
            shape = shapes.get("channelData", ())
            if len(shape) not in (3,4):
                p.error("Use a supported raw filename or decoded MATLAB v5/v7 file with channelData,t,apt.")
            n = shape[3] if len(shape)==4 else 1
            print("Decoded tensor:", shape, "| frames:", n)
            if args.inspect:
                return
            indices = range(1,n+1) if frame=="all" else [int(frame)]
            if any(i>n for i in indices):
                p.error("frame index exceeds frame count")
            decoded = loadmat(args.input, variable_names=["channelData","t","apt"])
            inputs = [(i,None) for i in indices]
        args.out.mkdir(parents=True,exist_ok=True)
        rows = []
        for i, path in inputs:
            if native_raw:
                d = reader.read(i,args.stride)
            else:
                d = loadmat(path) if path else decoded.copy()
            if d["channelData"].ndim==4:
                d["channelData"] = d["channelData"][:,:,:,i-1]
            result = estimate(d,np.arange(lo,hi+step*1e-8,step),args.nx,args.nz,1 if native_raw else args.stride,args.smoothing)
            np.savez(args.out/f"frame_{i:03}.npz", **result, stride=args.stride, smoothing=args.smoothing)
            speed, edge = result["roi_mean_m_s"], result["boundary_fraction"]
            print(f"Frame {i}: local 5–15 mm mean {speed:.2f} m/s; {edge:.0%} of depths peak at sweep limits.")
            rows.append([i,speed,edge])
        np.savetxt(args.out/"frames.csv", rows, delimiter=",",header="frame,roi_mean_m_s,boundary_fraction", comments="")
        values = np.array(rows)[:,1]
        print(f"Mean across {len(values)} selected frame(s): {values.mean():.2f} m/s")
        if len(values)>1:
            print(f"Between-frame sample SD: {values.std(ddof=1):.2f} m/s")


if __name__ == "__main__":
    run()
