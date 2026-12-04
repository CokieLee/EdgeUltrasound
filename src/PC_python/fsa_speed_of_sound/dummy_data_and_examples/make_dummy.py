"""Deterministic point-scatterer RF at known homogeneous sound speed."""
from pathlib import Path
import numpy as np
from scipy.io import savemat


def generate(speed=1540, seed=163):
    rng = np.random.default_rng(seed)
    x = (np.arange(16)-7.5)*0.0004
    apt = np.column_stack([x,0*x,0*x])
    t = np.arange(900)/32e6
    rf = np.zeros((len(t),len(x),len(x)), np.float32)
    for z in np.linspace(.002,.018,120):
        sx = rng.uniform(-.003,.003)
        d = np.hypot(x-sx,z)
        delay = (d[:,None]+d[None,:])/speed
        dt = t[:,None,None]-delay
        rf += rng.normal()*np.cos(2*np.pi*4e6*dt)*np.exp(-0.5*(dt/0.2e-6)**2)
    frames = np.stack([rf+rng.normal(0,.003,rf.shape) for _ in range(2)],axis=-1)
    return dict(channelData=frames.astype('float32'), apt=apt, t=t, truth_m_s=speed)


if __name__=='__main__':
    savemat(Path(__file__).with_name('dummy_fsa.mat'), generate(),do_compression=True)
