"""Read the Stanford L12-3v paired-aperture FSA sequence (MATLAB v7.3)."""
import numpy as np


def _object(f, path):
    """Resolve scalar MATLAB struct/cell references, leaving numeric datasets lazy."""
    import h5py
    node = f
    for key in path.split('/'):
        node = node[key]
        if isinstance(node, h5py.Dataset) and h5py.check_dtype(ref=node.dtype):
            if node.size != 1:
                raise ValueError(f"Expected a single MATLAB object at {path}")
            node = f[node[(0,) * node.ndim]]
    return node


def _field(f, path, event=0):
    import h5py
    group, name = path.split('/', 1)
    node = _object(f, group)[name]
    if h5py.check_dtype(ref=node.dtype):
        # h5py exposes MATLAB's dimensions reversed, so C order walks
        # the descriptors in MATLAB linear-index order.
        node = f[node[np.unravel_index(event, node.shape)]]
    a = np.asarray(node[()]).T
    if node.attrs.get('MATLAB_class') == b'char':
        return ''.join(chr(int(x)) for x in a.ravel()).strip()
    return a.item() if a.size == 1 else a


def _assemble(buffer, frame, starts, stops, aperture, elements, n_rays):
    """Apply the source loader's channel rotation, element placement and overlap mean."""
    n_frames, n_ch, rows = buffer.shape
    if not 1 <= frame <= n_frames or starts.shape != (n_rays,2):
        raise ValueError("Unexpected frame or number of aperture pairs.")
    if not (np.all(aperture[:,0] == 1) and np.all(aperture[:,1] == n_rays-n_ch+1)
            and np.all(starts >= 0) and np.all(stops <= rows)
            and np.all(stops-starts == stops[0,0]-starts[0,0]) and stops[0,0]>starts[0,0]):
        raise ValueError("Receive windows differ from the Stanford paired-aperture layout.")
    n_samples = stops[0,0]-starts[0,0]
    rf = np.zeros((n_samples,len(elements),len(elements)),dtype=np.float32)
    for out_tx, tx in enumerate(elements):
        for alt in (0,1):
            offset = aperture[tx,alt]-1
            mask = (elements >= offset) & (elements < offset+n_ch)
            # MATLAB indexes [aperture:end, 1:aperture-1] and places
            # those channels at physical indices aperture:aperture+n_ch-1.
            block = buffer[frame-1,:,starts[tx,alt]:stops[tx,alt]]
            rf[:,mask,out_tx] += block[elements[mask] % n_ch,:].T
        overlap = (elements >= aperture[tx,1]-1) & (elements < n_ch)
        rf[:,overlap,out_tx] *= 0.5
    return rf


class StanfordFSA:
    def __init__(self, file):
        self.file = file
        self.buffer = _object(file,'RcvData')
        self.n_frames, self.n_channels, _ = self.buffer.shape
        self.n_rays = int(_field(file,'P/numRays'))
        if (_field(file,'Trans/name').lower() != 'l12-3v' or
                _field(file,'Trans/units').lower() != 'wavelengths' or
                int(_field(file,'Trans/numelements')) != self.n_rays or
                _object(file,'Resource/Parameters/numRcvChannels')[()].item() != self.n_channels):
            raise ValueError("Expected L12-3v FSA data with matching element and channel counts.")
        self.n_events = 2*self.n_rays
        if _object(file,'Receive')['framenum'].size != self.n_frames*self.n_events:
            raise ValueError("Expected two Receive entries per ray per stored frame.")
        self.freq = 1e6*_field(file,'Trans/frequency')
        c = _object(file,'Resource/Parameters/speedOfSound')[()].item()
        self.positions = _field(file,'Trans/ElementPos')[:,:3] * (c/self.freq)
        self.offset_cycles = _field(file,'TW/peak') + 2*_field(file,'Trans/lensCorrection')

    def read(self, frame, stride):
        if not 1 <= frame <= self.n_frames:
            raise ValueError(f"Frame must be between 1 and {self.n_frames}.")
        f = self.file
        first = (frame-1)*self.n_events
        def column(name):
            return np.array([_field(f,'Receive/'+name,first+i) for i in range(self.n_events)])
        if not (np.all(column('framenum') == frame) and
                np.array_equal(column('acqNum'),np.arange(1,self.n_events+1))):
            raise ValueError("Receive entries are not in expected frame/acquisition order.")
        starts = column('startSample').astype(int).reshape(-1,2)-1
        stops = column('endSample').astype(int).reshape(-1,2)
        apertures = column('aperture').astype(int).reshape(-1,2)
        elements = np.arange(0,self.n_rays,stride)
        depth = _field(f,'Receive/startDepth',first)
        samples_per_wave = _field(f,'Receive/samplesPerWave',first)
        n_time = round(2*(_field(f,'Receive/endDepth',first)-depth)*samples_per_wave)
        if n_time != stops[0,0]-starts[0,0]:
            raise ValueError("Receive timing and sample window disagree.")
        t = (2*depth-self.offset_cycles + np.arange(n_time)/samples_per_wave)/self.freq
        rf = _assemble(self.buffer,frame,starts,stops,apertures,elements,self.n_rays)
        print(f"Frame {frame}/{self.n_frames}: {rf.shape} [samples, RX, TX], "
              f"{1e-6/(t[1]-t[0]):.4f} MHz, t[0]={t[0]*1e6:.4f} us",flush=True)
        return dict(t=t,apt=self.positions[elements],channelData=rf)
