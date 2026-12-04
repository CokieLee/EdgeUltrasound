"""Inspect Verasonics metadata without loading receive samples. Run through estimate.py."""
import struct
import zlib
import numpy as np
from scipy.io import loadmat, whosmat
from scipy.io.matlab import matfile_version

FIELDS = {
    'P': ('numFrames','numRays'),
    'Trans': ('name','numelements','frequency','units','ElementPos','Connector','ConnectorES','lensCorrection','HVMux'),
    'Receive': ('framenum','acqNum','aperture','startSample','endSample','startDepth','endDepth',
                'samplesPerWave','decimSampleRate','sampleMode','Apod'),
    'TX': ('aperture','Apod','Delay','waveform'),
    'TW': ('peak',),
    'Resource': ('Parameters','RcvBuffer'),
    'Event': ('tx','rcv'),
}


def preview(value):
    if hasattr(value, '_fieldnames'):
        return 'fields=' + ','.join(value._fieldnames)
    a = np.asarray(value)
    if a.dtype.kind in 'US':
        return str(a.ravel()[:1].tolist())[:90]
    head = a.ravel(order='F')[:4].tolist()
    if a.size == 1:
        return str(head[0])
    return f'shape={a.shape}, first={head}'


def classic_buffer(path):
    # Read only the prefix of each top-level variable. MATLAB v5 compressed
    # matrices lack trailing 8-byte padding. RcvData is a cell of numeric arrays.
    with open(path,'rb') as f:
        header=f.read(128)
        endian='<' if header[126:128]==b'IM' else '>'
        def tag(buf,i):
            kind,size=struct.unpack_from(endian+'II',buf,i)
            if kind>65535:
                kind,size=struct.unpack_from(endian+'HH',buf,i)
                return kind,buf[i+4:i+4+size],i+8
            return kind,buf[i+8:i+8+size],i+8+((size+7)//8)*8
        def matrix(buf,i):
            _,flags,i=tag(buf,i+8)
            _,dims,i=tag(buf,i)
            _,name,i=tag(buf,i)
            return (name,struct.unpack_from(endian+'I',flags)[0]&255,
                    np.frombuffer(dims,dtype=endian+'i4').tolist(),i)
        while len(raw:=f.read(8))==8:
            kind,size=struct.unpack(endian+'II',raw)
            start=f.tell()
            if kind not in (14,15):
                return None
            data=f.read(min(8192,size))
            buf=zlib.decompressobj().decompress(data,8192) if kind==15 else raw+data
            if len(buf)>=64:
                name,cls,dims,i=matrix(buf,0)
                if name==b'RcvData':
                    return matrix(buf,i)[2] if cls==1 else dims
            f.seek(start+(size if kind==15 else ((size+7)//8)*8))


def buffer_shape(shape):
    print('RcvData first numeric buffer (MATLAB axis order):',tuple(shape))
    if len(shape) in (2,3):
        print('Stored buffer frames:',shape[2] if len(shape)==3 else 1)


def inspect_raw(path):
    if matfile_version(str(path))[0] != 2:
        print('Format: classic MAT')
        print('Top-level variables:', ', '.join(n for n,_,_ in whosmat(path)))
        try:
            shape=classic_buffer(path)
            if shape:
                buffer_shape(shape)
        except (ValueError, struct.error, zlib.error, OverflowError):
            print('Buffer shape unavailable from header.')
        data=loadmat(path,variable_names=list(FIELDS),struct_as_record=False,squeeze_me=True)
        for group, fields in FIELDS.items():
            if group not in data:
                continue
            entries=np.asarray(data[group],dtype=object).ravel(order='F')
            print(f'{group} entries: {len(entries)}')
            for field in fields:
                vals=[getattr(obj,field) for obj in entries[:4] if hasattr(obj,field)]
                if vals:
                    values = vals if field in ('rcv','tx','aperture','startSample','endSample') else vals[:1]
                    print(f'  {field}:', ' | '.join(preview(v) for v in values))
        return
    import h5py
    print('Format: MATLAB v7.3 / HDF5')
    with h5py.File(path,'r') as f:
        print('Top-level variables:', ', '.join(k for k in f if not k.startswith('#')))
        def first(obj):
            if isinstance(obj,h5py.Dataset) and h5py.check_dtype(ref=obj.dtype):
                ref=obj[(0,)*obj.ndim]
                return f[ref] if ref else None
            return obj
        if 'RcvData' in f:
            buf=first(f['RcvData'])
            if isinstance(buf,h5py.Dataset):
                buffer_shape(buf.shape[::-1])
                print('Sample type:',buf.dtype)
        for name,fields in FIELDS.items():
            if name not in f:
                continue
            group=first(f[name])
            if not isinstance(group,h5py.Group):
                continue
            print(name)
            for field in fields:
                if field not in group:
                    continue
                stored=group[field]
                obj=first(stored)
                if isinstance(obj,h5py.Group):
                    value='fields='+','.join(obj.keys())
                elif isinstance(obj,h5py.Dataset):
                    # Print only small metadata arrays, including a single
                    # referenced event. Never dereference a receive sample slab.
                    if obj.size>2048:
                        value=f'MATLAB shape={obj.shape[::-1]}'
                    else:
                        a=np.asarray(obj[()]).T
                        if obj.attrs.get('MATLAB_class')==b'char':
                            value=''.join(chr(int(c)) for c in a.ravel())[:100]
                        else:
                            value=preview(a)
                else:
                    value='empty'
                print(f'  {field}: {value}', end='')
                if obj is not stored and isinstance(stored,h5py.Dataset):
                    print(f' ({stored.size} entries)',end='')
                print()
