import numpy as np

def cross_sensor(waves, use_increments):
    """The diagonal stores scale, the off-diagonal is signed contemporaneous correlation."""
    i, j = np.triu_indices(waves.shape[-1], k=1)
    chunks = []
    for offset in range(0, len(waves), 48):
        x = waves[offset:offset+48].astype(np.float64)
        if use_increments:
            x = np.diff(x, axis=1)
        x -= x.mean(axis=1, keepdims=True)
        cov = x.transpose(0,2,1) @ x / x.shape[1]
        rms = np.sqrt(np.maximum(0., np.diagonal(cov,axis1=1,axis2=2)))
        scale = rms[:,i] * rms[:,j]
        corr = np.divide(cov[:,i,j], scale, out=np.zeros_like(scale), where=scale>0)
        chunks.append(np.concatenate((np.log1p(rms), corr), axis=1).astype(np.float32))
    return np.concatenate(chunks)
