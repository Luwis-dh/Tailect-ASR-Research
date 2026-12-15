"""GPU invocation under owner's R06/gpu.lock; preserve the *existing* CUDA mask.
ceval8 imports the old CPU-only joint8, which empties CUDA_VISIBLE_DEVICES
at import time. Restore the launch mask without editing any signed script.
"""
import os,hashlib
from pathlib import Path
if not __debug__:raise SystemExit('Run without -O')
if __name__=='__main__':
    before=os.environ.get('CUDA_VISIBLE_DEVICES')
    if before is not None and not before.strip():raise RuntimeError('Coordinator must enable the GPU for this job')
    import revoice8 as stage
    assert stage.digest(stage.planpath())=='98b3c89a4bdcc17199cfe33dc5e4145473723cfea61cc3c9fc48d9a790f5579a'
    assert not stage.torch.cuda.is_initialized()
    if before is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    else:os.environ['CUDA_VISIBLE_DEVICES']=before
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==before
    print('[RESTORED] Initial launcher mask. Unchanged sealed script and donor plan.',flush=True)
    stage.main(False)
