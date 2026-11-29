"""Functional check only: 20 real images from the main training split."""
import json
import time
from pathlib import Path
import torch
from medsam_busi.experiment import evaluate, train, compare

torch.set_num_threads(2)
root=Path('runs/verification-2026-11-29')
common=dict(root='data/Dataset_BUSI_with_GT',manifest='artifacts/smoke_manifest.json',cache='artifacts/smoke_cache',checkpoint='checkpoints/medsam_vit_b.pth',device='cpu')
timings={}
start=time.monotonic()
a=evaluate(**common,output=root/'baseline',split='val')
timings['baseline_seconds']=time.monotonic()-start
print('Baseline:',json.dumps(a['summary']),flush=True)
start=time.monotonic()
history=train(**common,output=root/'train',epochs=1,seed=2026)
timings['one_epoch_seconds']=time.monotonic()-start
start=time.monotonic()
b=evaluate(**common,output=root/'tuned',decoder=root/'train/best_decoder.pt',split='val')
timings['tuned_evaluation_seconds']=time.monotonic()-start
comparison=compare(root/'baseline/metrics.json',root/'tuned/metrics.json',root/'comparison.json')
(root/'timings.json').write_text(json.dumps(timings,indent=2)+'\n')
print('Fine-tuned:',json.dumps(b['summary']),flush=True)
print('Timings:',json.dumps(timings),flush=True)
print('REAL-DATA SMOKE COMPLETED; six-image internal validation only, not final test results.',flush=True)
