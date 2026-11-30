import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image

from medsam_busi import predict as inference
from medsam_busi.data import sha256
from medsam_busi.experiment import PREPROCESS_VERSION, compare


@pytest.fixture
def samples(tmp_path):
    image = np.arange(180, dtype=np.uint8).reshape(10, 18)
    mask = np.zeros_like(image); mask[2:6, 4:9] = 255
    Image.fromarray(image).save(tmp_path/'image.png')
    Image.fromarray(mask).save(tmp_path/'mask.png')
    path = tmp_path/'samples.csv'
    path.write_text('id,image,mask,x0,y0,x1,y1\ncase,image.png,mask.png,4,2,9,6\n')
    return tmp_path, path


def test_manual_and_oracle_samples(samples):
    root, path = samples
    rows = inference.read_samples(root, path)
    assert rows[0]['box'] == [4, 2, 9, 6] and rows[0]['prompt'] == 'manual_box'
    path.write_text('id,image,mask\ncase,image.png,mask.png\n')
    with pytest.raises(ValueError, match='Missing box'):
        inference.read_samples(root, path)
    assert inference.read_samples(root, path, True)[0]['box'] == [4, 2, 9, 6]
    Image.fromarray(np.zeros((10,18), np.uint8)).save(root/'mask.png')
    with pytest.raises(ValueError, match='Empty masks'):
        inference.read_samples(root, path, True)


@pytest.mark.parametrize('coords', ['4,2,NaN,6','4,2,19,6','9,2,4,6','4,,9,6'])
def test_invalid_boxes(samples, coords):
    root, path = samples
    path.write_text('id,image,x0,y0,x1,y1\ncase,image.png,'+coords+'\n')
    with pytest.raises(ValueError):
        inference.read_samples(root, path)


def test_duplicates_overlap_and_mask_shape(samples):
    root, path = samples
    rows = inference.read_samples(root, path)
    with pytest.raises(ValueError, match='excluded'):
        inference.read_samples(root, path, excluded={rows[0]['pixel_sha256']})
    path.write_text(path.read_text()+'second,image.png,mask.png,4,2,9,6\n')
    with pytest.raises(ValueError, match='Duplicate'):
        inference.read_samples(root, path)
    path.write_text('id,image,mask,x0,y0,x1,y1\ncase,image.png,mask.png,4,2,9,6\n')
    Image.fromarray(np.zeros((3,3),np.uint8)).save(root/'mask.png')
    with pytest.raises(ValueError, match='dimensions'):
        inference.read_samples(root, path)


class MiniModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_decoder = torch.nn.Linear(1,1)
        self.image_encoder = torch.nn.AdaptiveAvgPool2d((4,4))


def test_predict_baseline_tuned_and_unlabelled(samples, monkeypatch):
    root, path = samples
    torch.set_num_threads(1)
    checkpoint = root/'base.pt'; checkpoint.write_bytes(b'test fixture')
    manifest = root/'train.json'; manifest.write_text('{"records": []}')
    model = MiniModel()
    decoder = root/'decoder.pt'
    identity = {'checkpoint_sha256': sha256(checkpoint), 'manifest_sha256':sha256(manifest), 'preprocess':PREPROCESS_VERSION}
    torch.save({'identity':identity,'decoder':model.mask_decoder.state_dict()}, decoder)
    monkeypatch.setattr(inference,'load_model',lambda *args: MiniModel())
    monkeypatch.setattr(inference,'decode',lambda model,embedding,box: torch.ones(1,1,4,4))
    common = dict(root=root,samples=path,checkpoint=checkpoint,device='cpu')
    base = inference.predict(**common,output=root/'base')
    tuned = inference.predict(**common,output=root/'tuned',decoder=decoder,training_manifest=manifest)
    assert base['n_scored']==1 and tuned['identity']==base['identity']
    assert Image.open(root/'base/predictions/00000.png').size==(18,10)
    assert json.loads((root/'base/run.json').read_text())['status']=='complete'
    assert (root/'base/index.html').is_file()
    assert compare(root/'base/metrics.json',root/'tuned/metrics.json',root/'compare.json')['paired_change']['dice']['mean_delta']==0
    with pytest.raises(FileExistsError):
        inference.predict(**common,output=root/'base')
    with pytest.raises(ValueError,match='training-manifest'):
        inference.predict(**common,output=root/'missing',decoder=decoder)
    manifest.write_text('{"records": [], "changed": true}')
    with pytest.raises(ValueError,match='provenance'):
        inference.predict(**common,output=root/'bad',decoder=decoder,training_manifest=manifest)
    path.write_text('id,image,x0,y0,x1,y1\ncase,image.png,4,2,9,6\n')
    result = inference.predict(**common,output=root/'unlabelled')
    assert result['summary'] is None and result['n_scored']==0 and len(result['predictions'])==1


def test_changed_input_detected(samples):
    root,path=samples
    row=inference.read_samples(root,path)[0]
    Image.fromarray(np.ones((10,18),np.uint8)).save(root/'image.png')
    with pytest.raises(ValueError,match='changed'):
        inference._read_verified(root,row)
