"""Download the verified BUSI mirror and official MedSAM weights on explicit invocation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

BUSI_URL = 'https://www.kaggle.com/api/v1/datasets/download/aryashah2k/breast-ultrasound-images-dataset'
BUSI_SHA256 = '7fffc86a517934da55021f66641d81383058d26a30adb0ffab3780ca7e52d57d'
CHECKPOINT_ID = '1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_'
CHECKPOINT_SHA256 = '34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74'


def check_hash(path, expected):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Download checksum mismatch for {Path(path).name}. No input files were replaced; verify the source/version before retrying.')


def extract_busi(archive, destination):
    """Validate and stage extraction; never replace an existing dataset directory."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'{destination} already exists. Inspect its layout or choose another destination; it will not be overwritten.')
    with tempfile.TemporaryDirectory(prefix='busi-extract-', dir=destination.parent) as folder:
        stage = Path(folder).resolve()
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                path = (stage / info.filename).resolve()
                if not path.is_relative_to(stage) or '\\' in info.filename:
                    raise ValueError('Unsafe path in dataset archive')
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Archive contains a symbolic link')
            if z.testzip() is not None:
                raise ValueError('Corrupt dataset archive')
            z.extractall(stage)
        extracted = stage / 'Dataset_BUSI_with_GT'
        if not all((extracted / label).is_dir() for label in ('benign', 'malignant')):
            raise ValueError('Archive does not contain the expected BUSI folders')
        shutil.move(str(extracted), str(destination))


def prepare_inputs(destination):
    base = Path(destination)
    base.mkdir(parents=True, exist_ok=True)
    data = base / 'Dataset_BUSI_with_GT'
    checkpoint = base / 'medsam_vit_b.pth'
    if data.exists() and not all((data / c).is_dir() for c in ('benign', 'malignant')):
        raise FileExistsError(f'{data} exists but is missing benign/ or malignant/. Check for a nested Dataset_BUSI_with_GT folder; existing data will not be overwritten.')
    if not data.exists():
        print('Downloading BUSI from the public Kaggle mirror (~195 MB)...', flush=True)
        with tempfile.TemporaryDirectory(prefix='busi-download-') as folder:
            archive = Path(folder) / 'busi.zip'
            with urlopen(BUSI_URL, timeout=120) as response, archive.open('wb') as stream:
                shutil.copyfileobj(response, stream)
            if not zipfile.is_zipfile(archive):
                raise ValueError('BUSI source returned a page rather than a ZIP. Download the dataset manually and extract it into the configured folder.')
            check_hash(archive, BUSI_SHA256)
            extract_busi(archive, data)
    else:
        print(f'Using existing dataset: {data}', flush=True)
    if not checkpoint.exists():
        import gdown
        print('Downloading official MedSAM ViT-B weights (~375 MB)...', flush=True)
        with tempfile.TemporaryDirectory(prefix='medsam-download-', dir=base) as folder:
            temporary = Path(folder) / 'medsam_vit_b.pth'
            result = gdown.download(id=CHECKPOINT_ID, output=str(temporary), use_cookies=False)
            if result is None or not temporary.is_file():
                raise RuntimeError('Checkpoint download failed. Use the official MedSAM download folder and place medsam_vit_b.pth in the configured folder.')
            check_hash(temporary, CHECKPOINT_SHA256)
            shutil.move(str(temporary), str(checkpoint))
    else:
        print(f'Using existing checkpoint: {checkpoint}', flush=True)
    print(json.dumps({'DATA': str(data), 'CHECKPOINT': str(checkpoint)}, indent=2), flush=True)
    return data, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    prepare_inputs(args.destination)


if __name__ == '__main__':
    main()
