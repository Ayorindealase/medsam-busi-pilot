import zipfile
import pytest
from medsam_busi.download import extract_busi, check_hash, prepare_inputs


def test_bad_archive_does_not_write_outside_destination(tmp_path):
    archive = tmp_path / 'unsafe.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../escaped.txt', 'bad')
    with pytest.raises(ValueError, match='Unsafe path'):
        extract_busi(archive, tmp_path / 'data')
    assert not (tmp_path / 'escaped.txt').exists()
    assert not (tmp_path / 'data').exists()


def test_extract_layout_and_protect_existing_data(tmp_path):
    archive = tmp_path / 'valid.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for label in ('benign', 'malignant'):
            z.writestr(f'Dataset_BUSI_with_GT/{label}/example.png', b'fixture')
    destination = tmp_path / 'Dataset_BUSI_with_GT'
    extract_busi(archive, destination)
    assert (destination / 'benign/example.png').read_bytes() == b'fixture'
    with pytest.raises(FileExistsError):
        extract_busi(archive, destination)


def test_wrong_hash_and_incomplete_existing_folder_fail(tmp_path):
    file = tmp_path / 'file'
    file.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='checksum mismatch'):
        check_hash(file, '0' * 64)
    (tmp_path / 'Dataset_BUSI_with_GT').mkdir()
    with pytest.raises(FileExistsError, match='missing benign'):
        prepare_inputs(tmp_path)


def test_existing_inputs_are_reused_without_network(tmp_path):
    for label in ('benign', 'malignant'):
        (tmp_path / 'Dataset_BUSI_with_GT' / label).mkdir(parents=True)
    checkpoint = tmp_path / 'medsam_vit_b.pth'
    checkpoint.write_bytes(b'existing trusted input')
    data, weights = prepare_inputs(tmp_path)
    assert data.is_dir() and weights == checkpoint
    assert weights.read_bytes() == b'existing trusted input'
