"""Fast, subject-scoped BIDS catalog and inheritance indexing."""

import json
import os
from pathlib import Path

import pytest

from qsiplan import index_subject
from qsiplan import metadata as metadata_module
from qsiplan.bids import BIDSInheritanceIndex, find_associated_files, parse_file_entities
from qsiplan.catalog import Bids2TableCatalog


def _dataset(tmp_path, subjects=('01',), runs=1):
    root = tmp_path / 'bids'
    root.mkdir()
    (root / 'dataset_description.json').write_text(
        json.dumps({'Name': 'catalog-test', 'BIDSVersion': '1.10.0'})
    )
    (root / 'dwi.json').write_text(json.dumps({'TotalReadoutTime': 0.05}))
    for subject in subjects:
        for session in ('01', '02'):
            dwi = root / f'sub-{subject}' / f'ses-{session}' / 'dwi'
            fmap = dwi.parent / 'fmap'
            anat = dwi.parent / 'anat'
            dwi.mkdir(parents=True)
            fmap.mkdir()
            anat.mkdir()
            for run in range(1, runs + 1):
                stem = f'sub-{subject}_ses-{session}_run-{run:03d}_dwi'
                (dwi / f'{stem}.nii.gz').touch()
                (dwi / f'{stem}.bval').write_text('0 1000\n')
                (dwi / f'{stem}.bvec').write_text('0 1\n0 0\n0 0\n')
                (dwi / f'{stem}.json').write_text(json.dumps({'PhaseEncodingDirection': 'j-'}))
            fmap_stem = f'sub-{subject}_ses-{session}_dir-PA_epi'
            (fmap / f'{fmap_stem}.nii.gz').touch()
            (fmap / f'{fmap_stem}.json').write_text(json.dumps({'PhaseEncodingDirection': 'j'}))
            (anat / f'sub-{subject}_ses-{session}_T1w.nii.gz').touch()
    return root


def test_catalog_indexes_only_requested_subject_and_session(tmp_path):
    root = _dataset(tmp_path, subjects=('01', '02'))
    catalog = Bids2TableCatalog(root)
    assert catalog.subjects() == ['01', '02']

    data = catalog.subject_data('02', session_filter=('01',))
    assert len(data['dwi']) == 1
    assert len(data['fmap']) == 1
    assert len(data['t1w']) == 1
    assert data['t2w'] == []
    assert all('/sub-02/ses-01/' in path for paths in data.values() for path in paths)

    streamed = dict(catalog.iter_subject_data(['02', '01'], session_filter=('02',), batch_size=1))
    assert list(streamed) == ['02', '01']
    assert all(len(data['dwi']) == 1 for data in streamed.values())


def test_catalog_enumeration_accepts_plus_in_labels(tmp_path):
    """BIDS labels may contain '+' (e.g. template/cohort labels), so the
    directory scan must keep them - while still rejecting non-label names."""
    root = tmp_path / 'bids'
    (root / 'sub-01+2' / 'ses-pre+post' / 'dwi').mkdir(parents=True)
    (root / 'sub-01+2' / 'ses-2').mkdir()
    (root / 'sub-bad_x').mkdir()  # '_' is not a legal label char -> excluded
    catalog = Bids2TableCatalog(root)
    assert catalog.subjects() == ['01+2']  # the '+' label kept, 'bad_x' dropped
    assert catalog.sessions('01+2') == ['2', 'pre+post']


def test_catalog_metadata_inheritance_is_strict(tmp_path):
    root = _dataset(tmp_path)
    catalog = Bids2TableCatalog(root)
    data = catalog.subject_data('01', session_filter=('01',))
    records, issues = index_subject(catalog, data)
    dwi = next(record for record in records if record.is_dwi)
    assert dwi.signature.readout_time == 0.05
    assert dwi.signature.pe_dir == 'j-'
    assert not issues

    sidecar = next((root / 'sub-01/ses-01/dwi').glob('*.json'))
    sidecar.write_text('{not valid JSON')
    _records, issues = index_subject(catalog, data)
    assert any(issue.code == 'invalid-json-sidecar' for issue in issues)


def test_annex_symlinked_data_files_still_resolve_sidecars(tmp_path):
    """Datalad/git-annex data files are symlinks into ``.git/annex/objects``.

    Sidecars (``.json``/``.bval``/``.bvec``) sit beside the *symlink*, not the
    annex object, so inheritance resolution must not follow the symlink out of
    the BIDS tree. Regression test for datalad-cloned datasets reading as
    "PE unknown".
    """
    root = _dataset(tmp_path)
    # Emulate git-annex: move each data NIfTI into an object store outside the
    # BIDS hierarchy and replace it in place with a relative symlink, exactly
    # as `datalad get` leaves them.
    store = tmp_path / 'annex_objects'
    store.mkdir()
    for index, nifti in enumerate(sorted(root.rglob('*.nii.gz'))):
        target = store / f'OBJ-{index}.nii.gz'
        target.write_bytes(nifti.read_bytes())
        nifti.unlink()
        nifti.symlink_to(os.path.relpath(target, nifti.parent))

    dwi_symlink = next((root / 'sub-01/ses-01/dwi').glob('*_dwi.nii.gz'))
    assert dwi_symlink.is_symlink()
    assert dwi_symlink.resolve().parent == store  # resolve() escapes the BIDS tree

    catalog = Bids2TableCatalog(root)
    data = catalog.subject_data('01', session_filter=('01',))
    records, issues = index_subject(catalog, data)
    dwi = next(record for record in records if record.is_dwi)
    assert dwi.signature.pe_dir == 'j-'  # from the sidecar beside the symlink
    assert dwi.signature.readout_time == 0.05  # inherited from root/dwi.json
    assert dwi.max_bval == 1000.0  # from the sibling .bval
    assert not issues


def test_catalog_root_controls_inheritance_when_description_is_missing(tmp_path):
    root = _dataset(tmp_path)
    (root / 'dataset_description.json').unlink()
    catalog = Bids2TableCatalog(root)
    data = catalog.subject_data('01', session_filter=('01',))
    records, _issues = index_subject(catalog, data)
    dwi = next(record for record in records if record.is_dwi)
    assert dwi.signature.readout_time == 0.05


@pytest.mark.parametrize(
    ('path', 'datatype'),
    [
        ('/data/sub-01/dwi/sub-01_dwi.nii.gz', 'dwi'),
        ('/data/sub-01/ses-1/fmap/sub-01_ses-1_dir-PA_epi.nii.gz', 'fmap'),
        ('sub-01/anat/sub-01_T1w.nii.gz', 'anat'),
        # A ``sub-*`` directory above the dataset root is not the subject directory.
        ('/work/sub-01/data/sub-01/ses-1/dwi/sub-01_ses-1_dwi.nii.gz', 'dwi'),
        ('/work/sub-01/data/sub-01/dwi/sub-01_dwi.nii.gz', 'dwi'),
        # Files that are not in a datatype directory have no datatype.
        ('/work/sub-01/data/sub-01/sub-01_scans.tsv', None),
        ('/work/sub-01/data/sub-01/ses-1/sub-01_ses-1_scans.tsv', None),
        ('/work/sub-01/data/participants.tsv', None),
        ('/work/sub-01/sub-01/sub-01_scans.tsv', None),
        ('/scratch/sub-01_dwi.nii.gz', None),
    ],
)
def test_datatype_is_read_from_the_files_own_directory(path, datatype):
    assert parse_file_entities(path).get('datatype') == datatype


def test_dataset_below_a_subject_named_directory(tmp_path):
    """A dataset staged under a directory that is itself named ``sub-*``.

    The datatype used to be taken from whatever followed the first ``sub-*``
    component of the absolute path, so every image here was indexed with the
    datatype ``bids`` - neither a DWI nor a fieldmap.
    """
    staged = tmp_path / 'sub-01'
    staged.mkdir()
    root = _dataset(staged)
    catalog = Bids2TableCatalog(root)
    data = catalog.subject_data('01', session_filter=('01',))
    records, issues = index_subject(catalog, data)
    assert sorted(record.datatype for record in records) == ['anat', 'dwi', 'fmap']
    dwi = next(record for record in records if record.is_dwi)
    assert dwi.max_bval == 1000.0
    assert not issues


def test_inheritance_directories_are_scanned_once(tmp_path, monkeypatch):
    root = _dataset(tmp_path, runs=100)
    targets = sorted((root / 'sub-01/ses-01/dwi').glob('*.nii.gz'))
    original = Path.iterdir
    calls = 0

    def counted(path):
        nonlocal calls
        calls += 1
        return original(path)

    monkeypatch.setattr(Path, 'iterdir', counted)
    index = BIDSInheritanceIndex(targets)
    scans_after_build = calls
    for target in targets:
        assert index.find(target, '.bval')
        assert index.find(target, '.bvec')

    assert scans_after_build == 4  # dataset, subject, session, datatype
    assert calls == scans_after_build


def test_known_missing_gradient_does_not_fall_back_to_directory_scan(monkeypatch):
    def unexpected(_path):
        raise AssertionError('find_bval should not be called for an indexed missing sidecar')

    monkeypatch.setattr(metadata_module, 'find_bval', unexpected)
    assert metadata_module._read_gradients('/missing.nii.gz', bval_file=None) == (None, (), None)


def _anat(root):
    return root / 'sub-01' / 'ses-01' / 'anat'


def test_own_name_sidecar_supersedes_a_less_specific_sibling(tmp_path):
    """A prescan-normalized image beside the plain one: ``sub-01_ses-01_T1w.json``
    applies to ``..._rec-norm_T1w.nii.gz`` by inheritance, in the same directory
    as the image's own sidecar. The own-name sidecar is used alone, with a
    warning; the plain image's values do not leak into the normalized one."""
    root = _dataset(tmp_path)
    anat = _anat(root)
    (anat / 'sub-01_ses-01_T1w.json').write_text(
        json.dumps({'SeriesDescription': 'plain', 'OnlyOnPlain': 1})
    )
    (anat / 'sub-01_ses-01_rec-norm_T1w.nii.gz').touch()
    (anat / 'sub-01_ses-01_rec-norm_T1w.json').write_text(
        json.dumps({'SeriesDescription': 'norm'})
    )
    (root / 'T1w.json').write_text(json.dumps({'Manufacturer': 'Siemens'}))

    catalog = Bids2TableCatalog(root)
    data = catalog.subject_data('01', session_filter=('01',))
    records, issues = index_subject(catalog, data)

    metadata = {Path(record.path).name: record.metadata for record in records}
    assert metadata['sub-01_ses-01_T1w.nii.gz']['SeriesDescription'] == 'plain'
    norm = metadata['sub-01_ses-01_rec-norm_T1w.nii.gz']
    assert norm['SeriesDescription'] == 'norm'
    assert 'OnlyOnPlain' not in norm
    assert norm['Manufacturer'] == 'Siemens'  # files in other directories still inherit

    assert [issue.severity for issue in issues] == ['warning']
    (issue,) = issues
    assert issue.code == 'sidecar-superseded'
    assert 'sub-01_ses-01_rec-norm_T1w.nii.gz' in issue.message
    assert 'own name (sub-01_ses-01_rec-norm_T1w.json)' in issue.message
    assert 'ignoring sub-01_ses-01_T1w.json' in issue.message


def test_own_name_gradients_supersede_a_shared_table(tmp_path):
    """A complex pair with one part-less gradient table, plus a table named
    for the magnitude. The magnitude reads its own; one warning covers the
    .bval and the .bvec."""
    root = _dataset(tmp_path)
    dwi = root / 'sub-01' / 'ses-01' / 'dwi'
    for path in dwi.iterdir():
        path.unlink()
    stem = 'sub-01_ses-01_run-001'
    for part in ('mag', 'phase'):
        (dwi / f'{stem}_part-{part}_dwi.nii.gz').touch()
        (dwi / f'{stem}_part-{part}_dwi.json').write_text(
            json.dumps({'PhaseEncodingDirection': 'j-'})
        )
    (dwi / f'{stem}_dwi.bval').write_text('0 3000\n')
    (dwi / f'{stem}_dwi.bvec').write_text('0 1\n0 0\n0 0\n')
    (dwi / f'{stem}_part-mag_dwi.bval').write_text('0 1000\n')
    (dwi / f'{stem}_part-mag_dwi.bvec').write_text('0 1\n0 0\n0 0\n')

    catalog = Bids2TableCatalog(root)
    data = catalog.subject_data('01', session_filter=('01',))
    records, issues = index_subject(catalog, data)

    (series,) = [record for record in records if record.is_dwi]
    assert series.max_bval == 1000.0
    assert Path(series.bval_file).name == f'{stem}_part-mag_dwi.bval'
    assert Path(series.bvec_file).name == f'{stem}_part-mag_dwi.bvec'
    superseded = [issue for issue in issues if issue.code == 'sidecar-superseded']
    assert len(superseded) == 1
    assert f'{stem}_dwi.bval, {stem}_dwi.bvec' in superseded[0].message
    assert not [issue for issue in issues if issue.severity == 'error']


def test_same_level_sidecars_without_an_own_name_file_stay_an_error(tmp_path):
    """Two partial matches and no sidecar named for the image: nothing says
    which was meant, so the grouping still stops."""
    root = _dataset(tmp_path)
    anat = _anat(root)
    (anat / 'sub-01_ses-01_T1w.nii.gz').unlink()
    (anat / 'sub-01_ses-01_acq-mprage_rec-norm_T1w.nii.gz').touch()
    (anat / 'sub-01_ses-01_acq-mprage_T1w.json').write_text('{}')
    (anat / 'sub-01_ses-01_rec-norm_T1w.json').write_text('{}')

    catalog = Bids2TableCatalog(root)
    data = catalog.subject_data('01', session_filter=('01',))
    _records, issues = index_subject(catalog, data)
    (issue,) = [issue for issue in issues if issue.severity == 'error']
    assert issue.code == 'ambiguous-json-inheritance'
    assert "none of them has the image's own name" in issue.message
    assert not [issue for issue in issues if issue.code == 'sidecar-superseded']


def test_index_and_directory_scan_resolve_same_level_files_alike(tmp_path):
    """``BIDSInheritanceIndex`` and ``find_associated_files`` share one rule."""
    root = _dataset(tmp_path)
    anat = _anat(root)
    plain = anat / 'sub-01_ses-01_T1w.nii.gz'
    norm = anat / 'sub-01_ses-01_rec-norm_T1w.nii.gz'
    norm.touch()
    (anat / 'sub-01_ses-01_T1w.json').write_text('{}')
    (anat / 'sub-01_ses-01_rec-norm_T1w.json').write_text('{}')
    (root / 'T1w.json').write_text('{}')

    index = BIDSInheritanceIndex([plain, norm], root=root)
    for image, own in (
        (plain, 'sub-01_ses-01_T1w.json'),
        (norm, 'sub-01_ses-01_rec-norm_T1w.json'),
    ):
        files, superseded = index.resolve(image, '.json')
        assert [file.name for file in files] == ['T1w.json', own]
        assert index.find(image, '.json') == files
        assert find_associated_files(image, '.json') == files
        if image == norm:
            assert superseded == [(anat / own, (anat / 'sub-01_ses-01_T1w.json',))]
        else:
            assert superseded == []

    (anat / 'sub-01_ses-01_rec-norm_T1w.json').unlink()
    (anat / 'sub-01_ses-01_acq-a_T1w.json').write_text('{}')
    odd = anat / 'sub-01_ses-01_acq-a_rec-norm_T1w.nii.gz'
    odd.touch()
    with pytest.raises(ValueError, match="none of them has the image's own name"):
        BIDSInheritanceIndex([odd], root=root).find(odd, '.json')
    with pytest.raises(ValueError, match="none of them has the image's own name"):
        find_associated_files(odd, '.json')
