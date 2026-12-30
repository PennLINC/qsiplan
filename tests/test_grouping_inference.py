"""Scenario tests for qsiplan inference.

Each test materializes one of the ``skeleton_grouping_*.yml`` fixtures and
asserts the grouping decisions: which estimations exist (and their
provenance), which estimation corrects which file, how distortion and
concatenation groups partition, and which issues fire.
"""

import dataclasses
import os.path as op

import pytest
from bids.layout import BIDSLayout
from grouping_scenarios import basenames, load_scenario

from qsiplan import GroupingError, Provenance, build_dwi_grouping, to_preproc_units
from qsiplan.inference import build_grouping
from qsiplan.methods import selection_for_config
from qsiplan.models import CorrectionMethod
from qsiplan.plan import compile_plan
from qsiplan.report import _split_polarities
from qsiplan.utils import generate_bids_skeleton
from qsiplan.validation import blip_pair_polarities

EDDY_TOPUP = selection_for_config('eddy', 'topup')
EDDY_TOPUP_DRBUDDI = selection_for_config('eddy', 'topup+drbuddi')
TORTOISE_DRBUDDI = selection_for_config('tortoise', 'drbuddi')


def plan_issues(grouping, selection):
    """The compiled plan's feasibility issues for one method selection."""
    return list(compile_plan(grouping, selection).issues)


def issue_codes(issues):
    return {issue.code for issue in issues}


def test_hcp_style(tmp_path):
    """2xAP + 2xPA, no fmap/, no curation: fully automatic."""
    grouping = load_scenario('hcp_style', tmp_path)

    assert list(grouping.estimations) == ['auto+pepolar+j']
    estimation = grouping.estimations['auto+pepolar+j']
    assert estimation.provenance is Provenance.INFERRED
    assert estimation.method is CorrectionMethod.PEPOLAR
    assert len(estimation.sources) == 4
    assert estimation.bidirectional_axes == {'j'}

    # every series is corrected by the single estimation
    assert set(grouping.application.values()) == {'auto+pepolar+j'}

    assert len(grouping.distortion_groups) == 2
    assert sorted(grouping.distortion_groups) == ['sub-01_dir-AP', 'sub-01_dir-PA']

    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01'
    assert concat.provenance is Provenance.INFERRED
    assert len(concat.dwi_files) == 4
    assert not grouping.issues


def test_hcp_style_separate_all_dwis(tmp_path):
    """separate_all_dwis: four outputs, but SDC is preserved."""
    grouping = load_scenario('hcp_style', tmp_path, separate_all_dwis=True)

    assert len(grouping.concatenation_groups) == 4
    # The estimation still exists and still corrects every series
    assert set(grouping.application.values()) == {'auto+pepolar+j'}
    # Each singleton output borrows the reverse-PE series for estimation
    for multipart_id in grouping.concatenation_groups:
        assert grouping.borrowed_sources(multipart_id)


def test_abcd_style(tmp_path):
    """Single AP DWI + reverse-PE epi fmap via IntendedFor."""
    grouping = load_scenario('abcd_style', tmp_path)

    (b0field_id,) = grouping.estimations
    estimation = grouping.estimations[b0field_id]
    assert estimation.provenance is Provenance.TRANSLATED
    assert estimation.method is CorrectionMethod.PEPOLAR
    # The epi fmap AND the target DWI are both sources
    assert sorted(basenames(estimation.sources)) == [
        'sub-01_dir-AP_dwi.nii.gz',
        'sub-01_dir-PA_epi.nii.gz',
    ]
    assert estimation.bidirectional_axes == {'j'}

    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01_dir-AP'
    # The fmap file is never an output member
    assert basenames(concat.dwi_files) == ['sub-01_dir-AP_dwi.nii.gz']
    assert not grouping.errors


def test_abcd_style_ignore_fieldmaps(tmp_path):
    """--ignore fieldmaps: the fmap is not even indexed; no estimation."""
    grouping = load_scenario(
        'abcd_style', tmp_path, ignore_fieldmaps=True, sdc_anat_reference='none'
    )
    assert not grouping.estimations
    assert set(grouping.application.values()) == {None}
    assert not any(rec.datatype == 'fmap' for rec in grouping.files.values())


def test_ignore_fieldmaps_tolerates_a_curated_b0fieldsource(tmp_path):
    """--ignore fieldmaps with a DWI whose B0FieldSource names a fieldmap: unresolved on purpose.

    The fmap/ files are not indexed, so the identifier the DWI points at does not exist;
    that used to be an unresolvable-b0fieldsource error and aborted the run.
    """
    for scenario in ('gre_rpe_curated', 'multi_session_shared_fmap'):
        grouping = load_scenario(scenario, tmp_path / scenario, ignore_fieldmaps=True)
        assert 'unresolvable-b0fieldsource' not in {i.code for i in grouping.issues}, scenario
        assert not any(rec.datatype == 'fmap' for rec in grouping.files.values()), scenario
        for dwi_path in grouping.dwi_files:
            applied = grouping.application[dwi_path]
            # nothing from fmap/ is applied; a DWI-only reverse-PE pair may still be inferred
            assert applied is None or applied in grouping.estimations, scenario


def test_bidsuri_intendedfor(tmp_path):
    """bids:: URIs resolve identically to relative paths."""
    grouping = load_scenario('bidsuri_intendedfor', tmp_path)
    (estimation,) = grouping.estimations.values()
    assert estimation.provenance is Provenance.TRANSLATED
    assert sorted(basenames(estimation.sources)) == [
        'sub-01_dir-AP_dwi.nii.gz',
        'sub-01_dir-PA_epi.nii.gz',
    ]
    dwi_path = grouping.dwi_files[0]
    assert grouping.application[dwi_path] == estimation.b0field_id


def test_curated_b0field(tmp_path):
    """Fully curated B0FieldIdentifier/B0FieldSource: no inference at all."""
    grouping = load_scenario('curated_b0field', tmp_path)

    assert list(grouping.estimations) == ['pepolar']
    estimation = grouping.estimations['pepolar']
    assert estimation.provenance is Provenance.CURATED
    assert estimation.method is CorrectionMethod.PEPOLAR

    dwi_path = grouping.dwi_files[0]
    assert grouping.application[dwi_path] == 'pepolar'
    assert grouping.application_provenance[dwi_path] is Provenance.CURATED
    assert not grouping.issues


def test_hcp_style_ignore_pepolar_dwis(tmp_path):
    """--ignore pepolar-dwis drops the inferred DWI-DWI PEPOLAR field."""
    grouping = load_scenario(
        'hcp_style', tmp_path, ignore_pepolar_dwis=True, sdc_anat_reference='none'
    )
    # auto+pepolar+j was sourced entirely from DWIs; with fieldmap-less SDC
    # off, the (still-present) series are simply left uncorrected.
    assert not grouping.estimations
    assert set(grouping.application.values()) == {None}
    assert len(grouping.dwi_files) == 4
    assert not grouping.errors


def test_ignore_pepolar_dwis_overrides_curation(tmp_path):
    """It drops a curated DWI-only PEPOLAR pairing too - warning, not error."""
    grouping = load_scenario(
        'cross_axis_b0field', tmp_path, ignore_pepolar_dwis=True, sdc_anat_reference='none'
    )
    assert not grouping.estimations
    assert set(grouping.application.values()) == {None}
    assert 'pepolar-dwis-ignored' in issue_codes(grouping.issues)
    # The now-unset curated B0FieldSource is honored, not flagged unresolvable.
    assert 'unresolvable-b0fieldsource' not in issue_codes(grouping.issues)
    assert not grouping.errors


def test_ignore_pepolar_dwis_keeps_dwi_plus_fmap(tmp_path):
    """A DWI paired with a fmap/ EPI (not another DWI) survives the filter."""
    grouping = load_scenario('curated_b0field', tmp_path, ignore_pepolar_dwis=True)
    (estimation,) = grouping.estimations.values()
    assert estimation.method is CorrectionMethod.PEPOLAR
    assert sorted(basenames(estimation.sources)) == [
        'sub-01_dir-AP_dwi.nii.gz',
        'sub-01_dir-PA_epi.nii.gz',
    ]
    assert not grouping.errors


def test_intendedfor_superseded(tmp_path):
    """A fmap with both B0FieldIdentifier and IntendedFor uses B0Field only."""
    grouping = load_scenario('intendedfor_superseded', tmp_path, sdc_anat_reference='none')

    assert 'intendedfor-superseded' in issue_codes(grouping.warnings)

    by_name = {op.basename(path): path for path in grouping.dwi_files}
    run1 = by_name['sub-01_dir-AP_run-1_dwi.nii.gz']
    run2 = by_name['sub-01_dir-AP_run-2_dwi.nii.gz']
    # run-1 is corrected via B0FieldSource; run-2 (only the ignored IntendedFor
    # pointed at it) gets no fieldmap.
    assert grouping.application[run1] == 'pepolar01'
    assert grouping.application[run2] is None


def test_cluster_multipart(tmp_path):
    """The writeup's clusterA/B/C scenario with curated MultipartID.

    The canonical estimation != concatenation case: clusterC has no reverse
    partner of its own but borrows b=0s from the session for estimation.
    """
    grouping = load_scenario('cluster_multipart', tmp_path)

    # One inferred axis estimation spans all seven series
    assert list(grouping.estimations) == ['auto+pepolar+j']
    assert len(grouping.estimations['auto+pepolar+j'].sources) == 7

    # Three curated outputs
    outputs = {
        concat.multipart_id: concat.output_name
        for concat in grouping.concatenation_groups.values()
    }
    assert outputs == {
        'clusterA': 'sub-01_acq-A',
        'clusterB': 'sub-01_acq-B',
        'clusterC': 'sub-01_acq-C_dir-AP',
    }
    for concat in grouping.concatenation_groups.values():
        assert concat.provenance is Provenance.CURATED

    # clusterC borrows the rest of the session for its estimation
    borrowed = grouping.borrowed_sources('clusterC')
    assert len(borrowed['auto+pepolar+j']) == 6

    # 5 distortion groups: A-AP, A-PA, B-AP(x2), B-PA(x2), C-AP
    assert len(grouping.distortion_groups) == 5

    # The estimation spans all three outputs
    assert 'estimation-spans-outputs' in issue_codes(grouping.warnings)

    # fsl pools all four signatures; DRBUDDI takes each matched blip pair (one per
    # readout time, 0.05 and 0.08) on its own, so this is feasible on both paths.
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI):
        assert not [i for i in plan_issues(grouping, selection) if i.severity == 'error']


def test_cluster_nomultipart(tmp_path):
    """Without MultipartID everything sharing the estimation concatenates."""
    grouping = load_scenario('cluster_nomultipart', tmp_path)

    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01'
    assert len(concat.dwi_files) == 7
    # acq-A AP and acq-C AP share signature+estimation: one distortion group
    assert len(grouping.distortion_groups) == 4


def test_reshim_blocks_borrowing(tmp_path):
    """A re-shimmed series cannot borrow across the shim boundary."""
    grouping = load_scenario('reshim', tmp_path, sdc_anat_reference='none')

    # Only the shim-matched pair forms an estimation
    (b0field_id,) = grouping.estimations
    estimation = grouping.estimations[b0field_id]
    assert sorted(basenames(estimation.sources)) == [
        'sub-01_acq-A_dir-AP_dwi.nii.gz',
        'sub-01_acq-A_dir-PA_dwi.nii.gz',
    ]

    # acq-B is uncorrected and separate
    outputs = {
        concat.output_name: sorted(basenames(concat.dwi_files))
        for concat in grouping.concatenation_groups.values()
    }
    assert outputs == {
        'sub-01_acq-A': [
            'sub-01_acq-A_dir-AP_dwi.nii.gz',
            'sub-01_acq-A_dir-PA_dwi.nii.gz',
        ],
        'sub-01_acq-B_dir-AP': ['sub-01_acq-B_dir-AP_dwi.nii.gz'],
    }
    codes = issue_codes(grouping.warnings)
    assert 'session-multiple-shims' in codes

    # The uncorrected output draws a no-sdc warning under every selection
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert 'no-sdc' in issue_codes(plan_issues(grouping, selection))


def test_reshim_ignored(tmp_path):
    """ignore_shims lets the re-shimmed series join the estimation."""
    grouping = load_scenario('reshim', tmp_path, ignore_shims=True)

    (b0field_id,) = grouping.estimations
    assert len(grouping.estimations[b0field_id].sources) == 3
    assert set(grouping.application.values()) == {b0field_id}

    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01'
    assert 'shims-ignored' in issue_codes(grouping.warnings)


def test_reshim_ignored_blip_pairs(tmp_path):
    """ignore_shims also applies when DRBUDDI pairs the blips."""
    grouping = load_scenario('reshim', tmp_path, ignore_shims=True)

    for selection in (TORTOISE_DRBUDDI, selection_for_config('eddy', 'drbuddi')):
        (unit,) = to_preproc_units(grouping, selection)
        assert len(unit.dwi_files) == 3
        assert len(unit.estimation.sources) == 3
        assert not plan_issues(grouping, selection)

        # The report describes the same pair, with every series in it
        up, down = _split_polarities(
            grouping,
            grouping.distortion_groups.values(),
            next(iter(blip_pair_polarities(grouping, unit.estimation))),
        )
        assert sorted(path for group in up + down for path in group.dwi_files) == sorted(
            unit.dwi_files
        )


def test_reshimmed_fieldmap_ignored(tmp_path):
    """ignore_shims pairs a DWI with a reverse b=0 fieldmap of another shim."""

    def image(pe_dir, shim, **metadata):
        return {
            'dir': 'AP' if pe_dir == 'j-' else 'PA',
            'metadata': {
                'PhaseEncodingDirection': pe_dir,
                'TotalReadoutTime': 0.05,
                'ShimSetting': shim,
                **metadata,
            },
        }

    session = {
        'dwi': [{'suffix': 'dwi', **image('j-', [1.0, 2.0, 3.0])}],
        'fmap': [
            {
                'suffix': 'epi',
                **image('j', [1.0, 2.0, 4.0], IntendedFor=['dwi/sub-01_dir-AP_dwi.nii.gz']),
            }
        ],
    }
    generate_bids_skeleton(str(tmp_path / 'bids'), {'01': [session]})
    layout = BIDSLayout(str(tmp_path / 'bids'), validate=False)
    dwi_files = layout.get(suffix='dwi', extension='.nii.gz', return_type='file')

    for ignore_shims in (False, True):
        grouping = build_dwi_grouping(layout, {'dwi': dwi_files}, ignore_shims=ignore_shims)
        (unit,) = to_preproc_units(grouping, TORTOISE_DRBUDDI)
        codes = issue_codes(plan_issues(grouping, TORTOISE_DRBUDDI))
        assert (unit.estimation is not None) == ignore_shims
        assert ('drbuddi-no-opposing-pair' in codes) != ignore_shims


def test_cross_axis_unpaired(tmp_path):
    """i- and j series with no same-axis partner still pool: any two
    differing phase encodings jointly determine the field. TOPUP consumes
    the estimation; DRBUDDI errors."""
    grouping = load_scenario('cross_axis_unpaired', tmp_path)

    (b0field_id,) = grouping.estimations
    assert b0field_id == 'auto+pepolar+ij'
    estimation = grouping.estimations[b0field_id]
    assert estimation.provenance is Provenance.INFERRED
    assert estimation.method is CorrectionMethod.PEPOLAR
    assert estimation.pe_axes == {'i', 'j'}
    assert estimation.bidirectional_axes == frozenset()

    # Both series are corrected by the pooled estimation, in one output.
    assert set(grouping.application.values()) == {b0field_id}
    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01'

    # Feasibility is the plan compiler's call, not the model's.
    assert not [i for i in plan_issues(grouping, EDDY_TOPUP) if i.severity == 'error']
    assert 'drbuddi-no-opposing-pair' in issue_codes(plan_issues(grouping, TORTOISE_DRBUDDI))


def test_partial_curation(tmp_path):
    """Curation anywhere in a session disables the heuristic for the rest of
    it: the uncurated run-2 pair is NOT paired with itself."""
    grouping = load_scenario('partial_curation', tmp_path, sdc_anat_reference='none')

    assert set(grouping.estimations) == {'pepolar01'}
    for path in grouping.dwi_files:
        if 'run-1' in path:
            assert grouping.application[path] == 'pepolar01'
            assert grouping.application_provenance[path] is Provenance.CURATED
        else:
            assert grouping.application[path] is None
    assert 'reverse-pe-not-inferred' in issue_codes(grouping.warnings)

    # Corrected and uncorrected series never share an output: the curated
    # pair concatenates; each uncorrected run-2 series stands alone.
    outputs = sorted(concat.output_name for concat in grouping.concatenation_groups.values())
    assert outputs == ['sub-01_dir-AP_run-2', 'sub-01_dir-PA_run-2', 'sub-01_run-1']
    assert len(grouping.distortion_groups) == 4


def test_partial_curation_stranded(tmp_path):
    """An uncurated series in a curated session gets no inferred PEPOLAR and
    stays uncorrected with fieldmap-less SDC off; an anatomical reference still
    reaches it (it is the only series no fieldmap covers)."""
    grouping = load_scenario('partial_curation_stranded', tmp_path, sdc_anat_reference='none')

    assert not [
        estimation
        for estimation in grouping.estimations.values()
        if estimation.provenance is Provenance.INFERRED and estimation.is_pepolar
    ]
    assert 'reverse-pe-not-inferred' in issue_codes(grouping.warnings)

    # Uncorrected, the stranded series stands alone:
    # corrected and uncorrected series never share an output.
    (run2,) = (path for path in grouping.dwi_files if 'run-2' in path)
    assert grouping.application[run2] is None
    outputs = sorted(concat.output_name for concat in grouping.concatenation_groups.values())
    assert outputs == ['sub-01_dir-AP_run-2', 'sub-01_run-1']

    # With an anatomical reference the stranded series is corrected, in its
    # own correction unit; both units are corrected, so their corrected
    # results are concatenated into ONE final output.
    corrected = load_scenario(
        'partial_curation_stranded',
        tmp_path / 'corrected',
        fieldmapless_method='unpile',
        sdc_anat_reference='t2w',
    )
    (run2,) = (path for path in corrected.dwi_files if 'run-2' in path)
    applied = corrected.application[run2]
    assert corrected.estimations[applied].method is CorrectionMethod.UNPILE
    (concat,) = corrected.concatenation_groups.values()
    assert concat.output_name == 'sub-01'
    assert len(concat.correction_units) == 2


def test_partial_intendedfor(tmp_path):
    """IntendedFor counts as curation: it disables the heuristic for the
    session's remaining series exactly like B0Field* metadata does."""
    grouping = load_scenario('partial_intendedfor', tmp_path, sdc_anat_reference='none')

    # The linked AP series is corrected by the translated estimation; no
    # inferred PEPOLAR estimation exists for the unlinked PA series.
    assert not [
        estimation
        for estimation in grouping.estimations.values()
        if estimation.provenance is Provenance.INFERRED and estimation.is_pepolar
    ]
    (ap,) = (path for path in grouping.dwi_files if 'dir-AP' in path)
    (pa,) = (path for path in grouping.dwi_files if 'dir-PA' in path)
    applied = grouping.application[ap]
    assert grouping.estimations[applied].provenance is Provenance.TRANSLATED
    assert grouping.application[pa] is None
    assert 'reverse-pe-not-inferred' in issue_codes(grouping.warnings)


def test_partial_multipart(tmp_path):
    """Series without a MultipartID are not combined when other series have
    one: each becomes its own output, with a warning."""
    grouping = load_scenario('partial_multipart', tmp_path)

    outputs = {
        concat.output_name: basenames(concat.dwi_files)
        for concat in grouping.concatenation_groups.values()
    }
    # The run-2 pair would be one correction unit (one estimation corrects
    # both), but a unit is one output, so each series is a unit of its own.
    assert outputs == {
        'sub-01_run-1': [
            'sub-01_dir-AP_run-1_dwi.nii.gz',
            'sub-01_dir-PA_run-1_dwi.nii.gz',
        ],
        'sub-01_dir-AP_run-2': ['sub-01_dir-AP_run-2_dwi.nii.gz'],
        'sub-01_dir-PA_run-2': ['sub-01_dir-PA_run-2_dwi.nii.gz'],
    }
    assert 'partial-multipart' in issue_codes(grouping.warnings)
    assert not grouping.errors

    # With no B0Field curation anywhere, all four series still share the
    # single inferred estimation (concatenation and estimation membership
    # are independent).
    assert set(grouping.application.values()) == {'auto+pepolar+j'}


def test_partial_multipart_does_not_pool_a_shared_distortion(tmp_path):
    """Sharing a phase encoding direction is not a reason to combine series
    once a MultipartID is present: each series without one stands alone."""
    grouping = load_scenario('partial_multipart_same_ped', tmp_path)

    outputs = {
        concat.output_name: basenames(concat.dwi_files)
        for concat in grouping.concatenation_groups.values()
    }
    assert outputs == {
        'sub-01': ['sub-01_run-1_dwi.nii.gz', 'sub-01_run-2_dwi.nii.gz'],
        'sub-01_run-3': ['sub-01_run-3_dwi.nii.gz'],
        'sub-01_run-4': ['sub-01_run-4_dwi.nii.gz'],
    }
    assert 'partial-multipart' in issue_codes(grouping.warnings)
    # Pooling run-3 with run-4 used to name their output 'sub-01' as well.
    assert not grouping.errors


def test_partial_multipart_does_not_pool_a_shared_fieldmap(tmp_path):
    """A curated fieldmap links series for correction, not for concatenation:
    with a MultipartID present, the series sharing one are still corrected by
    it but are written as separate outputs."""
    grouping = load_scenario('partial_multipart_shared_field', tmp_path)

    outputs = {
        concat.output_name: basenames(concat.dwi_files)
        for concat in grouping.concatenation_groups.values()
    }
    assert outputs == {
        'sub-01_run-1': [
            'sub-01_dir-AP_run-1_dwi.nii.gz',
            'sub-01_dir-PA_run-1_dwi.nii.gz',
        ],
        'sub-01_dir-AP_run-2': ['sub-01_dir-AP_run-2_dwi.nii.gz'],
        'sub-01_dir-PA_run-2': ['sub-01_dir-PA_run-2_dwi.nii.gz'],
    }
    applied = {op.basename(path): source for path, source in grouping.application.items()}
    assert applied['sub-01_dir-AP_run-2_dwi.nii.gz'] == 'pepolar02'
    assert applied['sub-01_dir-PA_run-2_dwi.nii.gz'] == 'pepolar02'
    assert {'partial-multipart', 'estimation-spans-outputs'} <= issue_codes(grouping.warnings)
    assert not grouping.errors
    # Each lone series borrows its partner's b=0, so the plan stays feasible.
    assert not [issue for issue in plan_issues(grouping, EDDY_TOPUP) if issue.severity == 'error']


def test_fieldmap_curation_alone_does_not_stop_concatenation(tmp_path):
    """Only a MultipartID switches concatenation guessing off. A subject curated
    with B0Field* but no MultipartID is still packaged by the default rule."""
    grouping = load_scenario('cross_axis_b0field', tmp_path)

    assert not any(record.multipart_id for record in grouping.files.values() if record.is_dwi)
    assert any(record.b0field_sources for record in grouping.files.values())
    (concat,) = grouping.concatenation_groups.values()
    assert concat.provenance is Provenance.INFERRED
    assert len(concat.dwi_files) == 4
    assert 'partial-multipart' not in issue_codes(grouping.warnings)


def test_fieldmap_links_stop_pairing_in_every_session(tmp_path):
    """A fieldmap linked in one session switches reverse-PE pairing inference
    off for the whole subject, the scope a MultipartID has for concatenation;
    with fieldmap-less correction off (the default) the unpaired session is
    left uncorrected, and with it on it is corrected that way."""
    grouping = load_scenario('multi_session_partial_curation', tmp_path)

    assert list(grouping.estimations) == ['pepolar01']
    applied = {op.basename(path): source for path, source in grouping.application.items()}
    assert applied == {
        'sub-01_ses-1_dir-AP_dwi.nii.gz': 'pepolar01',
        'sub-01_ses-1_dir-PA_dwi.nii.gz': 'pepolar01',
        'sub-01_ses-2_dir-AP_dwi.nii.gz': None,
        'sub-01_ses-2_dir-PA_dwi.nii.gz': None,
    }
    corrected = load_scenario(
        'multi_session_partial_curation', tmp_path / 'corrected', sdc_anat_reference='synb0'
    )
    assert sorted(corrected.estimations) == ['auto+synb0+ses-2', 'pepolar01']
    assert (
        corrected.application[[p for p in corrected.application if 'ses-2_dir-AP' in p][0]]
        == 'auto+synb0+ses-2'
    )
    (issue,) = [issue for issue in grouping.warnings if issue.code == 'reverse-pe-not-inferred']
    assert 'sub-01_ses-2_dir-AP_dwi.nii.gz, sub-01_ses-2_dir-PA_dwi.nii.gz' in issue.render()
    assert 'ses-1' not in issue.render()


def test_cross_axis_b0field(tmp_path):
    """A curated identifier spanning axes works under every selection when each
    axis is its own opposing pair: TOPUP pools all four directions, and DRBUDDI
    (tortoise / mixed) corrects one axis at a time and recombines."""
    grouping = load_scenario('cross_axis_b0field', tmp_path)

    estimation = grouping.estimations['topupall']
    assert estimation.pe_axes == {'i', 'j'}
    assert estimation.bidirectional_axes == {'i', 'j'}
    assert not grouping.errors

    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        issues = plan_issues(grouping, selection)
        assert 'drbuddi-cross-axis' not in issue_codes(issues)
        assert not [i for i in issues if i.severity == 'error']


def test_partial_pair_fallback(tmp_path):
    """A matched blip pair plus an unmatched singleton, pooled in one estimation.

    DRBUDDI corrects the pair; the singleton has no opposing blip, so on the
    TORTOISE path it falls back to unpile (a T2w is present) - a warning, not an
    error, so nothing aborts. The mixed path corrects the singleton with
    TOPUP+eddy and does not flag it."""
    grouping = load_scenario('partial_pair', tmp_path)

    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert not [i for i in plan_issues(grouping, selection) if i.severity == 'error']

    tortoise = plan_issues(grouping, TORTOISE_DRBUDDI)
    unpaired = [i for i in tortoise if i.code == 'drbuddi-no-opposing-pair']
    assert unpaired
    assert all(i.severity == 'warning' for i in unpaired)
    # On the mixed path the singleton is corrected by TOPUP+eddy; the multi-group
    # unit just gets single-stage (the single-pass DRBUDDI refinement is skipped).
    mixed = plan_issues(grouping, EDDY_TOPUP_DRBUDDI)
    assert 'drbuddi-no-opposing-pair' not in issue_codes(mixed)
    assert 'drbuddi-refinement-multigroup' in issue_codes(mixed)


def test_multipart_splits_estimation(tmp_path):
    """MultipartID splitting an estimation's targets is legal borrowing."""
    grouping = load_scenario('multipart_splits_estimation', tmp_path)

    assert len(grouping.concatenation_groups) == 2
    assert list(grouping.estimations) == ['auto+pepolar+j']
    assert 'estimation-spans-outputs' in issue_codes(grouping.warnings)
    # Each output borrows the other half's series for estimation
    for multipart_id in ('part1', 'part2'):
        borrowed = grouping.borrowed_sources(multipart_id)
        assert len(borrowed['auto+pepolar+j']) == 2


def test_virtual_acq_multipart_shared_field(tmp_path):
    """A list-valued MultipartID preprocesses one series once per output.

    dir-AP is curated into both a solo output and the reverse pair; the single
    inferred field is shared, so the solo output borrows dir-PA's b=0 across
    the virtual-acquisition boundary while the pair is self-contained.
    """
    grouping = load_scenario('virtual_acq_multipart', tmp_path)

    records = {op.basename(p): rec for p, rec in grouping.files.items() if rec.is_dwi}
    assert records['sub-01_dir-AP_dwi.nii.gz'].multipart_id == ('acq-solo', 'acq-pair')
    assert records['sub-01_dir-PA_dwi.nii.gz'].multipart_id == ('acq-pair',)

    outputs = {
        concat.multipart_id: sorted(basenames(concat.dwi_files))
        for concat in grouping.concatenation_groups.values()
    }
    assert outputs == {
        'acq-solo': ['sub-01_dir-AP_dwi.nii.gz'],
        'acq-pair': ['sub-01_dir-AP_dwi.nii.gz', 'sub-01_dir-PA_dwi.nii.gz'],
    }

    # dir-AP is preprocessed twice: one correction unit per output scope.
    ap_path = next(p for p in grouping.dwi_files if 'dir-AP' in p)
    ap_scopes = {
        unit.multipart_scope
        for unit in grouping.correction_units.values()
        if ap_path in unit.dwi_files
    }
    assert ap_scopes == {'acq-solo', 'acq-pair'}

    # Shared field: the solo output borrows dir-PA; the pair borrows nothing.
    assert basenames(grouping.borrowed_sources('acq-solo')['auto+pepolar+j']) == [
        'sub-01_dir-PA_dwi.nii.gz'
    ]
    assert grouping.borrowed_sources('acq-pair') == {}

    codes = issue_codes(grouping.warnings)
    assert 'multipart-overlap' in codes
    assert 'estimation-spans-outputs' in codes

    # Borrowing is fine on TOPUP+eddy and on DRBUDDI (solo falls back to unpile).
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI):
        assert not [i for i in plan_issues(grouping, selection) if i.severity == 'error']


def test_virtual_acq_isolated_fields(tmp_path):
    """Curated B0FieldIdentifiers isolate two fields inference would pool.

    Two reverse-PE pairs with identical acquisition parameters are held apart
    by curation; even combined into one output they stay separate correction
    units and borrow nothing - the opposite of the shared-field variant.
    """
    grouping = load_scenario('virtual_acq_isolated_fields', tmp_path)

    assert sorted(grouping.estimations) == ['fieldHi', 'fieldLo']
    for estimation in grouping.estimations.values():
        assert estimation.provenance is Provenance.CURATED

    outputs = {
        concat.multipart_id: concat.output_name
        for concat in grouping.concatenation_groups.values()
    }
    assert outputs == {
        'first': 'sub-01_acq-hi',
        'second': 'sub-01_acq-lo',
        'both': 'sub-01',
    }

    # The combined output holds two isolated units and borrows nothing.
    both = grouping.concatenation_groups['both']
    assert len(both.correction_units) == 2
    assert grouping.borrowed_sources('both') == {}

    # Each pair is preprocessed twice: its solo output and the combined one.
    hi_ap = next(p for p in grouping.dwi_files if 'acq-hi_dir-AP' in p)
    hi_scopes = {
        unit.multipart_scope
        for unit in grouping.correction_units.values()
        if hi_ap in unit.dwi_files
    }
    assert hi_scopes == {'first', 'both'}

    codes = issue_codes(grouping.warnings)
    assert 'multipart-overlap' in codes
    assert 'estimation-spans-outputs' in codes


def test_gre_phasediff(tmp_path):
    """phasediff + magnitudes via IntendedFor: a TRANSLATED GRE estimation."""
    grouping = load_scenario('gre_phasediff', tmp_path)

    (estimation,) = grouping.estimations.values()
    assert estimation.method is CorrectionMethod.PHASEDIFF
    assert estimation.provenance is Provenance.TRANSLATED
    # The DWI does not participate in a GRE estimation
    assert sorted(basenames(estimation.sources)) == [
        'sub-01_magnitude1.nii.gz',
        'sub-01_magnitude2.nii.gz',
        'sub-01_phasediff.nii.gz',
    ]
    dwi_path = grouping.dwi_files[0]
    assert grouping.application[dwi_path] == estimation.b0field_id

    # GRE routes are fine on fsl/tortoise; mixed warns that DRBUDDI adds nothing
    assert not plan_issues(grouping, EDDY_TOPUP)
    assert 'mixed-non-pepolar' in issue_codes(plan_issues(grouping, EDDY_TOPUP_DRBUDDI))


def test_two_gre_fmaps(tmp_path):
    """Runs with their own fieldmaps are separate correction units; their
    corrected results are concatenated into one final output."""
    grouping = load_scenario('two_gre_fmaps', tmp_path)

    assert len(grouping.estimations) == 2
    assert all(est.method is CorrectionMethod.PHASEDIFF for est in grouping.estimations.values())
    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01_dir-AP'
    units = grouping.correction_units_in(concat.multipart_id)
    assert len(units) == 2
    assert {unit.b0field_source for unit in units} == set(grouping.estimations)


def test_same_ped_own_fmaps(tmp_path):
    """Same-PED runs with per-run fmaps: separate correction units (never
    blend the fields), one final output of the corrected results."""
    grouping = load_scenario('same_ped_own_fmaps', tmp_path)

    assert len(grouping.estimations) == 2
    applications = {grouping.application[path] for path in grouping.dwi_files}
    assert len(applications) == 2  # each run has its own estimation

    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01_dir-AP'
    assert len(concat.correction_units) == 2


def test_unlinked_fmap(tmp_path):
    """An unlinked epi fmap is unused; the DWI heuristic still applies."""
    grouping = load_scenario('unlinked_fmap', tmp_path)

    assert 'unlinked-fmap' in issue_codes(grouping.warnings)
    (b0field_id,) = grouping.estimations
    estimation = grouping.estimations[b0field_id]
    assert estimation.provenance is Provenance.INFERRED
    # Sources are the two DWI series only - the fmap is not pulled in
    assert all(name.endswith('_dwi.nii.gz') for name in basenames(estimation.sources))


def test_other_modality_fmaps_are_dropped(tmp_path):
    """Fieldmaps linked only to BOLD runs are not indexed, raise no issue, and
    do not count as curation: the DWIs still pair by the heuristic."""
    grouping = load_scenario('other_modality_fmaps', tmp_path)

    assert not grouping.issues
    assert {record.datatype for record in grouping.files.values()} == {'dwi', 'anat'}
    (estimation,) = grouping.estimations.values()
    assert estimation.provenance is Provenance.INFERRED
    assert set(grouping.application.values()) == {estimation.b0field_id}


def test_other_modality_identifier_is_struck_from_shared_fmap(tmp_path):
    """A fieldmap serving both modalities keeps only its DWI identifier, and an
    identifier no modality claims still draws estimation-unused."""
    grouping = load_scenario('other_modality_fmaps_shared', tmp_path)

    assert set(grouping.estimations) == {'pepolar_dwi', 'orphan'}
    assert basenames(grouping.estimations['pepolar_dwi'].sources) == [
        'sub-01_dir-AP_dwi.nii.gz',
        'sub-01_dir-PA_epi.nii.gz',
    ]
    (pa_epi,) = [record for record in grouping.files.values() if record.suffix == 'epi']
    assert pa_epi.b0field_identifiers == ('pepolar_dwi',)
    assert set(grouping.application.values()) == {'pepolar_dwi'}
    (unused,) = [issue for issue in grouping.warnings if issue.code == 'estimation-unused']
    assert "'orphan'" in unused.message


def test_b0only_fmap_with_bvals(tmp_path):
    """A dwi-like epi fmap (with bval/bvec) is a source, never an output."""
    grouping = load_scenario('b0only_fmap_with_bvals', tmp_path)

    (estimation,) = grouping.estimations.values()
    assert 'sub-01_dir-PA_epi.nii.gz' in basenames(estimation.sources)
    for concat in grouping.concatenation_groups.values():
        assert 'sub-01_dir-PA_epi.nii.gz' not in basenames(concat.dwi_files)


def test_missing_pedir(tmp_path):
    """A series without PhaseEncodingDirection is an uncorrected singleton."""
    grouping = load_scenario('missing_pedir', tmp_path, sdc_anat_reference='none')

    assert 'missing-pedir' in issue_codes(grouping.warnings)
    assert not grouping.estimations
    assert set(grouping.application.values()) == {None}
    assert len(grouping.concatenation_groups) == 2


def test_mixed_trt(tmp_path):
    """Opposing PEDs with different readout times share one estimation."""
    grouping = load_scenario('mixed_trt', tmp_path)

    (estimation,) = grouping.estimations.values()
    assert estimation.bidirectional_axes == {'j'}
    assert len(grouping.distortion_groups) == 2
    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01'
    # TOPUP pools the two readout times (two acqp rows). DRBUDDI needs the readout
    # time matched within a blip pair, which these opposing PEs lack - but nothing
    # aborts: the TORTOISE path falls the series back to unpile/HMC-only with a
    # warning, and the mixed path corrects via TOPUP+eddy.
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert not [i for i in plan_issues(grouping, selection) if i.severity == 'error']
    assert 'drbuddi-no-opposing-pair' in issue_codes(plan_issues(grouping, TORTOISE_DRBUDDI))


def test_multi_session(tmp_path):
    """Grouping never crosses sessions."""
    grouping = load_scenario('multi_session', tmp_path)

    assert sorted(grouping.estimations) == [
        'auto+pepolar+ses-1+j',
        'auto+pepolar+ses-2+j',
    ]
    outputs = sorted(concat.output_name for concat in grouping.concatenation_groups.values())
    assert outputs == ['sub-01_ses-1', 'sub-01_ses-2']
    for concat in grouping.concatenation_groups.values():
        sessions = {grouping.files[path].session for path in concat.dwi_files}
        assert len(sessions) == 1


def test_acq_multipartid_names_output(tmp_path):
    """A MultipartID beginning with 'acq-' renames the output's acq- entity,
    so the same layout that collides in name_collision is fine here."""
    grouping = load_scenario('acq_multipart', tmp_path)

    outputs = {
        concat.multipart_id: concat.output_name
        for concat in grouping.concatenation_groups.values()
    }
    assert outputs == {
        'acq-partA': 'sub-01_acq-partA_dir-AP',
        'acq-partB': 'sub-01_acq-partB_dir-AP',
    }
    assert 'output-name-collision' not in issue_codes(grouping.errors)


def test_acq_multipartid_invalid_label(tmp_path):
    """An 'acq-' MultipartID whose label is not a valid BIDS label errors."""
    grouping = load_scenario('acq_multipart', tmp_path, strict=False)
    records = [record for record in grouping.files.values() if record.is_dwi]
    bad = dataclasses.replace(records[0], multipart_id=('acq-part_A',))
    regrouped = build_grouping([bad, *records[1:]], subject_id='01')
    assert 'multipartid-acq-invalid' in issue_codes(regrouped.errors)


def test_acq_multipartid_allows_plus(tmp_path):
    """'+' is a legal BIDS label character, so an 'acq-' MultipartID may use it."""
    grouping = load_scenario('acq_multipart', tmp_path, strict=False)
    records = [record for record in grouping.files.values() if record.is_dwi]
    plus = [dataclasses.replace(record, multipart_id=('acq-part+A',)) for record in records]
    regrouped = build_grouping(plus, subject_id='01')
    assert 'multipartid-acq-invalid' not in issue_codes(regrouped.errors)
    names = [concat.output_name for concat in regrouped.concatenation_groups.values()]
    assert any('acq-part+A' in name for name in names)


def test_name_collision(tmp_path):
    """Colliding output names are a hard error; the fix is 'acq-' MultipartIDs."""
    with pytest.raises(GroupingError, match='output-name-collision'):
        load_scenario('name_collision', tmp_path)

    grouping = load_scenario('name_collision', tmp_path / 'nonstrict', strict=False)
    assert 'output-name-collision' in issue_codes(grouping.errors)


def test_per_axis_curated_fmaps_merge_after_correction(tmp_path):
    """Per-axis curated estimations form separate units whose corrected
    results package into one final output (formerly a name collision)."""
    grouping = load_scenario('name_collision_inferred', tmp_path)

    (concat,) = grouping.concatenation_groups.values()
    assert concat.output_name == 'sub-01'
    assert len(concat.correction_units) == 2
    assert 'output-name-collision' not in issue_codes(grouping.errors)


def test_fieldmapless_is_off_by_default(tmp_path):
    """Series no fieldmap reaches are left uncorrected unless a reference is named."""
    grouping = load_scenario('fieldmapless_t2w', tmp_path)

    assert not grouping.estimations
    assert all(source is None for source in grouping.application.values())
    assert not grouping.errors


def test_fieldmapless_t2w_synb0_is_the_default_method(tmp_path):
    """With a reference named, the default method is SynB0 + TOPUP: a T2w on disk does
    not bring unpile in, and every HMC method can run it."""
    grouping = load_scenario('fieldmapless_t2w', tmp_path, sdc_anat_reference='synb0')

    assert list(grouping.estimations) == ['auto+synb0']
    estimation = grouping.estimations['auto+synb0']
    assert estimation.method is CorrectionMethod.SYNB0
    assert estimation.reference == 'synb0'
    assert estimation.provenance is Provenance.INFERRED
    assert basenames(estimation.sources) == ['sub-01_T1w.nii.gz']
    assert grouping.synb0_requested

    dwi_path = grouping.dwi_files[0]
    assert grouping.application[dwi_path] == 'auto+synb0'
    assert grouping.application_provenance[dwi_path] is Provenance.INFERRED
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert not plan_issues(grouping, selection)


def test_fieldmapless_none_leaves_the_series_uncorrected(tmp_path):
    """--sdc-anat-reference none turns fieldmap-less SDC off, with a warning."""
    grouping = load_scenario('fieldmapless_t2w', tmp_path, sdc_anat_reference='none')

    assert not grouping.estimations
    assert set(grouping.application.values()) == {None}
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert 'no-sdc' in issue_codes(plan_issues(grouping, selection))


def test_fieldmapless_t2w_explicit_unpile(tmp_path):
    """unpile runs only when asked for by name, with every head motion method."""
    grouping = load_scenario(
        'fieldmapless_t2w', tmp_path, fieldmapless_method='unpile', sdc_anat_reference='t2w'
    )

    assert list(grouping.estimations) == ['auto+unpile']
    estimation = grouping.estimations['auto+unpile']
    assert estimation.method is CorrectionMethod.UNPILE
    assert estimation.structural_target == 't2w'
    assert basenames(estimation.sources) == ['sub-01_T2w.nii.gz']

    dwi_path = grouping.dwi_files[0]
    assert grouping.application[dwi_path] == 'auto+unpile'

    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert not [i for i in plan_issues(grouping, selection) if i.severity == 'error']


def test_auto_reference_is_rejected(tmp_path):
    """The old 'auto' ladder is gone; asking for it is a combination error."""
    with pytest.raises(ValueError, match='auto'):
        load_scenario('fieldmapless_t2w', tmp_path, sdc_anat_reference='auto')


def test_t2w_only_subject_needs_a_t1w_for_synb0(tmp_path):
    """Without a T1w a requested SynB0 cannot run: an error that names the way out."""
    grouping = load_scenario(
        'fieldmapless_t2w_only', tmp_path, strict=False, sdc_anat_reference='synb0'
    )

    assert not grouping.estimations
    errors = [issue for issue in grouping.errors if issue.code == 'synb0-requires-t1w']
    assert errors
    assert '--sdc-anat-reference none' in errors[0].message
    # The T2w is the one thing a fieldmap-less correction could use here: unpile is
    # named, as experimental, in the same sentence as its flags.
    assert '--sdc-fieldmapless-method unpile --sdc-anat-reference t2w' in errors[0].message
    assert 'experimental' in errors[0].message


def test_ignore_t2w_removes_the_t2w_from_indexing(tmp_path):
    """``--ignore t2w`` drops the T2w record entirely; the T1w-based SynB0 still runs."""
    grouping = load_scenario(
        'fieldmapless_t2w', tmp_path, ignore_t2w=True, sdc_anat_reference='synb0'
    )

    assert grouping.policy.ignore_t2w
    assert not grouping.anat_files('T2w')  # the T2w was never indexed
    assert list(grouping.estimations) == ['auto+synb0']

    with pytest.raises(GroupingError, match='unpile-requires-t2w'):
        load_scenario(
            'fieldmapless_t2w',
            tmp_path / 'unpile',
            ignore_t2w=True,
            fieldmapless_method='unpile',
            sdc_anat_reference='t2w',
        )


def test_synb0_without_anatomicals_is_an_error(tmp_path):
    """No T1w at all: a requested SynB0 reference reports an error, not a silent skip."""
    grouping = load_scenario('fieldmapless_t1w_only', tmp_path, strict=False)
    records = [record for record in grouping.files.values() if not record.is_anat]
    regrouped = build_grouping(records, subject_id='01', sdc_anat_reference='synb0')

    assert not regrouped.estimations
    assert set(regrouped.application.values()) == {None}
    assert 'synb0-requires-t1w' in issue_codes(regrouped.errors)


def test_force_sdc_anat_reference_requires_a_method(tmp_path):
    """--force sdc-anat-reference with fieldmap-less SDC off is an error issue."""
    with pytest.raises(GroupingError, match='force-sdc-anat-reference-needs-method'):
        load_scenario(
            'fieldmapless_t2w', tmp_path, sdc_anat_reference='none', force_sdc_anat_reference=True
        )

    grouping = load_scenario(
        'fieldmapless_t2w',
        tmp_path / 'nonstrict',
        sdc_anat_reference='none',
        force_sdc_anat_reference=True,
        strict=False,
    )
    assert 'force-sdc-anat-reference-needs-method' in issue_codes(grouping.errors)


def test_fieldmapless_t1w_only(tmp_path):
    """No fieldmap and no T2w: SynB0 + TOPUP when asked for; uncorrected by default."""
    grouping = load_scenario('fieldmapless_t1w_only', tmp_path, sdc_anat_reference='synb0')
    assert list(grouping.estimations) == ['auto+synb0']

    grouping = load_scenario('fieldmapless_t1w_only', tmp_path / 'none', sdc_anat_reference='none')
    assert not grouping.estimations
    assert set(grouping.application.values()) == {None}
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert 'no-sdc' in issue_codes(plan_issues(grouping, selection))


def _no_sdc_message(grouping):
    (issue,) = [issue for issue in plan_issues(grouping, EDDY_TOPUP) if issue.code == 'no-sdc']
    return issue.message


def test_no_sdc_warning_names_what_the_subject_can_use(tmp_path):
    """Off by default, the no-sdc warning offers SynB0 when a T1w exists, names the
    experimental unpile only when a T2w is all there is, and offers nothing otherwise."""
    with_t1w = _no_sdc_message(load_scenario('fieldmapless_t1w_only', tmp_path / 't1w'))
    assert '--sdc-anat-reference synb0' in with_t1w
    assert 'unpile' not in with_t1w

    both = _no_sdc_message(load_scenario('fieldmapless_t2w', tmp_path / 'both'))
    assert '--sdc-anat-reference synb0' in both
    assert 'unpile' not in both

    t2w_only = _no_sdc_message(load_scenario('fieldmapless_t2w_only', tmp_path / 't2w'))
    assert '--sdc-fieldmapless-method unpile --sdc-anat-reference t2w' in t2w_only
    assert 'experimental' in t2w_only
    assert 'synb0' not in t2w_only

    grouping = load_scenario('fieldmapless_t1w_only', tmp_path / 'noanat', strict=False)
    records = [record for record in grouping.files.values() if not record.is_anat]
    nothing = _no_sdc_message(build_grouping(records, subject_id='01'))
    assert 'No anatomical image' in nothing
    assert '--sdc-anat-reference' not in nothing


def test_fieldmapless_t1w_only_synb0(tmp_path):
    """sdc_anat_reference='synb0' corrects the same data via a synthetic b=0."""
    grouping = load_scenario('fieldmapless_t1w_only', tmp_path, sdc_anat_reference='synb0')

    assert list(grouping.estimations) == ['auto+synb0']
    estimation = grouping.estimations['auto+synb0']
    assert estimation.method is CorrectionMethod.SYNB0
    assert estimation.provenance is Provenance.INFERRED
    assert basenames(estimation.sources) == ['sub-01_T1w.nii.gz']

    dwi_path = grouping.dwi_files[0]
    assert grouping.application[dwi_path] == 'auto+synb0'

    # The synthetic b=0 is a target every selection can consume: TOPUP's missing
    # blip (fsl/mixed) or the unpile registration target (tortoise/mixed)
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert not plan_issues(grouping, selection)


def test_fieldmapless_t1w_only_invt1w(tmp_path):
    """fieldmapless_method='syn' with sdc_anat_reference='invt1w' corrects via the
    classic SyN registration."""
    grouping = load_scenario(
        'fieldmapless_t1w_only', tmp_path, fieldmapless_method='syn', sdc_anat_reference='invt1w'
    )

    assert list(grouping.estimations) == ['auto+syn']
    estimation = grouping.estimations['auto+syn']
    assert estimation.method is CorrectionMethod.NIPREPS_SYN
    assert estimation.provenance is Provenance.INFERRED
    assert basenames(estimation.sources) == ['sub-01_T1w.nii.gz']

    dwi_path = grouping.dwi_files[0]
    assert grouping.application[dwi_path] == 'auto+syn'

    # SyN routes through init_sdc_wf under every selection: feasible everywhere (the
    # mixed path only warns that DRBUDDI has nothing to refine).
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert not [i for i in plan_issues(grouping, selection) if i.severity == 'error']


def test_syn_never_overrides_a_real_fieldmap(tmp_path):
    """sdc_anat_reference is a fallback: a series with a fieldmap keeps it."""
    grouping = load_scenario(
        'gre_phasediff', tmp_path, fieldmapless_method='syn', sdc_anat_reference='invt1w'
    )

    methods = {est.method for est in grouping.estimations.values()}
    assert CorrectionMethod.NIPREPS_SYN not in methods
    assert CorrectionMethod.PHASEDIFF in methods


def test_ignore_sdc_disables_all_correction(tmp_path):
    """``ignore_sdc`` leaves every series uncorrected -- fieldmaps AND reverse-PE.

    ``mixed_trt`` is an opposite-PE pair that normally gets a PEPOLAR estimation
    from the reverse-PE heuristic, so a lack of estimations proves the heuristic
    (not just fmap/ indexing) is off. Opposite-PE series stay separate outputs,
    since merging them without SDC would stack opposing distortions.
    """
    grouping = load_scenario('mixed_trt', tmp_path, ignore_sdc=True)

    assert not grouping.estimations
    assert set(grouping.application.values()) == {None}
    output_names = sorted(c.output_name for c in grouping.concatenation_groups.values())
    assert output_names == ['sub-01_dir-AP', 'sub-01_dir-PA']


def test_syn_missing_pedir(tmp_path):
    """SyN on a series without PhaseEncodingDirection is a hard error."""
    with pytest.raises(GroupingError, match='syn-missing-pedir'):
        load_scenario(
            'missing_pedir', tmp_path, fieldmapless_method='syn', sdc_anat_reference='invt1w'
        )

    grouping = load_scenario(
        'missing_pedir',
        tmp_path / 'nonstrict',
        fieldmapless_method='syn',
        sdc_anat_reference='invt1w',
        strict=False,
    )
    assert 'syn-missing-pedir' in issue_codes(grouping.errors)
    # The series that does have PE info still gets its SyN estimation.
    assert 'auto+syn' in grouping.estimations


def test_gre_intendedfor_does_not_stop_reverse_pe_inference(tmp_path):
    """A GRE fieldmap's IntendedFor lets the series still pair up: the inferred
    reverse phase-encoding pairing outranks the GRE fieldmap, which stays a
    candidate that only initializes a registration."""
    grouping = load_scenario('gre_rpe_intendedfor', tmp_path, strict=False)

    assert set(grouping.estimations) == {'auto+fmap+sub-01', 'auto+pepolar+j'}
    assert set(grouping.application.values()) == {'auto+pepolar+j'}
    assert set(grouping.application_candidates.values()) == {
        ('auto+pepolar+j', 'auto+fmap+sub-01')
    }
    assert grouping.initializes_only('auto+fmap+sub-01')
    (unused,) = [issue for issue in grouping.warnings if issue.code == 'estimation-unused']
    assert 'initializes DRBUDDI or unpile' in unused.message


def test_curated_gre_on_a_reverse_pe_pair_is_not_second_guessed(tmp_path):
    """Curation still stops the reverse phase-encoding heuristic: a GRE fieldmap
    curated onto both series corrects both."""
    grouping = load_scenario('gre_rpe_curated', tmp_path, strict=False)

    assert set(grouping.estimations) == {'gre'}
    assert set(grouping.application.values()) == {'gre'}
    assert not grouping.initializes_only('gre')


def test_t2w_hcp_pepolar_wins(tmp_path):
    """A real PEPOLAR pair always beats the fieldmap-less fallback."""
    grouping = load_scenario('t2w_hcp', tmp_path)

    assert list(grouping.estimations) == ['auto+pepolar+j']
    assert set(grouping.application.values()) == {'auto+pepolar+j'}
    # The T2w is still indexed (DRBUDDI can use it as a structural target)
    assert grouping.anat_files('T2w')


def test_t2w_hcp_forced_t2w_overrides_fieldmap(tmp_path):
    """force_sdc_anat_reference replaces the PEPOLAR pairing for every series."""
    grouping = load_scenario(
        't2w_hcp',
        tmp_path,
        fieldmapless_method='unpile',
        sdc_anat_reference='t2w',
        force_sdc_anat_reference=True,
    )

    estimation = grouping.estimations['auto+unpile']
    assert estimation.provenance is Provenance.FORCED
    assert set(grouping.application.values()) == {'auto+unpile'}
    assert all(prov is Provenance.FORCED for prov in grouping.application_provenance.values())
    # The losing PEPOLAR estimation stays visible (unapplied) so the report's
    # "(also eligible: ...)" line resolves to something the reader can look up
    assert 'auto+pepolar+j' in grouping.estimations

    # unpile runs after every head motion method
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert not [i for i in plan_issues(grouping, selection) if i.severity == 'error']


def test_force_unpile_requires_t2w(tmp_path):
    """Forcing unpile without a T2w is a hard error."""
    with pytest.raises(GroupingError, match='unpile-requires-t2w'):
        load_scenario(
            'hcp_style',
            tmp_path,
            fieldmapless_method='unpile',
            sdc_anat_reference='t2w',
            force_sdc_anat_reference=True,
        )


def test_forced_synb0_overrides_the_pepolar_pairing(tmp_path):
    """--force sdc-anat-reference escalates the synb0 fallback to an override."""
    grouping = load_scenario(
        't2w_hcp', tmp_path, sdc_anat_reference='synb0', force_sdc_anat_reference=True
    )

    estimation = grouping.estimations['auto+synb0']
    assert estimation.method is CorrectionMethod.SYNB0
    assert estimation.provenance is Provenance.FORCED
    assert set(grouping.application.values()) == {'auto+synb0'}
    assert grouping.synb0_requested
    # The losing PEPOLAR estimation stays visible (unapplied) for the report.
    assert 'auto+pepolar+j' in grouping.estimations


def test_synb0_fallback_defers_to_a_real_fieldmap(tmp_path):
    """Un-forced, the synb0 fallback does nothing when fieldmaps cover everything."""
    grouping = load_scenario('t2w_hcp', tmp_path, sdc_anat_reference='synb0')

    assert list(grouping.estimations) == ['auto+pepolar+j']
    assert set(grouping.application.values()) == {'auto+pepolar+j'}
    # No SyNb0 estimation exists, so no synthetic b=0 is available either.
    assert not grouping.synb0_requested


def test_curated_unpile(tmp_path):
    """A T2w B0FieldIdentifier named by a DWI's B0FieldSource: curated unpile."""
    grouping = load_scenario('curated_unpile', tmp_path)

    assert list(grouping.estimations) == ['anatreg']
    estimation = grouping.estimations['anatreg']
    assert estimation.method is CorrectionMethod.UNPILE
    assert estimation.provenance is Provenance.CURATED

    dwi_path = grouping.dwi_files[0]
    assert grouping.application[dwi_path] == 'anatreg'
    assert grouping.application_provenance[dwi_path] is Provenance.CURATED

    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        assert not [i for i in plan_issues(grouping, selection) if i.severity == 'error']


def test_synb0_missing_pedir(tmp_path):
    """SyNb0 on a series without PhaseEncodingDirection is a hard error."""
    with pytest.raises(GroupingError, match='synb0-missing-pedir'):
        load_scenario('missing_pedir', tmp_path, sdc_anat_reference='synb0')

    grouping = load_scenario(
        'missing_pedir', tmp_path / 'nonstrict', sdc_anat_reference='synb0', strict=False
    )
    assert 'synb0-missing-pedir' in issue_codes(grouping.errors)
    # The series that does have PE info still gets its SyNb0 estimation
    assert 'auto+synb0' in grouping.estimations


def test_shell_mix(tmp_path):
    """Shelled + non-shelled series in one output: eddy errors, TORTOISE warns."""
    grouping = load_scenario('shell_mix', tmp_path)

    assert set(basenames(grouping.dwi_files)) == {
        'sub-01_dir-AP_dwi.nii.gz',
        'sub-01_dir-PA_dwi.nii.gz',
    }
    shelled_states = {
        grouping.files[path].filename: grouping.files[path].shelled for path in grouping.dwi_files
    }
    assert shelled_states == {
        'sub-01_dir-AP_dwi.nii.gz': True,
        'sub-01_dir-PA_dwi.nii.gz': False,
    }

    # One PEPOLAR estimation, one output holding both series
    (concat,) = grouping.concatenation_groups.values()
    assert len(concat.dwi_files) == 2

    for selection in (EDDY_TOPUP, EDDY_TOPUP_DRBUDDI):
        codes = issue_codes(plan_issues(grouping, selection))
        assert 'eddy-requires-shelled' in codes
    tortoise_issues = plan_issues(grouping, TORTOISE_DRBUDDI)
    assert 'mixed-shelled-nonshelled' in issue_codes(tortoise_issues)
    assert all(issue.severity == 'warning' for issue in tortoise_issues)


def test_nonshelled_pair(tmp_path):
    """All-non-shelled data: eddy errors; TORTOISE is clean (no mixture)."""
    grouping = load_scenario('nonshelled_pair', tmp_path)

    assert all(grouping.files[path].shelled is False for path in grouping.dwi_files)
    for selection in (EDDY_TOPUP, EDDY_TOPUP_DRBUDDI):
        assert 'eddy-requires-shelled' in issue_codes(plan_issues(grouping, selection))
    tortoise_codes = issue_codes(plan_issues(grouping, TORTOISE_DRBUDDI))
    assert 'mixed-shelled-nonshelled' not in tortoise_codes
    assert 'eddy-requires-shelled' not in tortoise_codes


def test_shelling_undetermined_skips_checks(tmp_path):
    """Fixtures without bval files leave shelled undetermined: no data checks."""
    grouping = load_scenario('hcp_style', tmp_path)
    assert all(grouping.files[path].shelled is None for path in grouping.dwi_files)
    for selection in (EDDY_TOPUP, TORTOISE_DRBUDDI, EDDY_TOPUP_DRBUDDI):
        codes = issue_codes(plan_issues(grouping, selection))
        assert 'eddy-requires-shelled' not in codes
        assert 'mixed-shelled-nonshelled' not in codes


def test_maxb_mismatch(tmp_path):
    """Very different maximum b-values in one output draw a warning."""
    grouping = load_scenario('maxb_mismatch', tmp_path)

    max_bvals = {
        grouping.files[p].filename: grouping.files[p].max_bval for p in grouping.dwi_files
    }
    assert max_bvals == {
        'sub-01_dir-AP_dwi.nii.gz': 1000.0,
        'sub-01_dir-PA_dwi.nii.gz': 3000.0,
    }
    assert 'maxb-mismatch' in issue_codes(grouping.warnings)


def test_fov_shift(tmp_path):
    """A rigid FoV offset warns (with unverifiable shim evidence here)."""
    grouping = load_scenario('fov_shift', tmp_path)

    (issue,) = (i for i in grouping.issues if i.code == 'fov-shifted')
    assert issue.severity == 'warning'
    assert 'cannot be verified' in issue.message
    assert '11.2 mm' in issue.message


def test_fov_oblique(tmp_path):
    """Differently-oriented FoVs error by default; ignore_fov downgrades."""
    with pytest.raises(GroupingError, match='fov-oblique'):
        load_scenario('fov_oblique', tmp_path)

    grouping = load_scenario('fov_oblique', tmp_path / 'nonstrict', strict=False)
    (issue,) = (i for i in grouping.issues if i.code == 'fov-oblique')
    assert issue.severity == 'error'
    assert '5.0 degrees' in issue.message

    grouping = load_scenario('fov_oblique', tmp_path / 'ignored', ignore_fov=True)
    (issue,) = (i for i in grouping.issues if i.code == 'fov-oblique')
    assert issue.severity == 'warning'


def test_fov_grid_mismatch_is_not_ignorable(tmp_path):
    """Different voxel grids are a hard error even with ignore_fov."""
    with pytest.raises(GroupingError, match='fov-grid-mismatch'):
        load_scenario('fov_grid', tmp_path)

    with pytest.raises(GroupingError, match='fov-grid-mismatch'):
        load_scenario('fov_grid', tmp_path / 'still-strict', ignore_fov=True)


def test_mixed_refinement_needs_rpe_series(tmp_path):
    """A second DRBUDDI stage without reverse-PE dMRI series draws a warning.

    abcd_style (epi fmap only, no T2w): the warning says correction is
    single-stage. abcd_t2w (same + T2w): still single-stage, and the T2w
    brings no unpile stage into the preview.
    """
    from qsiplan import describe_processing

    grouping = load_scenario('abcd_style', tmp_path)
    (issue,) = (
        i
        for i in plan_issues(grouping, EDDY_TOPUP_DRBUDDI)
        if i.code == 'drbuddi-refinement-not-useful'
    )
    assert 'probably not useful' in issue.message
    assert 'single-stage' in issue.message

    grouping = load_scenario('abcd_t2w', tmp_path)
    (issue,) = (
        i
        for i in plan_issues(grouping, EDDY_TOPUP_DRBUDDI)
        if i.code == 'drbuddi-refinement-not-useful'
    )
    assert 'single-stage' in issue.message
    assert 'unpile' not in describe_processing(grouping, EDDY_TOPUP_DRBUDDI)


def test_mixed_refinement_with_rpe_series(tmp_path):
    """With reverse-PE dMRI series the DRBUDDI refinement stage is legitimate."""
    from qsiplan import describe_processing

    grouping = load_scenario('t2w_hcp', tmp_path)
    assert 'drbuddi-refinement-not-useful' not in issue_codes(
        plan_issues(grouping, EDDY_TOPUP_DRBUDDI)
    )
    preview = describe_processing(grouping, EDDY_TOPUP_DRBUDDI)
    assert 'DRBUDDI re-estimates distortion along the j axis' in preview
    # The T2w still rides along as DRBUDDI's structural target
    assert 'structural registration target' in preview


def test_synb0_unit_leaves_drbuddi_on_the_t2w(tmp_path):
    """The stranded run-2 series gets SyNb0 + TOPUP after DIFFPREP; the curated
    PEPOLAR pair's DRBUDDI keeps the T2w as its structural target."""
    from qsiplan import describe_processing

    grouping = load_scenario(
        'partial_curation_stranded', tmp_path, strict=False, sdc_anat_reference='synb0'
    )
    # The curated fieldmap still wins for the run-1 pair; run-2 gets SyNb0.
    applied = {op.basename(path): chosen for path, chosen in grouping.application.items()}
    assert applied == {
        'sub-01_dir-AP_run-1_dwi.nii.gz': 'pepolar01',
        'sub-01_dir-PA_run-1_dwi.nii.gz': 'pepolar01',
        'sub-01_dir-AP_run-2_dwi.nii.gz': 'auto+synb0',
    }
    assert grouping.synb0_requested
    preview = describe_processing(grouping, TORTOISE_DRBUDDI)
    assert 'SyNb0 synthesizes an undistorted b=0 image from the T1w' in preview
    assert 'DRBUDDI additionally uses the T2w image (sub-01_T2w.nii.gz)' in preview


def _session_of(path):
    """The ses- entity of a BIDS path, e.g. 'ses-1'."""
    return op.basename(path).split('_')[1]


def test_multi_session_curated_multipart(tmp_path):
    """A curated MultipartID reused across sessions makes one output per
    session, never a cross-session concatenation of the two timepoints."""
    grouping = load_scenario('multi_session_curated_multipart', tmp_path)

    # Unique per-session curated PEPOLAR fields - one per session, no pooling.
    assert set(grouping.estimations) == {'dwi_b0_field_ses1', 'dwi_b0_field_ses2'}
    for est in grouping.estimations.values():
        assert est.provenance is Provenance.CURATED
        assert est.method is CorrectionMethod.PEPOLAR
        assert len({_session_of(src) for src in est.sources}) == 1
    assert not grouping.errors

    # Two outputs, one per session, both labelled acq-combined; neither mixes
    # files from two sessions.
    assert {c.output_name for c in grouping.concatenation_groups.values()} == {
        'sub-01_ses-1_acq-combined',
        'sub-01_ses-2_acq-combined',
    }
    for concat in grouping.concatenation_groups.values():
        assert concat.multipart_id == 'acq-combined'
        assert concat.provenance is Provenance.CURATED
        assert len({_session_of(f) for f in concat.dwi_files}) == 1

    # Each DWI is corrected by its own session's field.
    ses_field = {'ses-1': 'dwi_b0_field_ses1', 'ses-2': 'dwi_b0_field_ses2'}
    for path in grouping.dwi_files:
        assert grouping.application[path] == ses_field[_session_of(path)]


def test_multi_session_b0field_reused(tmp_path):
    """A B0FieldIdentifier declared in two sessions errors and is skipped,
    leaving the DWIs that named it uncorrected."""
    grouping = load_scenario(
        'multi_session_b0field_reused', tmp_path, strict=False, sdc_anat_reference='none'
    )

    assert 'b0field-multisession' in issue_codes(grouping.errors)
    # The reused identifier builds no estimation...
    assert 'dwi_b0_field' not in grouping.estimations
    # ...so the DWIs that named it as B0FieldSource are left unresolved.
    assert 'unresolvable-b0fieldsource' in issue_codes(grouping.errors)
    assert all(source is None for source in grouping.application.values())


def test_multi_session_shared_fmap(tmp_path):
    """A session-less fmap shared across sessions is one field (a cross-session
    wildcard), not split per session."""
    grouping = load_scenario('multi_session_shared_fmap', tmp_path)

    # A single shared field keeps its bare id - not split into per-session ids.
    assert list(grouping.estimations) == ['shared_field']
    est = grouping.estimations['shared_field']
    assert est.provenance is Provenance.CURATED
    assert est.method is CorrectionMethod.PEPOLAR
    # Its sources are the two session-less epi fmaps.
    assert len(est.sources) == 2
    assert all(op.basename(src).startswith('sub-01_dir-') for src in est.sources)

    # DWIs in both sessions resolve to the one shared field.
    assert {grouping.application[path] for path in grouping.dwi_files} == {'shared_field'}

    # Still one output per session.
    assert {c.output_name for c in grouping.concatenation_groups.values()} == {
        'sub-01_ses-1_dir-AP',
        'sub-01_ses-2_dir-AP',
    }
