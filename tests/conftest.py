import pytest
from dataclasses import replace

from linebeads.pipeline import open_fixture
from linebeads.lane_samples.service import load_samples
from linebeads.surface_windows.service import build_windows
from linebeads.reflection_factors.service import fit_features, transform_windows, numeric_fields
from linebeads.bead_kernel.service import fit_model, predict
from linebeads.night_accuracy.service import prepare_verification, validate_predictions
from linebeads.seasonal_mix.service import fit_baseline, scan_current
from linebeads.retrocheck_slots.service import plan_jobs
from linebeads.retrocheck_slots.contracts import Policy


@pytest.fixture
def observation():
    return dict(open_fixture()['records'][0])


@pytest.fixture(scope='session')
def fitted_vectors():
    sample = open_fixture()
    intake = load_samples(sample['records'],sample['as_of'])
    windows = build_windows(intake.entries)
    reference = fit_features(windows.train)
    prepared = transform_windows(windows,reference)
    return prepared.train, prepared.live, reference.fingerprint


@pytest.fixture(scope='session')
def prediction(fitted_vectors):
    train, live, stamp = fitted_vectors
    anchor = fit_model(train,stamp)
    inferred = predict(anchor,live[:1],stamp)[0]
    return inferred


@pytest.fixture(scope='session')
def frozen_kit():
    """冻结的特征、模型、校准与策略，补读试算必须沿用同一套。"""
    doc = open_fixture()
    intake = load_samples(doc['records'], doc['as_of'])
    windows = build_windows(intake.entries)
    state = fit_features(windows.train)
    features = transform_windows(windows, state)
    fit = fit_model(features.train, state.fingerprint)
    calibration = prepare_verification(predict(fit, features.calibration, state.fingerprint))
    policy = Policy.select(12, 'balanced')
    return {'state': state, 'features': features, 'fit': fit, 'calibration': calibration,
            'policy': policy, 'train': features.train, 'live': features.live}


@pytest.fixture
def review_runner(frozen_kit):
    kit = frozen_kit

    def grade(live_vectors, calibration=None):
        calibration = kit['calibration'] if calibration is None else calibration
        scored = predict(kit['fit'], live_vectors, kit['state'].fingerprint)
        checked = validate_predictions(scored, calibration)
        drift = scan_current(fit_baseline(kit['train'], kit['state'].fingerprint),
                             live_vectors, kit['state'].fingerprint)
        allocation = plan_jobs(checked, drift.domain, 12, 'balanced')
        return checked, allocation

    def make_live(specs):
        """specs: (key, cohort, missing) 元组序列，基于当班首单复制改写。"""
        anchor = kit['live'][0]
        vectors = [replace(anchor, key=key, cohort=cohort, missing=tuple(missing))
                   for key, cohort, missing in specs]
        return tuple(vectors) + kit['live']

    def wet_training(cohort='沿江支线', wet_pct=85.0, key='AAA-WET-REF'):
        anchor = next(v for v in kit['train'] if v.cohort == cohort)
        raw = list(anchor.input_values)
        raw[2] = wet_pct
        normalized, factors, excursions = numeric_fields(tuple(raw), kit['state'])
        return replace(anchor, key=key, day=10, input_values=tuple(raw),
                       values=normalized, factors=factors, excursions=excursions, missing=())

    return {'grade': grade, 'make_live': make_live, 'wet_training': wet_training, 'kit': kit}
