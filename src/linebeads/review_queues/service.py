from dataclasses import replace
from math import isclose, isfinite
from itertools import combinations

from ..bead_kernel.service import predict_one
from ..night_accuracy.service import check_point
from ..reflection_factors.contracts import RAW_KEYS
from ..reflection_factors.service import numeric_fields
from ..retrocheck_slots.service import recommend
from .contracts import PENDING, ReviewTarget, TrialReading, TrialAssessment, ReviewPlan, ReviewSettlement

# 现场补读与试算读数按仪表分辨率比较，留 1e-6 的舍入余量。
READING_TOLERANCE = 1e-6


def _field_index(field):
    return RAW_KEYS.index(field)


def select_reference(training_vectors, cohort, field):
    """同区一张成熟训练单：读数非空，按单号取确定的最小者。"""
    position = _field_index(field)
    candidates = [vector for vector in training_vectors
                  if vector.cohort == cohort and vector.input_values[position] is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda vector: vector.key)


def build_targets(checked_live, jobs):
    """人工判读单才进入补读队列；实测触发暂停的单照常暂停，不在此列。"""
    job_by_key = {job.key: job for job in jobs}
    targets = []
    for assessment in checked_live:
        job = job_by_key[assessment.raw.key]
        if job.state != '人工判读' or not assessment.raw.missing:
            continue
        targets.append(ReviewTarget(job.key, job.cohort, tuple(assessment.raw.missing),
                                    job.state, job.reason, job.cost))
    return tuple(sorted(targets, key=lambda item: item.key))


def _completed_vector(vector, value_map, feature_state):
    adjusted = tuple(value_map[field] if field in value_map else value
                     for field, value in zip(RAW_KEYS, vector.input_values, strict=True))
    normalized, factors, excursions = numeric_fields(adjusted, feature_state)
    return replace(vector, values=normalized, factors=factors,
                   input_values=adjusted, excursions=excursions, missing=())


def _classify(checked, job):
    """非暂停且没有可信区间时不能在候选/观察间定性，一律留待判。"""
    if job.state == '暂停':
        return '暂停', job.reason
    if checked.upper is None:
        return PENDING, 'NO_INTERVAL'
    if job.state == '人工判读':
        return PENDING, job.reason
    return job.state, job.reason


def assess_trial(vector, value_map, feature_state, fit, calibration, policy):
    """训练与试算共用同一套特征，并沿用冻结模型和本班校准。"""
    completed = _completed_vector(vector, value_map, feature_state)
    checked = check_point(predict_one(fit, completed), calibration)
    job = recommend(checked, frozenset(), policy)
    state, reason = _classify(checked, job)
    return TrialAssessment(round(checked.estimate, 4),
                           None if checked.lower is None else round(checked.lower, 4),
                           None if checked.upper is None else round(checked.upper, 4),
                           state, reason, checked.upper is not None)


def prepare_catalog(targets, live_vectors, training_vectors, feature_state, fit, calibration, policy):
    """为每张目标单准备同区试算读数与试算判定，并登记缺同区参考的单。"""
    vectors = {item.key: item for item in live_vectors}
    readings_by_target = {}
    trials = {}
    unsupported = []
    for target in targets:
        readings = {}
        for field in target.missing:
            reference = select_reference(training_vectors, target.cohort, field)
            if reference is None:
                readings = None
                break
            readings[field] = TrialReading(target.cohort, field, reference.key,
                                           reference.input_values[_field_index(field)])
        if not readings:
            unsupported.append(target)
            continue
        readings_by_target[target.key] = readings
        value_map = {field: reading.value for field, reading in readings.items()}
        trials[target.key] = assess_trial(vectors[target.key], value_map,
                                          feature_state, fit, calibration, policy)
    return readings_by_target, trials, tuple(sorted(unsupported, key=lambda item: item.key))


def required_work(targets, readings_by_target):
    """同区同一量项共用一份工时：按 (作业区, 量项) 去重。"""
    items = set()
    per_target = {}
    for target in targets:
        if target.key not in readings_by_target:
            continue
        own = tuple(sorted((target.cohort, field) for field in readings_by_target[target.key]))
        per_target[target.key] = own
        items.update(own)
    return tuple(sorted(items)), per_target


def choose_targets(targets, per_target_work, budget):
    """预算内先让最多单定案，单量相同再少占工时，最后按单号集合保证确定性。

    目标单数量很小（当班缺测人工判读单），穷举所有可行子集取最优。
    """
    eligible = sorted((target for target in targets if target.key in per_target_work),
                      key=lambda item: item.key)
    best = None
    for width in range(len(eligible), -1, -1):
        for subset in combinations(eligible, width):
            work = frozenset(item for target in subset for item in per_target_work[target.key])
            if len(work) > budget:
                continue
            keys = tuple(target.key for target in subset)
            candidate = (width, -len(work), keys)
            if best is None or _prefer(candidate, best[0]):
                best = (candidate, frozenset(keys), work)
        if best is not None and best[0][0] == width:
            break
    if best is None:
        return (), tuple(eligible), frozenset()
    _, chosen_keys, used = best
    chosen = tuple(target for target in eligible if target.key in chosen_keys)
    deferred = tuple(target for target in eligible if target.key not in chosen_keys)
    return chosen, deferred, used


def _prefer(candidate, current):
    """定案单量多者优先，单量相同工时少者优先，再相同取单号集合最小者。"""
    if candidate[0] != current[0]:
        return candidate[0] > current[0]
    if candidate[1] != current[1]:
        return candidate[1] > current[1]
    return candidate[2] < current[2]

def build_review_queues(checked_live, jobs, live_vectors, training_vectors,
                        feature_state, fit, calibration, policy, budget):
    """签发人工判读单的补读清单。"""
    if type(budget) is not int or budget < 0:
        raise ValueError('补读工时预算须为非负整数')
    targets = build_targets(checked_live, jobs)
    readings_by_target, trials, unsupported = prepare_catalog(
        targets, live_vectors, training_vectors, feature_state, fit, calibration, policy)
    work_items, per_target_work = required_work(targets, readings_by_target)
    chosen, deferred, used_items = choose_targets(targets, per_target_work, budget)
    chosen_keys = {target.key for target in chosen}
    expected_by_target = {
        target.key: {field: reading.value for field, reading in readings_by_target[target.key].items()}
        for target in chosen
    }
    listed_readings = tuple(sorted(
        (reading for target in chosen for reading in readings_by_target[target.key].values()),
        key=lambda reading: (reading.cohort, reading.field, reading.source_key)))
    listed_trials = {key: trials[key] for key in sorted(chosen_keys)}
    return ReviewPlan(tuple(chosen), listed_readings, listed_trials,
                      tuple(sorted(used_items)), len(used_items), budget,
                      budget - len(used_items), deferred, unsupported, expected_by_target)


def _reply_matches(target, plan, reply):
    if not isinstance(reply, dict):
        return False
    expected = plan.expected[target.key]
    for field in target.missing:
        sent = reply.get(field)
        if isinstance(sent, bool) or not isinstance(sent, (int, float)) \
                or not isfinite(float(sent)):
            return False
        if field not in expected or not isclose(float(sent), float(expected[field]),
                                                 abs_tol=READING_TOLERANCE):
            return False
    return True


def settle_reviews(plan, replies):
    """回填补读回报：与相符试算一致才定案，无相符读数就留待判。"""
    if not isinstance(replies, dict):
        raise ValueError('补读回报须按单号映射')
    settlements = []
    for target in plan.targets:
        trial = plan.trials[target.key]
        if not _reply_matches(target, plan, replies.get(target.key)):
            settlements.append(ReviewSettlement(target.key, PENDING, 'TRIAL_MISMATCH',
                                                False, '回报缺失或与试算读数不相符，留待判'))
            continue
        if trial.state == '暂停':
            state, reason = '暂停', trial.reason
        elif not trial.has_interval:
            state, reason = PENDING, 'NO_INTERVAL'
        else:
            state, reason = trial.state, trial.reason
        settlements.append(ReviewSettlement(target.key, state, reason, True,
                                            '回填与试算相符，按试算定案'))
    for target in plan.unsupported:
        settlements.append(ReviewSettlement(target.key, PENDING, 'NO_REFERENCE',
                                            False, '同区没有成熟训练单提供读数，留待判'))
    return tuple(sorted(settlements, key=lambda item: item.key))
