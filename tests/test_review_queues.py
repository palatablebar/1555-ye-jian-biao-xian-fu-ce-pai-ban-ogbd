from dataclasses import replace

import pytest

from linebeads.review_queues.service import (
    build_review_queues, settle_reviews, select_reference,
)
from linebeads.review_queues.evidence import checklist_rows, work_share_rows, settlement_rows, review_summary
from linebeads.night_accuracy.service import prepare_verification
from linebeads.pipeline import preview, execute, open_fixture


def build(review_runner, specs, budget=12, *, calibration=None, training=None):
    runner = review_runner
    kit = runner['kit']
    live = runner['make_live'](specs)
    train = kit['train'] if training is None else training
    checked, allocation = runner['grade'](live, calibration=calibration)
    plan = build_review_queues(checked, allocation.jobs, live, train, kit['state'],
                               kit['fit'], kit['calibration'] if calibration is None else calibration,
                               kit['policy'], budget)
    return plan, allocation, checked, live


def test_only_manual_review_tickets_with_missing_enter_queue(review_runner):
    # 实测触发暂停的单（无缺测）照常暂停，不进补读队列。
    plan, allocation, _, _ = build(review_runner, [('RV-1', '沿江支线', ('wet_pct', 'beads_g'))])
    keys = {job.key for job in allocation.jobs if job.state == '暂停'}
    assert 'RV-1' not in keys
    target = next(item for item in plan.targets if item.key == 'RV-1')
    assert target.state == '人工判读' and target.missing == ('wet_pct', 'beads_g')
    # 暂停单（样例 LB-1258）从未进入补读清单。
    assert all(item.key != 'LB-1258' for item in plan.targets)


def test_reference_is_same_cohort_mature_training_and_deterministic(review_runner):
    runner = review_runner
    kit = runner['kit']
    ref = select_reference(kit['train'], '沿江支线', 'wet_pct')
    assert ref.cohort == '沿江支线'
    # 同区取单号最小的一张，与遍历顺序无关。
    assert ref.key == min(v.key for v in kit['train']
                          if v.cohort == '沿江支线' and v.input_values[2] is not None)
    assert select_reference(kit['train'], '沿江支线', 'wet_pct') == \
        select_reference(tuple(reversed(kit['train'])), '沿江支线', 'wet_pct')


def test_trial_uses_frozen_features_model_and_calibration(review_runner):
    runner = review_runner
    kit = runner['kit']
    plan, _, _, live = build(review_runner, [('RV-1', '沿江支线', ('wet_pct', 'beads_g'))])
    target = plan.targets[0]
    # 试算读数来自同区训练单，且目标单实测项保持不变（仅补缺项）。
    vector = next(v for v in live if v.key == 'RV-1')
    for field, reading in plan.expected[target.key].items():
        source = select_reference(kit['train'], '沿江支线', field)
        assert reading == source.input_values[{'wet_pct': 2, 'beads_g': 4}[field]]
    # 试算走的是冻结模型 + 本班校准，得到有限估计和可信区间。
    trial = plan.trials['RV-1']
    assert trial.estimate >= 0 and trial.lower is not None and trial.upper is not None
    # 重复构建结果完全一致（冻结参数，无随机性）。
    plan2, _, _, _ = build(review_runner, [('RV-1', '沿江支线', ('wet_pct', 'beads_g'))])
    assert plan2.readings == plan.readings and plan2.trials == plan.trials


def test_same_cohort_same_measure_shares_one_work_unit(review_runner):
    specs = [('SH-A', '沿江支线', ('wet_pct', 'beads_g')),
             ('SH-B', '沿江支线', ('wet_pct', 'surface_c'))]
    plan, _, _, _ = build(review_runner, specs)
    # 沿江支线 wet_pct 由两单共用，只计一份工时：3 个唯一 (区, 量项)。
    assert plan.work_units == 3
    assert ('沿江支线', 'wet_pct') in plan.work_items
    share = {row['共用工时项']: row for row in work_share_rows(plan)}
    assert share['沿江支线 · 潮湿面积']['工时'] == 1
    assert set(share['沿江支线 · 潮湿面积']['覆盖补读单'].split('、')) == {'SH-A', 'SH-B'}


def test_budget_maximizes_settled_then_minimizes_work(review_runner):
    # 两单同区共 wet_pct：合起来 3 份工时；预算 2 只够先定一单。
    specs = [('SH-A', '沿江支线', ('wet_pct', 'beads_g')),
             ('SH-B', '沿江支线', ('wet_pct', 'surface_c'))]
    plan, _, _, _ = build(review_runner, specs, budget=2)
    assert len(plan.targets) == 1 and len(plan.deferred) == 1
    assert plan.work_units <= 2
    # 预算够时两单都定案，且因共用工时只占 3 份。
    full, _, _, _ = build(review_runner, specs, budget=12)
    assert {t.key for t in full.targets} == {'SH-A', 'SH-B'} and full.work_units == 3


def test_budget_prefers_more_tickets_over_cheaper_single(review_runner):
    # 同区两张单共用工时项：SH-A、SH-B 合计仅 3 份工时即可定案两张；
    # 另一张跨区单 RV-X 单独占 2 份。预算 3 时优先把两张同区单都定案（2 单 > 1 单）。
    specs = [('SH-A', '沿江支线', ('wet_pct', 'beads_g')),
             ('SH-B', '沿江支线', ('wet_pct', 'surface_c')),
             ('RV-X', '北联络线', ('traffic_k', 'age_days'))]
    plan, _, _, _ = build(review_runner, specs, budget=3)
    assert len(plan.targets) == 2
    assert {t.key for t in plan.targets} == {'SH-A', 'SH-B'}
    assert plan.work_units == 3
    # 同单量下（预算只够一张），优先占工时更少的单。
    tight, _, _, _ = build(review_runner, specs, budget=2)
    assert len(tight.targets) == 1 and tight.work_units == 2


def test_settlement_candidate_and_observation_distinguishable(review_runner):
    plan, _, _, _ = build(review_runner, [('RV-1', '沿江支线', ('wet_pct', 'beads_g'))])
    matching = {t.key: dict(plan.expected[t.key]) for t in plan.targets}
    settled = {s.key: s for s in settle_reviews(plan, matching)}
    assert settled['RV-1'].state in ('候选', '观察', '暂停')
    assert settled['RV-1'].matched_trial is True
    rows = settlement_rows(tuple(settled.values()))
    assert rows[0]['回填定性'] in ('候选', '观察', '暂停')


def test_settlement_pause_when_trial_hits_hard_rule(review_runner):
    runner = review_runner
    kit = runner['kit']
    # 注入同区高湿成熟训练单，使试算回填后 wet>=75 且 retro<=140 触发暂停。
    wet_ref = runner['wet_training']('沿江支线', 85.0)
    anchor = kit['live'][0]
    target = replace(anchor, key='PAUSE-1', cohort='沿江支线',
                     input_values=(120.0, 200.0, 50.0, 30.0, 300.0, 20.0),
                     missing=('wet_pct', 'beads_g'))
    live = (target,) + kit['live']
    train = (wet_ref,) + kit['train']
    checked, allocation = runner['grade'](live)
    plan = build_review_queues(checked, allocation.jobs, live, train, kit['state'],
                               kit['fit'], kit['calibration'], kit['policy'], 12)
    assert plan.trials['PAUSE-1'].state == '暂停'
    settled = settle_reviews(plan, {'PAUSE-1': plan.expected['PAUSE-1']})
    assert settled[0].state == '暂停' and settled[0].reason == 'WET_LOW_LIGHT'


def test_non_pause_without_interval_is_left_pending(review_runner):
    runner = review_runner
    sparse = prepare_verification(())  # 校准不足 -> 无可信区间
    plan, _, _, _ = build(review_runner, [('RV-1', '沿江支线', ('wet_pct', 'beads_g'))],
                          calibration=sparse)
    assert plan.trials['RV-1'].has_interval is False
    settled = {s.key: s for s in settle_reviews(plan, {'RV-1': plan.expected['RV-1']})}
    assert settled['RV-1'].state == '留待判' and settled['RV-1'].reason == 'NO_INTERVAL'


def test_mismatched_or_missing_reply_stays_pending(review_runner):
    plan, _, _, _ = build(review_runner, [('RV-1', '沿江支线', ('wet_pct', 'beads_g'))])
    bad = {t.key: {field: value + 5 for field, value in plan.expected[t.key].items()}
           for t in plan.targets}
    settled_bad = settle_reviews(plan, bad)
    assert all(s.state == '留待判' and s.reason == 'TRIAL_MISMATCH' for s in settled_bad)
    settled_none = settle_reviews(plan, {})
    assert all(s.state == '留待判' for s in settled_none)


def test_unknown_cohort_has_no_reference_and_stays_pending(review_runner):
    plan, _, _, _ = build(review_runner, [('UNK-1', '火星区', ('wet_pct', 'beads_g'))])
    assert plan.targets == ()
    assert [t.key for t in plan.unsupported] == ['UNK-1']
    settled = settle_reviews(plan, {})
    assert settled[0].state == '留待判' and settled[0].reason == 'NO_REFERENCE'


def test_checklist_is_order_independent(review_runner):
    specs = [('SH-A', '沿江支线', ('wet_pct', 'beads_g')),
             ('SH-B', '沿江支线', ('wet_pct', 'surface_c')),
             ('SH-C', '环城内线', ('retro_cd', 'age_days'))]
    plan_a, _, _, _ = build(review_runner, specs)
    plan_b, _, _, _ = build(review_runner, list(reversed(specs)))
    assert checklist_rows(plan_a) == checklist_rows(plan_b)
    assert plan_a.work_items == plan_b.work_items
    assert plan_a.targets == plan_b.targets


def test_tie_break_is_deterministic_lowest_key(review_runner):
    # 三张单各占两个不重叠的 (区,量项)，预算只够一张：取单号最小者，且占 2 工时。
    specs = [('TZ-C', '北联络线', ('traffic_k', 'age_days')),
             ('TZ-A', '沿江支线', ('wet_pct', 'beads_g')),
             ('TZ-B', '环城内线', ('retro_cd', 'surface_c'))]
    plan, _, _, _ = build(review_runner, specs, budget=2)
    assert [t.key for t in plan.targets] == ['TZ-A']
    assert plan.work_units == 2


def test_same_field_in_different_cohorts_keeps_distinct_sources(review_runner):
    # 两个区都补 wet_pct，但各自引用本区训练单，清单不得串区。
    specs = [('CR-A', '沿江支线', ('wet_pct', 'beads_g')),
             ('CR-B', '环城内线', ('wet_pct', 'surface_c'))]
    plan, _, _, _ = build(review_runner, specs)
    listed = checklist_rows(plan)
    by_ticket = {}
    for row in listed:
        by_ticket.setdefault(row['单号'], {})[row['量项键']] = row
    wet_a = by_ticket['CR-A']['wet_pct']
    wet_b = by_ticket['CR-B']['wet_pct']
    assert wet_a['来源训练单'] != wet_b['来源训练单']
    assert wet_a['作业区'] == '沿江支线' and wet_b['作业区'] == '环城内线'
    # 两区各自计一份 wet_pct 工时，不共用。
    assert plan.work_units == 4
    assert ('沿江支线', 'wet_pct') in plan.work_items
    assert ('环城内线', 'wet_pct') in plan.work_items


def test_invalid_budget_rejected(review_runner):
    specs = [('RV-1', '沿江支线', ('wet_pct', 'beads_g'))]
    with pytest.raises(ValueError, match='预算'):
        build(review_runner, specs, budget=-1)
    with pytest.raises(ValueError, match='预算'):
        build(review_runner, specs, budget=1.5)


def test_sample_pipeline_exposes_review_queue_and_reruns_identically():
    first = preview()
    second = preview()
    assert 'review_queue' in first
    assert first['review_queue'] == second['review_queue']
    # 样例里唯一的人工判读单（临时接管区）无缺测，故不签发补读清单。
    assert first['review_queue']['targets'] == []
    section = first['sections'][-1]
    assert section['key'] == 'review_queues'


def test_full_pipeline_order_invariance_with_review_tickets(review_runner):
    # 端到端：含人工判读缺测单的自备批次，换序重跑清单保持一致。
    runner = review_runner
    kit = runner['kit']
    doc = open_fixture()
    base = dict(doc['records'][0])
    crafted = []
    for key, cohort, missing_fields in (('RV-A', '沿江支线', ('wet_pct',)),
                                        ('RV-B', '环城内线', ('beads_g', 'surface_c'))):
        row = dict(base)
        row.update({'key': key, 'cohort': cohort, 'day': 90, 'received': 90,
                    'result_day': None, 'outcome': None, 'revision': 1})
        for field in missing_fields:
            row[field] = None
        crafted.append(row)
    records = doc['records'] + crafted
    run_a = execute(records, as_of=doc['as_of'])
    run_b = execute(list(reversed(records)), as_of=doc['as_of'])
    assert run_a['review_queue'] == run_b['review_queue']
    assert run_a['run_id'] == run_b['run_id']


def test_summary_and_settlement_rows_cover_all_outcomes(review_runner):
    plan, _, _, _ = build(review_runner, [('RV-1', '沿江支线', ('wet_pct', 'beads_g'))])
    summary = review_summary(plan)
    assert any(row['单量'] >= 1 for row in summary)
    matching = {t.key: dict(plan.expected[t.key]) for t in plan.targets}
    rows = settlement_rows(settle_reviews(plan, matching))
    assert rows and all(row['回填定性'] in ('候选', '观察', '暂停', '留待判') for row in rows)
