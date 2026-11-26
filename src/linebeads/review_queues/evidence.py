from .contracts import PENDING

FIELD_TITLES = {
    'retro_cd': '当前反光系数',
    'age_days': '涂覆后天数',
    'wet_pct': '潮湿面积',
    'traffic_k': '日车辆',
    'beads_g': '玻璃珠投放量',
    'surface_c': '路表温度',
}


def checklist_rows(plan):
    """补读清单：每张待补单、每个补读量项、试算定性与工时来源。"""
    # 同一量项在不同作业区可能来自不同训练单，按 (作业区, 量项) 定位读数。
    source = {(reading.cohort, reading.field): reading for reading in plan.readings}
    rows = []
    for target in plan.targets:
        trial = plan.trials[target.key]
        for field in target.missing:
            reading = source[(target.cohort, field)]
            rows.append({
                '单号': target.key,
                '作业区': target.cohort,
                '补读量项': FIELD_TITLES[field],
                '量项键': field,
                '试算读数': round(reading.value, 4),
                '来源训练单': reading.source_key,
                '试算估计': trial.estimate,
                '试算区间': '—' if trial.lower is None else f'{trial.lower:.2f}–{trial.upper:.2f}',
                '试算定性': trial.state,
                '原因码': trial.reason,
                '共用工时项': f'{target.cohort} · {FIELD_TITLES[field]}',
            })
    return rows


def work_share_rows(plan):
    """同区同一量项共用一份工时的台账。"""
    grouped = {}
    for row in checklist_rows(plan):
        grouped.setdefault(row['共用工时项'], []).append(row['单号'])
    return [{'共用工时项': item, '工时': 1, '覆盖补读单': '、'.join(sorted(set(keys)))}
            for item, keys in sorted(grouped.items())]


def settlement_rows(settlements):
    return [{'单号': item.key, '回填定性': item.state, '原因码': item.reason,
             '与试算相符': '是' if item.matched_trial else '否', '说明': item.note}
            for item in settlements]


def review_summary(plan):
    counts = {}
    for trial in plan.trials.values():
        counts[trial.state] = counts.get(trial.state, 0) + 1
    counts[PENDING] = counts.get(PENDING, 0) + len(plan.unsupported)
    return [{'处置': state, '单量': count} for state, count in sorted(counts.items())]
