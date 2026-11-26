from dataclasses import dataclass

# 非暂停且缺少可信区间时，不能在候选/观察之间定性，留待判。
PENDING = '留待判'


@dataclass(frozen=True, slots=True)
class ReviewTarget:
    """一张进入人工判读、需要靠补读才能定案的当班单。"""

    key: str
    cohort: str
    missing: tuple[str, ...]
    state: str
    reason: str
    cost: int


@dataclass(frozen=True, slots=True)
class TrialReading:
    """同区成熟训练单为某个缺项提供的试算读数。"""

    cohort: str
    field: str
    source_key: str
    value: float


@dataclass(frozen=True, slots=True)
class TrialAssessment:
    """沿用冻结特征、模型和本班校准得到的试算判定。"""

    estimate: float
    lower: float | None
    upper: float | None
    state: str
    reason: str
    has_interval: bool


@dataclass(frozen=True, slots=True)
class ReviewPlan:
    """预算约束下选出的补读清单。"""

    targets: tuple[ReviewTarget, ...]
    readings: tuple[TrialReading, ...]
    trials: dict[str, TrialAssessment]
    work_items: tuple[tuple[str, str], ...]
    work_units: int
    budget: int
    balance: int
    deferred: tuple[ReviewTarget, ...]
    unsupported: tuple[ReviewTarget, ...]
    expected: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class ReviewSettlement:
    """补读回报回填后的逐单定性。"""

    key: str
    state: str
    reason: str
    matched_trial: bool
    note: str
