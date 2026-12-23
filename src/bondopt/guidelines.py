# Reads investment guidelines from YAML and turns them into limits.

import difflib
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, model_validator

from .limits import Eligibility, ExposureLimit, GroupLimit, PositionLimit
from .liability import LiabilitySchedule
from .trading import TradingRules


class GuidelineError(ValueError):
    pass


def _weight(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("write a weight such as 5%")
    if isinstance(value, str):
        text = value.strip()
        try:
            number = float(text.removesuffix("%"))
        except ValueError:
            raise ValueError(f"'{value}' is not a weight: write one such as 5%") from None
        value = number / 100 if text.endswith("%") else number
    if not 0 <= value <= 1:
        raise ValueError(f"{value:g} is outside 0% to 100%: write 5% or 0.05")
    return float(value)


Weight = Annotated[float, BeforeValidator(_weight)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MinMax(_Section):
    min: Weight | None = None
    max: Weight | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.min is None and self.max is None:
            raise ValueError("give a min, a max or both")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min {self.min:.4g} is above max {self.max:.4g}")
        return self


class GroupRules(_Section):
    each_max: Weight | None = None
    band: Weight | None = None
    groups: dict[str, MinMax] = {}


class DurationRules(_Section):
    band: float = Field(ge=0)


class PositionRules(_Section):
    max: Weight


class EligibilityRules(_Section):
    min_amount_musd: float = Field(ge=0)


class TradingSection(_Section):
    lot_musd: float | None = Field(default=None, gt=0)
    min_position_musd: float | None = Field(default=None, gt=0)
    max_issue_share: Weight | None = None
    min_cash: Weight | None = None
    max_cash: Weight | None = None
    cost_aversion: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check(self):
        self.to_rules()
        return self

    def to_rules(self):
        return TradingRules(**self.model_dump(exclude_none=True))


class LiabilityPayment(_Section):
    year: float = Field(gt=0, le=50)
    amount_musd: float = Field(gt=0)


class LiabilitySection(_Section):
    key_rate_band: float = Field(default=0.1, gt=0)
    payments: list[LiabilityPayment] = Field(min_length=1)

    def to_schedule(self):
        return LiabilitySchedule(
            tuple(p.year for p in self.payments), tuple(p.amount_musd for p in self.payments))


class Guidelines(_Section):
    name: str
    duration: DurationRules | None = None
    position: PositionRules | None = None
    issuer: GroupRules | None = None
    sector: GroupRules | None = None
    state: GroupRules | None = None
    rating: GroupRules | None = None
    eligibility: EligibilityRules | None = None
    trading: TradingSection = TradingSection()
    liabilities: LiabilitySection | None = None

    @model_validator(mode="after")
    def _one_goal(self):
        if self.liabilities and (self.duration or any(
            rules and rules.band is not None for rules in (self.issuer, self.sector, self.state, self.rating)
        )):
            raise ValueError("bands compare with a benchmark, so they cannot be used with liabilities")
        return self

    def to_limits(self, df):
        limits = []
        if self.duration:
            limits.append(ExposureLimit("duration", -self.duration.band, self.duration.band, relative=True))
        if self.position:
            limits.append(PositionLimit(self.position.max))
        if self.eligibility:
            limits.append(Eligibility("amount_musd", self.eligibility.min_amount_musd))
        for column in ("issuer", "sector", "state", "rating"):
            rules = getattr(self, column)
            if rules is None:
                continue
            if rules.band is not None:
                limits.append(GroupLimit(column, low=-rules.band, high=rules.band, relative=True))
            if rules.each_max is not None:
                limits.append(GroupLimit(column, high=rules.each_max))
            known = sorted(df[column].unique())
            for group, rule in rules.groups.items():
                if group not in known:
                    close = difflib.get_close_matches(group, known, n=1)
                    hint = f" Did you mean '{close[0]}'?" if close else ""
                    raise GuidelineError(f"{column} > groups > {group}: no bonds have this {column}.{hint}")
                low = {} if rule.min is None else {"low": rule.min}
                high = {} if rule.max is None else {"high": rule.max}
                limits.append(GroupLimit(column, group, **low, **high))
        return limits


def load_guidelines(path):
    path = Path(path)
    try:
        return parse_guidelines(path.read_text(encoding="utf-8"))
    except GuidelineError as error:
        raise GuidelineError(f"{path.name}: {error}") from None


def parse_guidelines(text):
    try:
        data = yaml.load(text, Loader=_StrictLoader)
    except yaml.YAMLError as error:
        raise GuidelineError(f"not valid YAML: {error}") from None
    if not isinstance(data, dict):
        raise GuidelineError("expected sections such as 'duration:' and 'sector:'")
    try:
        return Guidelines.model_validate(data)
    except ValidationError as error:
        raise GuidelineError("; ".join(_explain(e) for e in error.errors())) from None


def _explain(error):
    where = " > ".join(str(part) for part in error["loc"])
    if error["type"] == "extra_forbidden":
        return f"{where}: unknown setting"
    message = error["msg"].removeprefix("Value error, ")
    return f"{where}: {message}" if where else message


class _StrictLoader(yaml.SafeLoader):
    pass


def _no_duplicates(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"'{key}' appears twice", key_node.start_mark)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


def _construct_mapping(loader, node):
    data = {}
    yield data
    data.update(_no_duplicates(loader, node))


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
