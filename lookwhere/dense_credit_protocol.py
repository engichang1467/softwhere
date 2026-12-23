"""Frozen definitions shared by the training CLI and public evidence readers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    series: str
    document: str
    flag: str
    arms: tuple[str, ...]

    @property
    def cells(self):
        return ("smoke", "targets", *self.arms)

    def period(self, arm):
        if arm not in self.cells:
            raise ValueError("Arm does not belong to the selected credit study")
        if arm in ("smoke", "targets", "control"):
            return 0
        return 1 if self.series in ("pr56", "pr57") or arm.endswith("1") else 8


FROZEN = Protocol("pr54", "replay-credit", "",
                  ("control", "exchange", "replay", "exchange1", "replay1"))
LIVE = Protocol("pr55", "live-replay", "--live-study",
                ("control", "exchange", "replay", "live_exchange", "live_replay"))
WEIGHT = Protocol("pr56", "credit-weight", "--weight-study",
                  ("control", "exchange1", "replay1", "uniform_exchange", "uniform_replay",
                   "flip_exchange", "flip_replay"))
RETENTION = Protocol("pr57", "component-retention", "--retention-study",
                     ("control", "metric", "protect", "combined", "shuffled"))
STUDIES = (FROZEN, LIVE, WEIGHT, RETENTION)
ALL_CELLS = tuple(sorted({arm for study in STUDIES for arm in study.cells}))


def protocol(live=False, weight=False, retention=False):
    if sum(bool(x) for x in (live, weight, retention)) > 1:
        raise ValueError("Credit studies are mutually exclusive")
    if retention:
        return RETENTION
    return WEIGHT if weight else LIVE if live else FROZEN


def select_study(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(LIVE.flag, action="store_true", help="Use matched PR55 live and frozen decisions.")
    group.add_argument(RETENTION.flag, action="store_true", help="Use PR57 IoU and retention arms.")
    group.add_argument(WEIGHT.flag, action="store_true", help="Use the PR56 matched-weight arms.")
