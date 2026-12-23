from copy import deepcopy

import pytest

from tools import credit_figures as charts


def test_require_complete_registered_release(tmp_path):
    invalid = dict(commit="43f6bad", draws=20_000, study={"42": {}})
    with pytest.raises(ValueError):
        charts.render(invalid, tmp_path / "invalid")
    assert not list(tmp_path.iterdir())


def test_export_each_seed_and_contrast_without_pooling(tmp_path):
    delta = dict(a=1., b=2., delta=-1., low=-2., high=1., adj_low=-3., adj_high=2.)
    p = dict(score={k: dict.fromkeys(charts.METRICS, 0.) for k in charts.ALL},
             contrasts={"replay-exchange": {k: delta for k in charts.METRICS}})
    d = {"42": p, "43": deepcopy(p)}
    d["43"]["contrasts"]["replay-exchange"]["miou"]["delta"] = 1.
    for page in (charts.outcome, charts.gates):
        fig = page(d)
        fig.savefig(tmp_path/(page.__name__+".png"))
        if page == charts.gates:
            values = [v.get_offsets()[0, 0] for v in fig.axes[0].collections
                      if isinstance(v, charts.mpl.collections.PathCollection)]
            assert values == [-1., 1.]
        charts.plt.close(fig)
    assert len(list(tmp_path.glob("*.png"))) == 2
