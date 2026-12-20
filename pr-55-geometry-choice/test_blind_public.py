"""Synthetic tests of summary minimization, arithmetic and report integrity."""
import csv
import json

import pytest

from test_blind_figures import _data
from blind_public import RULES, reduce_for_publication, restore_display
import blind_render


def sample():
    data = _data()
    data["agreement"] = dict(zip(RULES, (60,230,457), strict=True))
    for seed in data["study"].values():
        for arm in seed["rules"].values():
            arm["incomplete_support_draws"] = 31
    return data


def test_minimization_and_precision(tmp_path):
    data = sample()
    data["raw"] = "PRIVATE"
    for cell in data["study"].values():
        cell["decisions_sha256"] = "PRIVATE"
        cell["refs"]["control"]["extra"] = "PRIVATE"
        cell["rules"]["spread"]["extra"] = "PRIVATE"
    reduced = reduce_for_publication(data)
    text = json.dumps(reduced)
    assert "PRIVATE" not in text and "sha256" not in text
    view = restore_display(json.loads(text))
    for seed in ("42","43"):
        for rule in RULES:
            inp = data["study"][seed]["rules"][rule]
            out = view["study"][seed]["rules"][rule]
            for field in ("covered","crowded","neutral_crowded","neutral_miou","delta_miou"):
                assert abs(inp[field]-out[field]) < 1.01e-6
    blind_render.export(view, tmp_path)
    for stem, n in (("choices",6),("references",16),("contrasts",12)):
        path = tmp_path/(stem+".csv")
        assert "PRIVATE" not in path.read_text()
        with path.open() as f:
            assert len(list(csv.DictReader(f))) == n


@pytest.mark.parametrize("key,value", [("covered",True),("miou","string"),("delta_miou",1e9),
                         ("incomplete_support_draws",20001),("ties",2020),("counts",[2019]),
                         ("adj_miou",[2,1]), ("ci_crowded",[0,float("nan")]),
                         ("range_crowded",[80,90]), ("counts",[2019,1,0,0,0])])
def test_reject(key,value):
    data = sample()
    data["study"]["42"]["rules"]["medoid"][key] = value
    with pytest.raises(ValueError):
        restore_display(data)


def test_unpinned_input(tmp_path, monkeypatch):
    path, folder = tmp_path/"input", tmp_path/"out"
    path.write_text(json.dumps(reduce_for_publication(sample())))
    monkeypatch.setattr("sys.argv",["render",str(path),str(folder)])
    with pytest.raises(ValueError,match="Original aggregate"):
        blind_render.main()
    assert not folder.exists()
