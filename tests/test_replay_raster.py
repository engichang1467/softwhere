import pytest
import torch

from textaware import refcoco_menu as menu
from textaware.refcoco import Frame
from textaware.replay_raster import check_render, check_tokens


@pytest.mark.parametrize("mode", menu.MODES)
def test_replacement_is_by_raster_identity(mode):
    frame = Frame(518, 350)
    pool = list(menu.valid_sites(frame))
    tail = [pool[i] for i in (1, 16, 44, 50)]
    core = [s for s in pool if s not in tail][:68]
    image = torch.zeros(1,3,518,518)
    preview = torch.ones(1,3,154,154)
    full = menu.payload_image(image,preview,tail,payload="R",interpolation=mode)
    mixed = menu.payload_image(image,preview,tail,payload="R4",interpolation=mode)
    assert check_render(frame,core,tail,image,full,mixed) == 784
    assert check_render(frame,core,tail,image,image,image) == 0
    bad = mixed.clone()
    bad[...,0,0] = 1.
    with pytest.raises(ValueError,match="unselected"):
        check_render(frame,core,tail,image,full,bad)
    for error in (mixed.transpose(2,3),menu.payload_image(image,preview,sorted(core+tail)[-4:],
                                                         payload="R4",interpolation=mode)):
        with pytest.raises(ValueError):
            check_render(frame,core,tail,image,full,error)
    for ids in ([0]+tail[1:], [core[0]]+tail[1:], tail[:3], [tail[1]]+tail[1:]):
        with pytest.raises(ValueError,match="raster"):
            check_render(frame,core,ids,image,full,mixed)


@pytest.mark.parametrize("field", ["prefix_sha256","core_sha256","additions_sha256"])
def test_pre_attention_witness(field):
    rows = {k:dict(prefix_sha256="fixed", core_sha256=x, additions_sha256=y)
            for k,x,y in [("H","h","h"),("R","r","r"),("R4","h","r")]}
    check_tokens(rows,"fixed")
    rows["R4"][field] = "tampered"
    with pytest.raises(ValueError):
        check_tokens(rows,"fixed")
