"""Synthetic JPEGs and target boxes only."""
from pathlib import Path

from PIL import Image
import pytest

from donor_geometry import Frame, sites, support, sidecar, sha, compute


def sample(tmp_path, i, size=(518, 518), orientation=1):
    name=f"{i}.jpg"
    meta=Image.Exif()
    meta[274]=orientation
    Image.new('RGB', size, (i,0,0)).save(tmp_path/name, exif=meta)
    refs=[dict(ann_id=j, sent_id=j, text=f"example {j}", box=box) for j,box in
          enumerate([[0,0,14,14],[size[0]-14,size[1]-14,*size]])]
    return dict(image_id=i, size=list(size), image=name, expressions=refs, group_id=str(i),
                sha256=sha((tmp_path/name).read_bytes()))


def test_grid_boundaries():
    assert len(sites(518,518))==1369
    assert support(Frame(518,518),[0,0,14,14]) == ({0},{0})
    assert support(Frame(518,518),[14,14,28,28]) == ({38},{38})
    assert support(Frame(518,518),[6,6,7,7]) == ({0},set())
    assert support(Frame(518,518),[7,7,8,8]) == ({0},{0})
    assert support(Frame(518,518),[13,13,15,15]) == ({0,1,37,38},set())


def test_paired_control(tmp_path):
    photos=[sample(tmp_path,1), sample(tmp_path,2,orientation=6)]
    side,stats=sidecar(photos,tmp_path,[1,0])
    assert stats['groups']==1 and stats['exif_axis_swap']==1
    assert stats['different_letterbox']==stats['targets_losing_any_site']==0
    assert stats['targets_below_four']==4
    assert side['donors']==[1,0]
    with pytest.raises(ValueError):
        sidecar(photos,tmp_path,[0,1])


def test_shape_changes_preserve_members(tmp_path):
    photos=[sample(tmp_path,1),sample(tmp_path,2,(518,252))]
    side,stats=sidecar(photos,tmp_path)
    assert stats['different_letterbox']==stats['different_site_support']==1
    assert stats['targets_losing_any_site']==stats['targets_losing_all_sites']==2
    assert side['shape_mismatches']==side['support_mismatches']==[[0,1]]
    assert side['donors']==[1,0]


def test_identity_checks(tmp_path):
    photos=[sample(tmp_path,1),sample(tmp_path,2)]
    photos[0]['sha256']='0'*64
    with pytest.raises(ValueError):
        sidecar(photos,tmp_path)
    (tmp_path/'aggregate.json').write_text('{}')
    with pytest.raises(ValueError):
        compute(tmp_path,tmp_path)


def test_awkward_aspect(tmp_path):
    photos=[sample(tmp_path,1,(518,24)),sample(tmp_path,2,(24,518))]
    with pytest.raises(ValueError):
        sidecar(photos,tmp_path)
