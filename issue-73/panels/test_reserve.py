import hashlib
import pytest
from reserve import allocate, donors, valid_sites, separate, normalized, pairs


def test_normalize():
    assert normalized("  THe  Café! ") == normalized("CAFE\u0301")
    assert normalized("red left") != normalized("red right")
    assert normalized("the man's hat") == normalized("man's HAT.")
    assert normalized("a red car") == "red car"
    assert normalized("not red") != normalized("red")
    assert normalized("2 cars") != normalized("3 cars")


def record(i,box,desc):
    return dict(sentences=desc,bbox=box,width=100,height=100,ann_id=str(i),
                sent_ids=[i*8+j for j in range(len(desc))])
def screen(rows,mask=None):
    return pairs(rows,'g',mask or (lambda r:tuple(r['bbox'])))


def test_pair_eligibility_is_local_and_order_invariant():
    a=record(1,[0,0,10,10],["a red boat","red boat"])
    b=record(2,[10,0,12,12],["Blue boat"])
    c=record(3,[3,2,13,10],["THE BLUE boat!"])
    assert screen([a,b])==screen([b,a])
    assert screen([a,b,c]) is None
    assert screen([a,b],lambda r:(0,0,10,10)) is None
    assert screen([a,record(4,[55,41,4,10],["that one"])]) is None
    assert screen([a,record(4,[55,41,4,10],["?"])]) is None


def test_support():
    assert valid_sites(518,518)==1369
    assert valid_sites(1,518)==0
    assert separate([0,0,10,10],[10,0,20,10])
    assert not separate([0,0,10,10],[9,0,20,10])


def pool(n):
    return [dict(image_id=i,sha256=str(i),group_id=hashlib.sha256(str(i).encode()).hexdigest(),
                 size=[60+i%4,40+i%3]) for i in range(n)]


def test_allocation():
    data=pool(4200)
    panels,rest=allocate(data)
    assert allocate(data[::-1])==(panels,rest)
    assert list(map(len,panels.values()))==[3200,256,400,32]
    assert sum(len(v) for v in panels.values()) + len(rest)==len(data)
    assert len({p["group_id"] for rows in list(panels.values())+[rest] for p in rows})==len(data)
    d=donors(panels['80'])
    assert len(d)==3200 and all(i!=j and d[j]==i for i,j in enumerate(d))


@pytest.mark.parametrize("field",["group_id","image_id","sha256"])
def test_duplicate_prevents_allocation(field):
    rows=pool(8)
    rows[-1][field]=rows[0][field]
    with pytest.raises(ValueError):allocate(rows,4,4,0,0)


def test_insufficient():
    with pytest.raises(ValueError):allocate(pool(3455))
    with pytest.raises(ValueError):donors(pool(3))
    panels,rest=allocate(pool(3456))
    assert list(map(len,panels.values()))==[3200,256] and not rest

def test_cross_directory_quarantine():
    from types import SimpleNamespace as NS
    from check_directory_overlap import screen
    from index_train_photos import Fail
    meta={10:("photos/10.jpg",20,20),11:("photos/11.jpg",20,20)}
    entries=[NS(filename=name,file_size=sz,CRC=crc) for name,sz,crc in [
        ("source/photos/10.jpg",255,44),("source/photos/11.jpg",256,44),
        ("outside/100.jpg",255,44),("outside/unknown.png",256,44)]]
    # Match non-JPEG names too. Require both byte length and CRC.
    assert screen(meta,entries)==[10,11]
    entries[3].file_size=257
    assert screen(meta,entries)==[10]
    entries[2].CRC=42
    assert screen(meta,entries)==[]
    with pytest.raises(Fail): screen(meta,entries[1:])


def test_zip_no_gaps():
    from types import SimpleNamespace as NS
    from stage_training import requests_for
    from index_train_photos import Fail
    selected={10:("a/10.jpg",1,1),11:("a/11.jpg",1,1)}
    def ent(i):
        return NS(filename=f"src/a/{i}.jpg",file_size=1,header_offset=100*i,next_offset=100*i+100,
                  flag_bits=0,compress_type=8)
    assert len(requests_for([ent(10),ent(11)],selected))==1
    with pytest.raises(Fail): requests_for([ent(11),ent(11)],selected)
    r=ent(10)
    r.next_offset-=5
    assert len(requests_for([r,ent(11)],selected))==2
