from unc_projection import training_refs,training_items
import pickle,json,pytest

def fixture(i,s):
 return dict(image_id=i,ref_id=i,ann_id=i,split=s,sentences=[dict(sent='red hat',sent_id=i)])
def test_projection():
 source=[fixture(1,'train'),fixture(2,'excluded'),fixture(3,'train')]
 selected=list(training_refs(pickle.dumps(source,protocol=0)))
 assert [r['image_id'] for r in selected]==[1,3] and selected[0]['sentences'][0]['sent']=='red hat'
def test_hidden_strings_are_opaque():
 source=[fixture(2,'excluded'),fixture(1,'train')]
 source[0]['sentences'][0]['sent']='garbage'
 raw=pickle.dumps(source,protocol=0).replace(b'Vgarbage\n',b'V\\uXX??\n')
 assert len(list(training_refs(raw)))==1
def test_missing_split():
 with pytest.raises(ValueError):
  list(training_refs(pickle.dumps([dict(image_id=1)],protocol=0)))
def test_refuse_nonprimitive():
 with pytest.raises(ValueError):
  list(training_refs(b'cos\nsystem\n.'))
def test_whitelisted_json():
 raw=b'{"annotations":[{"id":1,"unread":undefined},{"id":32,"mask":{"size":[3,2],"key":"}"},"box":[1,2,3]}]}'
 assert training_items(raw,'annotations',{32})[32]['box']==[1,2,3]
def test_no_missing_ids():
 with pytest.raises(ValueError):
  training_items(b'{"annotations":[{"id":1}]}','annotations',{5})

def test_compound_targets():
 s=fixture(2,'train')
 s["ann_id"]="2_38"
 assert list(training_refs(pickle.dumps([s],protocol=0)))[0]["ann_id"]=="2_38"
 assert set(training_items(b'{"annotations":[{"id":"1_3"},{"id":"2_38"}]}','annotations',{"2_38"}))=={"2_38"}

def test_split_collision_is_blocking():
 with pytest.raises(ValueError,match="split boundary"):
  list(training_refs(pickle.dumps([fixture(2,'train'),fixture(2,'excluded')],protocol=0)))

def test_exclusion_only_for_training_id_crossings():
 excluded=set()
 refs=[fixture(2,'train'),fixture(17,'other'),fixture(2,'excluded'),fixture(9,'train')]
 parsed=list(training_refs(pickle.dumps(refs,protocol=0),exclusion=excluded))
 assert excluded=={2}
 assert [r['image_id'] for r in parsed if r['image_id'] not in excluded]==[9]
