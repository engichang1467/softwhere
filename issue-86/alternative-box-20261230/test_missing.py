"""Regression for the partial-evidence assertion in the registered descriptive analysis."""
from independent import strict as observed_strict
from itertools import product
from rules import side

def run():
    boxes=[[0,1,4,5],[5,1,9,5]]
    choices=[None,'accept','mismatch','unresolved','invalid','multiple','unidentifiable']
    cases=0
    for votes in product(choices,repeat=2):
        for p in [None,(0,1),(3,4),(4,1),(5,1),(8,4),(9,1),(1,6)]:
            confirm=tuple(u=='accept' for u in votes)
            reference=observed_strict(boxes,10,7,confirm,p)
            assert reference==side(boxes,10,7,confirm,p)[0]
            assert not any(ok and raw is None for ok,raw in zip(reference,votes))
            cases+=1
    assert cases==392
    print('Observed-acceptance masks passed',cases,'geometry and verdict combinations.')
if __name__=='__main__':run()

