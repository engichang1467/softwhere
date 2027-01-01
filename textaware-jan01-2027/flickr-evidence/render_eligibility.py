"""Render the two audit figures from the aggregate JSON. No protected fields."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parent
d=json.loads((root/"qualification.json").read_text())
ink="#142C41"; muted="#496072"; green="#007A71"; blue="#1C5AA0"; red="#B3472E"
mpl.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"font.size":11})
def page(number,title,sub):
    f=plt.figure(figsize=(12,7.5),facecolor="#FBFCFD")
    f.text(.057,.932,f"SOFTWHERE     /     TEXTAWARE      +      DATA ELIGIBILITY      /      PR 139                                      {number}   /   03",size=10.5,color=green,weight="bold")
    f.text(.055,.845,title,size=21,weight="bold")
    f.text(.057,.789,sub,size=11.3,color=muted)
    return f
def save(f,file,footer):
    f.add_artist(plt.Line2D([.056,.944],[.11,.11],transform=f.transFigure,lw=1,color="#CED9DF"))
    f.text(.057,.058,footer,size=9.7,color=muted)
    f.savefig(root/file,dpi=150)
    plt.close(f)
f=page("01","Alternate wording preserves more candidate blocks",
       "Two lexical words and four intersecting sites per target. Each block uses two photos with identical layout.")
for i,(label,k) in enumerate([("Exact wording","fixed"),("Same objects, alternate wording","same_entities"),("Any eligible pair","any_pair")]):
    y=.644-.167*i
    if i==1:
        f.add_artist(Rectangle((.046,y-.096),.909,.158,transform=f.transFigure,facecolor="#E6F5F1",zorder=-2))
    f.text(.06,y,label,size=12.1,weight="bold",color=green if i==1 else ink)
    f.text(.06,y-.042,("Sensitivity","Primary planning rule","Different target population")[i],size=10.5,color=muted)
    for j,z in enumerate([0,10,20]):
        k2="four_sites_"+str(z)
        a=d['baseline'][k2][k]; b=d['conservative'][k2][k]; x=.415+.185*j
        if not i:f.text(x,.723,f"{z}% reserved*",size=11,weight="bold",color=muted)
        f.text(x,y,f"{a['blocks']:,}  →  {b['blocks']:,}",size=13.6,weight="bold",color=green if i==1 else ink)
        cut=b["test"]["minimum_successes"]
        f.text(x,y-.045,"Pass infeasible" if cut is None else f"Pass at {cut}/200",size=10.3,color=red if cut is None else muted)
f.text(.06,.176,"Counts before → after conservative exclusion. A perfect pilot still requires at least 1,955 candidate blocks.",size=11,weight="bold")
save(f,"supply.png","* Simulated reservation prefixes. The same 200 pilot blocks would retire permanently. No photographs have been enrolled.")
m=d['mask_support']
f=page("02","The mapped masks fall short of the required supply",
       "Google's duplicate mappings intersected with 29,783 Flickr30k training IDs and the Open Images training mask index.")
pairs=[("Training photos linked by ID",m["mapped_train_ids"]),("At least one mask record",m["train_with_any_mask"]),("Two on the same image",m["train_with_two_masks"])]
for i,(name,n) in enumerate(pairs):
    y=.667-.11*i
    f.text(.06,y,name,size=12,weight="bold",va="center")
    f.add_artist(Rectangle((.371,y-.023),.414*n/pairs[0][1],.046,facecolor=(blue,green,green)[i],transform=f.transFigure))
    f.text(.89,y,f"{n:,}",size=15,weight="bold",ha="right",va="center")
f.add_artist(Rectangle((.055,.162),.89,.191,facecolor="#EEF2F7",transform=f.transFigure,zorder=-1))
f.text(.075,.263,f"≤ {m['optimistic_blocks']} / 1,728 blocks",color=red,size=21,weight="bold")
f.text(.075,.204,"Optimistic coverage before layout checks",size=10.7,color=muted)
f.text(.49,.272,"Zero independently cleared blocks",size=13,weight="bold")
f.text(.49,.205,"A filename cannot establish a target match.\nThe conservative frame excludes all mapped photos.",size=10.5,linespacing=1.4)
save(f,"masks.png","No masks or photos were opened. This ceiling applies only to the published mapping and indexed training annotations.")

