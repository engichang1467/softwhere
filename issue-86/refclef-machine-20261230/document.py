from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from pathlib import Path
from collections import Counter
import json,sys
import pypdf, pypdfium2
from PIL import Image
folder=Path("public")
q=json.loads((folder/"counts.json").read_text())
images=sorted(folder.glob("*.png"))
assert len(images)==5
p=Counter(q["photo_passes"]);r=q["routing"]["route"];n=q["counts"]["luna_verify"];usd=q["settled_nano"]/1e9;k=q["finished"]
held=q["permanent_nano"]/1e9;lost=q["lost"];refused=sum(q["refusals"].values())
a=q["accepted"];pair=Counter(q["paired"]);agree=Counter(q["agreement"])
ratio=lambda x,y:f"{100*x/y:.2f}%" if y else "n/a"
repo="https://github.com/engichang1467/softwhere"
pr,commit=sys.argv[1:3]
base=folder/"refclef-machine-review.pdf"
C=canvas.Canvas(str(base),pagesize=(640,825),pageCompression=1)
C.setTitle("RefCLEF | What the machine review established")
C.setAuthor("SoftWhere research team")
ink="#122F43";teal="#007B73";blue="#3565BD";rust="#AA4720";gray="#4A6275";light="#E5ECEF"
def txt(x,y,t,size=11,b=False,col=ink,limit=575,link=None):
    face="Helvetica-Bold" if b else "Helvetica"
    w=C.stringWidth(t,face,size)
    assert w<=limit and x+w<=621 and y>17,(t,w,x,y)
    C.setFillColor(HexColor(col));C.setFont(face,size);C.drawString(x,y,t)
    if link:C.linkURL(link,(x,y-2,x+w,y+size+1),relative=0,thickness=0)
def para(y,t,sz=11,x=36,width=559):
    for line in simpleSplit(t,"Helvetica",sz,width):
        txt(x,y,line,sz,False,ink,width+2)
        y-=sz*1.46
    return y-11
def page(i):
    C.setFillColor(HexColor(teal));C.rect(0,817,640,8,stroke=0,fill=1)
    txt(36,789,"SOFTWHERE    /    TEXTAWARE     +     REFCLEF",10,True,teal)
    txt(535,789,f"0{i}   /   07",10,True,gray)
    C.setStrokeColor(HexColor(light));C.line(36,51,604,51)
    txt(36,30,"Issue #86",9,True,blue,link=repo+"/issues/86")
    txt(108,30,"Protocol",9,True,blue,link=repo+"/issues/86#issuecomment-8223492724")
    txt(181,30,"Data decision",9,True,blue,link=repo+"/issues/73#issuecomment-8223473180")
    txt(281,30,"PR #"+pr,9,True,blue,link=repo+"/pull/"+pr)
    txt(365,30,"Code "+commit[:10],9,True,blue,link=repo+"/commit/"+commit)
    txt(499,30,"Machine review",9,True,gray)
def note(y,t):
    txt(36,y,t,13,True,teal)
    return y-22
def subtable(y,headers,rows,widths):
    for j,row in enumerate([headers]+rows):
        x=36
        if j%2==0:
            C.setFillColor(HexColor("#EDF3F6"));C.rect(36,y-8,sum(widths),24,stroke=0,fill=1)
        for z,w in zip(row,widths,strict=True):
            txt(x+6,y,str(z),10,j==0,teal if j==0 else ink,w-10);x+=w
        y-=24
    return y-12
page(1)
txt(36,730,"What the RefCLEF review established",28,True)
txt(36,694,"Reserved development queue    /    30 December 2026",16,False,gray)
for j,(u,v) in enumerate([("PHOTO PAIRS",f"{n//2:,}"),("EXPRESSIONS",f"{n:,}"),("API USAGE",f"${usd:,.2f}")]):
    txt(36+j*189,635,u,10,True,teal);txt(36+j*189,599,v,24,True)
y=para(550,f"Both expressions met the machine rule on {p['2']:,} of 3,888 photographs ({ratio(p['2'],3888)}). One expression met it on {p['1']:,} photos. Neither met it on {p['0']:,}. {n-a:,} expressions stayed withheld.",14)
y=note(y-6,"The current queue cannot fill the planned studies")
y=para(y,f"Issues #80 and #76 need 3,200 and 256 different primary photos. Even if all {p['2']:,} qualifying photos were usable, including reserves, the combined shortfall would be at least {3456-p['2']:,}. No panel has been released.")
y=note(y-6,"What counted")
y=para(y,"A blind click must fall on the assigned object mask. After disclosure the same model must accept its assigned reference. An earlier abstention cannot turn into a pass. When the second model is required, both must qualify. Both descriptions must qualify for a photograph to count.")
y=note(y-8,"What the result can establish")
y=para(y,"The review measures the output of a fixed procedure. It cannot measure human agreement or semantic accuracy without independent reference judgments. It does not test whether a reader uses high-resolution information. Every original pair and reserve remains in place.")
y=note(y-8,"How to read this report")
y=para(y,"Pages 2-6 show coverage, routing, blind placement versus marked verification, exceptions and usage. Page 7 reconciles every stage and records the research holds. The footer links to the decision, implementation and reproducibility record.")
assert y>57
C.showPage()
details=[
[("Coverage and independence",f"The sealed set includes 3,200 + 400 reserved for Issue #80 and a disjoint 256 + 32 reserved for Issue #76. The models saw neither assignment nor reserve rank. The other 8,780 eligible photographs were outside this job."),
 ("Native geometry","The operator verified compressed and decoded image identities, dimensions, half-open boxes and full masks. Three EXIF axis swaps were deliberately ignored to preserve stored coordinates. Two different clicks can both be valid."),
 ("How to use the count","This is descriptive accounting over the entire mixed roster. Meeting both expression rules is necessary for machine qualification. No replacements, treatment assignments or release decisions were made.")],
[("Why recheck", "Non-unique Locate, Describe confidence below 0.80 or a top-two margin below 0.25 trigger a blind recheck. If two unique points lie within 3% of the diagonal, both descriptions are routed."),
 ("Recheck outcomes",f"Only Luna qualified on {pair['pass/hold']:,} routed descriptions. Only Astra qualified on {pair['hold/pass']:,}. Both were withheld on {pair['hold/hold']:,}. All three groups stayed withheld. Neither model saw its peer."),
 ("Selection bias",f"On this selected subset the models agreed on Locate category for {ratio(agree['locate'],r)} and on Verify category for {ratio(agree['verify'],r)}. Neither figure estimates agreement for the unrouted population. A common error could survive both checks.")],
[("How to read the rows","Target means inside the complete assigned mask. Companion means inside the other target. Neither is outside both masks. No point covers the non-unique categories. Unclear denotes an unidentifiable target."),
 ("Why the marked check cannot rescue a miss","Verification can be influenced by the visible reference. The original blind judgment stays frozen even if the model accepts the box. This paired description of outputs does not isolate the causal effect of showing a box."),
 ("Ambiguity and ties","A wording-category disagreement is a diagnostic only. A confirmed probability tie remains unresolved. A refusal remains a separate exception with no model verdict. No adjudication was substituted for a missing answer.")],
[("Group definitions","Fine detail includes color, texture and similar visual attributes. A statement about size alone is insufficient. Location includes position or spatial relations. Both includes both types of cue. The groups use Luna's blind Describe output."),
 ("Geometry and dependence","Target area is the foreground pixel count divided by native image area. The horizontal groups use 1% and 10% cutoffs for description only. Small regions offer less room for a click. Two targets in a photograph share the same scene."),
 ("Limits on comparisons","These are complete counts on the reviewed set. Target size, language and scene complexity can covary. No subgroup hypothesis test or extrapolation to the unseen pool is implied.")],
[("Budget control",f"Maximum cumulative exposure including open holds was ${q['peak_nano']/1e9:.4f} under one $200 cap. The historical reference was $45.67 for 3,772 rechecks. The observed recheck count was {r:,}. The eight canary photos were counted once."),
 ("Accounting","The operator reserves before a paid call. Independent readback checks every amount in integer nanodollars. Decisions bills input. Responses output includes reasoning. Incomplete cache breakdowns are estimated conservatively. The graph samples usage over the full run."),
 ("Scope","These are usage estimates. Separate input counting, cloud infrastructure, taxes and credits are outside these totals. No new TPU job, human ballot, replay or training step was needed.")]]
for j,path in enumerate(images):
    page(j+2)
    C.drawImage(str(path),13,402,width=614,height=368.4,preserveAspectRatio=True)
    y=365
    for heading,body in details[j]:
        y=note(y,heading);y=para(y,body,11)-8
    assert y>55,(j,y)
    C.showPage()
page(7);txt(36,734,"Receipt audit and next decision",24,True)
rows=[]
for role in ("luna","astra"):
    for step in ("describe","locate","verify"):
        u=role+"_"+step
        rows.append([role.title(),step.title(),f"{q['counts'].get(u,0):,}",f"{q['inputs'].get(u,0):,}",f"{q['outputs'].get(u,0):,}",f"${q['costs'].get(u,0)/1e9:.5f}"])
y=subtable(682,["Model","Stage","Slots","Input tokens","Output tokens","Estimate"],rows,[74,87,82,107,115,102])
y=note(y,"Lock and recovery")
y=para(y,f"The lock preceded all {n+r:,} marked slots. {k+lost:,} dispatches produced {k-refused:,} usage receipts. Transport losses ({lost}) had one documented replacement each. Verify refusals ({refused}) stayed withheld without retry. The ledger retains ${held:.6f} in addition to settled usage. Token totals exclude unknowns.")
y=note(y,"Scientific decision")
y=para(y,"Keep the human process separate and retain the scientific hold. Before Issue #80, decide whether independent evidence and a prospective panel-release rule support the original paired experiment. Issue #76 requires its own release and a real #80 pass. Do not train selectors until both gates pass.")
y=note(y,"Linked evidence")
for title,url in [("Issue #73   /   Reservation and independence",repo+"/issues/73#issuecomment-8112777230"),("Issue #86   /   Earlier calibration on a different population",repo+"/issues/86#issuecomment-8183354538"),("PR #87   /   Tutorial and contract",repo+"/pull/87"),("PR #90   /   Offline mock",repo+"/pull/90"),("Method and offline tests",repo+"/blob/"+commit+"/docs/refclef-machine-review.md"),("Issue #86   /   Prospective lost-response amendment",repo+"/issues/86#issuecomment-8224683877"),("Issue #86   /   Verify refusal policy",repo+"/issues/86#issuecomment-8226154198"),("OpenAI standard rates","https://developers.openai.com/api/docs/pricing")]:
    txt(36,y,title,10,True,blue,link=url);y-=17
assert y>54
C.showPage();C.save()
doc=pypdf.PdfReader(base)
assert len(doc.pages)==7 and all(x.extract_text().strip() for x in doc.pages)
check=pypdfium2.PdfDocument(str(base))
sheet=Image.new("RGB",(4*330,2*423),"#CDDAE0")
for i in range(len(check)):
    im=check[i].render(scale=.5).to_pil()
    sheet.paste(im,(i%4*330+4,i//4*423+4))
sheet.save("pages.png")
print("Verified PDF pages",len(check),"links",sum(len(u.get('/Annots',[])) for u in doc.pages))
