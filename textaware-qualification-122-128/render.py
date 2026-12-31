"""Reproduce the eight-page field report from sibling JSON. No private inputs."""
import json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parent
url = "https://github.com/engichang1467/softwhere/"
pdf = ROOT / "SoftWhere-TextAware-evidence.pdf"
w,h = 960,610
c = Canvas(str(pdf),pagesize=(w,h),invariant=1)
c.setTitle("SoftWhere TextAware | Reader and dataset qualification")
c.setAuthor("SoftWhere research")
ink,muted,teal,blue,orange,red,soft,ice,white = (
    "#102C45","#49657B","#08776E","#315F9F","#AB521F","#9E353D","#EAF0F6","#D9EEE9","#FFFFFF")


def load(n,name):
    return json.loads((ROOT/f"pr-{n}"/(name+".json")).read_text())


def text(x,y,s,size=15,color=ink,bold=False,limit=900,align=False):
    face="Helvetica-Bold" if bold else "Helvetica"
    s=str(s)
    width=stringWidth(s,face,size)
    assert width<=limit and (x-width if align else x)>=0 and (x if align else x+width)<=w, (s,width,limit)
    c.setFont(face,size)
    c.setFillColor(HexColor(color))
    (c.drawRightString if align else c.drawString)(x,h-y,s)


def rect(x,y,width,height,color):
    c.setFillColor(HexColor(color))
    c.rect(x,h-y-height,width,height,fill=1,stroke=0)


def link(x,y,label,to):
    text(x,y,label,12,blue,True)
    c.linkURL(url+to,(x,h-y-4,x+stringWidth(label,"Helvetica-Bold",12),h-y+13),relative=0)


def start(n,title,context,tag):
    rect(0,0,w,6,teal)
    text(42,39,"SOFTWHERE    /    TEXTAWARE      +      " + tag.upper(),12,teal,True)
    text(918,39,"31 DEC 2026      /      "+(f"PR #{n}" if n else "ISSUE #73"),12,muted,True,align=True)
    text(40,90,title,30,ink,True,878)
    text(42,123,context,15,muted,limit=880)


def end(n,headline,detail):
    rect(42,451,876,91,soft)
    rect(42,451,5,91,teal)
    text(60,479,headline,16,ink,True,840)
    for j,s in enumerate(detail):
        text(60,505+20*j,s,13,muted,limit=837)
    link(42,579,"Issue #73","issues/73")
    if n:
        link(142,579,"PR #"+str(n),"pull/"+str(n))
    link(236,579,"Protocol","issues/73#issuecomment-8260232779")
    text(918,579,"ENGINEERING EVIDENCE     /     "+str(n-120 if n else 1)+" OF 8",11,muted,True,align=True)
    c.showPage()


def row(y,labels,widths,height=43,head=False,bg=None):
    if head or bg: rect(42,y,876,height,ink if head else bg)
    x=42
    for j,(s,d) in enumerate(zip(labels,widths,strict=True)):
        text(x+12,y+height/2+5,s,13 if head else 15,white if head else ink,head or j==0,d-18)
        x+=d
    assert x==918


def box(x,y,big,desc,color=teal,sz=273):
    rect(x,y,sz,105,soft)
    text(x+15,y+48,big,30,color,True,sz-28)
    text(x+15,y+80,desc,13,muted,True,sz-26)


start(None,"Two missing prerequisites for TextAware",
      "The engineering checks ran. Neither scientific gate has qualifying evidence yet.","decision record")
box(42,156,"0 / 2","Verified 4B readers",red)
box(343,156,"1,393","Screened photos after retirement",blue)
box(645,156,"2,063","Minimum photo shortfall",red)
text(42,301,"Execution order",17,ink,True)
for j,(num,stage,detail) in enumerate([
    ("01","Reader recovery","Verify gated B42 and B43"),
    ("02","Issue #80","Test patch dependence"),
    ("03","Issue #76","Test best shared layout"),
    ("04","Issues #77 and #79","Pilot, then confirmation")]):
    x=42+222*j
    rect(x,319,210,104,ice if j==0 else soft)
    text(x+12,344,num,12,teal,True)
    text(x+12,373,stage,15,ink,True,190)
    text(x+12,400,detail,12,muted,limit=190)
end(None,"Training and protected evaluation remain on hold.",
    ["The unadapted 4B language model shows a formatting problem. The historical two-update adapter is unavailable.",
     "The current assignments cannot supply enough eligible donor pairs. No reserves or protected photos were enrolled."])


base=load(122,"generation")
start(122,"Wording changed how the base model answered",
      "One engineering photo's six expressions, each used in four text-only conditions. No image features were supplied.",
      "Frozen 4B text control")
text(43,164,"PROMPT",12,muted,True)
for x,s in [(336,"Starts with ["),(535,"Valid box"),(731,"Cutoff at 24")]:
    text(x,164,s,14,ink,True)
for j,(k,label) in enumerate([("original_marker","Original with marker"),("original_text","Original without marker"),
                              ("format_marker","Explicit with marker"),("format_text","Explicit without marker")]):
    y=199+52*j
    a=base["cases"][k]
    text(44,y+12,label,15,ink,True)
    for x,f,col in [(336,"leading_bracket",blue),(535,"valid",teal),(731,"cutoff",orange)]:
        n=a[f]
        rect(x,y,120,14,soft)
        rect(x,y,120*n/6,14,col)
        text(x+132,y+12,f"{n}/6",14,ink,True)
text(44,415,"All 546 raw score vectors and chosen tokens matched the independent forward on the same prefixes.",14,muted)
end(122,"Only 5 of 12 explicitly formatted answers passed the original box parser.",
    ["The comparison changes wording and length together. It cannot establish the cause of the trained connector's failure.",
     "A valid format does not demonstrate localization. BF16, CPU, unpadded greedy decoding, no text cache, 24-token limit."])


start(123,"Three archived protocols, no eligible 4B fit",
      "Artifact checks distinguish a matching seed from a matching backbone, protocol and training horizon.",
      "Reader recovery")
widths=[235,185,160,140,156]
row(164,["Available role","Backbone","Seed","Engineering","D3 candidate"],widths,head=True)
for i,a in enumerate(load(123,"inventory")["inspected_protocols"]):
    row(207+54*i,[a["role"],a["backbone"],a["seed"],"Yes" if a["engineering"] else "No",
                  "Yes" if a["candidate"] else "No"],widths,54,bg=soft if i%2==0 else None)
text(43,410,"D3 requires two independent Qwen3-4B-Instruct-2507 gated B readers, seeds 42 and 43, at update 128.",15,ink,True)
end(123,"The verifier checks saved evidence. No reader was trained or installed.",
    ["Require the original signed manifest, complete update history, FP32 masters, AdamW moments and matched schedules.",
     "The historical 1.7B controls and the two-update 4B smoke test cannot stand in for the proposed reader pair."])


stock=load(124,"capacity")
start(124,"Even optimistic rematching leaves a shortfall",
      "Reciprocal blocks contain two photos. Each needs two passing descriptions. The pools must stay disjoint.",
      "RefCLEF inventory")
for j,g in enumerate(("80","76")):
    q=stock['gates'][g]
    x=42+448*j
    text(x,173,f"Issue #{g}   /   {q['target']:,} blocks required",17,ink,True)
    for i,(title,source,k) in enumerate([("Intact primary","primary","intact"),
                                       ("Intact + reserves","with_reserves","intact"),
                                       ("Rematched + reserves","with_reserves","exact"),
                                       ("Role ceiling","with_reserves","arithmetic")]):
        y=201+i*51
        n=q[source][k]
        text(x,y+12,title,13,ink,limit=149)
        rect(x+152,y,196,15,soft)
        rect(x+152,y,196*n/q["target"],15,teal if i<2 else blue)
        text(x+396,y+13,f"{n:,}",15,ink,True,align=True)
text(42,417,"3,888 reviewed    /    1,793 initially screened in    /    400 retired    /    1,393 remaining    /    3,456 needed",14,muted,True)
end(124,"Exact rematching within roles would still leave 1,037 blocks missing.",
    ["Even a perfect screen with the original links could retain at most 1,400 of 1,600 blocks for Issue #80 after retirement.",
     "Reserve and rematching counts are hypothetical. The protected pool of 8,780 was left untouched."])

pathway=load(125,"factorial")
start(125,"Independent sources at the transformer input",
      "Original LookWhere weights and six generated inputs across square, portrait and landscape frames.",
      "Issue #80 engineering")
text(51,181,"Patch source",14,muted,True)
text(294,181,"Recipient prefix",15,ink,True)
text(618,181,"Donor prefix",15,ink,True)
for i,source in enumerate(("Recipient","Donor")):
    text(51,246+99*i,source,16,ink,True)
    for j,prefix in enumerate(("Recipient","Donor")):
        x=234+317*j
        y=198+99*i
        rect(x,y,297,88,ice if j==0 else soft)
        text(x+17,y+40,source[0]+prefix[0],23,teal if j==0 else blue,True)
        text(x+77,y+37,"6 / 6 repeat checks",15,ink,True)
        text(x+77,y+60,"72 fixed recipient sites",13,muted)
text(45,413,"The separate source audit verified 32 cells and rejected all eight deliberately mixed inputs.",14,muted,True)
end(125,"A corner case exposed saturation. All useful sites were already in the core for 11 of 12 targets.",
    ["The original corner targets changed the four additions in only one of six examples. All six positive controls changed.",
     "A reader has yet to answer any question in this check. Distinguishable features alone cannot establish dependence."])


start(126,"Replacing four patches requires their raster IDs",
      "The diagram illustrates the intervention. Actual checks used 24 layouts and two interpolation modes.",
      "Issue #76 engineering")
for j,(label,caption) in enumerate([("H   /   Original","72 original sites"),("R   /   Preview replay","72 enlarged sites"),
                                    ("R4   /   Four sites","68 original + 4 enlarged")]):
    x=53+j*295
    text(x,178,label,17,ink,True)
    for k in range(72):
        replay = j==1 or (j==2 and k in (2,27,42,61))
        rect(x+k%9*26,201+k//9*23,21,18,orange if replay else teal)
    text(x,411,caption,14,muted,True)
end(126,"All 48 placements kept the intended 784-pixel mask. Observed changes ranged from 782 to 784.",
    ["Equal values at replaced positions can reduce the number of changed pixels. All layouts had interleaved additions.",
     "Bilinear and bicubic results verify pixel and token provenance. Neither supplies evidence of question-specific utility."])


stress=load(127,"credit")
start(127,"The same contrast can select different options",
      "Artificial success masks only. Compare analytic paired and direct half-replay scores without fitting a model.",
      "Issue #77 algebra")
box(42,160,"218 / 512","Choices changed per table",blue)
box(343,160,"101","Changed with unique winners",teal)
box(645,160,"117","Changes involving ties",orange)
widths=[260,192,210,214]
row(293,["Scripted table","Repairs","Harms","Net successes"],widths,head=True)
for i,key in enumerate(("B42","B43")):
    q=stress["readers"][key]["original"]
    row(336+43*i,[key,q["repairs"],q["harms"],f"{q['repairs']-q['harms']:+d}"],widths,bg=soft if i==0 else None)
end(127,"Reversing the scripted masks reverses the direction of the apparent advantage.",
    ["Both optima have zero score gradients at all three tested scales. The common option shift can change the argmax.",
     "Neither score uses deployable inputs. These counts carry no estimate of real accuracy and no selector was trained."])


cases=load(128,"scenarios")["cases"]
start(128,"One missing attribution condition stops the claim",
      "Invented outcomes checked against an independent exact four-photo enumeration. No empirical power estimate.",
      "Issue #79 arithmetic")
widths=[300,166,180,230]
row(161,["Artificial case","B42 primary","B42 attribution","B43 attribution"],widths,head=True)
for i,(key,desc) in enumerate([("positive","Positive control"),("r4_matched_null","No matched gain over R4"),
                               ("r4_interaction_null","No interaction gain over R4"),
                               ("swap_damage","Only swaps worsen"),("primary_failure","Primary reader fails")]):
    rb=cases[key]
    s=[rb["B42"]["six"],rb["B42"]["eight"],rb["B43"]["eight"]]
    row(204+44*i,[desc]+["Pass" if ok else "Hold" for ok in s],widths,44,bg=soft if i%2==0 else None)
end(128,"All 256 ordered resamples and 35 distinct multiplicity patterns were checked per artificial reader.",
    ["Require all six primary components plus both R4 components for attribution. B43 cannot rescue a failed B42 result.",
     "These are software controls. Confirmation requires eligible unseen photos, development outcomes and a separate decision."])
c.save()

doc=pdfium.PdfDocument(str(pdf))
assert len(doc)==8
for i,page in enumerate(doc):
    assert len(page.get_textpage().get_text_range())>430
    picture=page.render(scale=1.4).to_pil()
    if i:
        picture.save(ROOT/f"pr-{i+121}"/"figure.png",optimize=True)
    thumb=page.render(scale=.75).to_pil()
    preview=ROOT.parent/"preview"
    preview.mkdir(exist_ok=True)
    thumb.save(preview/f"{i}.png",optimize=True)
print("Verified and rendered eight pages")
