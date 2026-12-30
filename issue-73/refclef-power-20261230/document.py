"""Render the public RefCLEF feasibility brief from the checked aggregates."""
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from pathlib import Path
import json
import sys
from PIL import Image
import pypdf
import pypdfium2

folder=Path(__file__).resolve().parent
images=sorted(folder.glob("0[1-6]-*.png"))
assert len(images)==6
q=json.loads((folder/"capacity.json").read_text())["panels"]
p=json.loads((folder/"power.json").read_text())
assert [q[r]["block_bins"][2] for r in ("80","80-alternates","76","76-alternates")]==[329,42,26,7]
repo="https://github.com/engichang1467/softwhere"
pr="98"
commit=sys.argv[1]
base=folder/"refclef-panel-power.pdf"
C=canvas.Canvas(str(base),pagesize=(640,825),pageCompression=1,invariant=1)
C.setTitle("SoftWhere | Can the RefCLEF panels support the planned tests?")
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
    txt(535,789,f"0{i}   /   09",10,True,gray)
    C.setStrokeColor(HexColor(light));C.line(36,51,604,51)
    txt(36,30,"Issue #73",9,True,blue,link=repo+"/issues/73")
    txt(108,30,"Protocol",9,True,blue,link=repo+"/issues/73#issuecomment-8227249496")
    txt(181,30,"Screening",9,True,blue,link=repo+"/issues/86#issuecomment-8226889234")
    txt(281,30,"PR #"+pr,9,True,blue,link=repo+"/pull/"+pr)
    txt(365,30,"Code "+commit[:10],9,True,blue,link=repo+"/commit/"+commit)
    txt(499,30,"Power audit",9,True,gray)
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
txt(36,736,"Can the RefCLEF panels support",29,True)
txt(36,701,"the planned reader tests?",29,True)
txt(36,663,"Development feasibility audit     /     30 December 2026",14,False,gray)
for j,(label,value) in enumerate([("PHOTOS REVIEWED","3,888"),("TWO PASSES","1,793"),("INTACT BLOCKS","404")]):
    x=36+j*191
    txt(x,599,label,10,True,teal)
    txt(x,559,value,27,True)
y=para(516,"The existing queue cannot support the original design. Issue #80 retains 329 of 1,600 donor blocks. Issue #76 retains 26 of 128. Neither study can proceed unchanged.",15)
y=note(y-9,"The limiting factor is the original pairing")
y=para(y,"A reciprocal block contains two photographs. Both descriptions on both photographs must qualify. Across the two primaries and their reserves, 985 qualifying photographs lost their original partner. They still inform planning for photo-only comparisons.")
y=note(y-6,"The research decision")
y=para(y,"Hold reader scoring and selector training. First choose a scientifically meaningful effect size and obtain independent evidence about reader variability. Then preregister an expansion or a new design before examining any reader predictions. Do not pair survivors after screening.")
y=note(y-6,"What counts as evidence")
y=para(y,"Pages 2 and 3 give measured counts. Pages 4 through 7 describe conditional planning scenarios. Pages 8 and 9 report checks, assumptions and reproduction links. The machine rule does not establish human agreement, grounding accuracy or a gain from selection.")
assert y>55
C.showPage()
details=[
[("How a photograph qualifies","Both expressions must pass the frozen machine rule. A single successful expression cannot supply the matched and swapped pair. Zero, one and two successes account for 425, 1,670 and 1,793 photographs, respectively."),
 ("How we verified the counts","We matched the pinned records by blinded ticket and ordered target content. A second calculation used image fingerprints, original masks and fixed donor links. The two methods agreed. No IDs, descriptions or individual dispositions appear in this report."),
 ("Geometry sensitivity","Restricting to original blocks with equal letterbox geometry left both primary intact counts unchanged. Reserve-level geometry cross-tabs are omitted to protect small groups. Shortfalls and original failures remain in the counts.")],
[("Issue #80   /   patch content versus additions","For fixed-recipient-prefix content comparisons, 658 photos form 329 intact blocks. The other 813 qualifying photos have no valid donor. All 1,471 remain available for planning the recipient-only four-site comparison."),
 ("Issue #76   /   layouts versus mismatched images","Photo-only oracle comparisons have 119 surviving photos. The correct-versus-mismatched image-margin sensitivity has 26 reciprocal blocks. The earlier synthetic implementation used a photo unit for every margin. Define the final unit prospectively."),
 ("Ceilings are not replacements","Adding every qualified reserve within its original role gives 1,654 photos and 371 blocks for Issue #80, or 139 photos and 33 blocks for Issue #76. No reserve was activated and no singleton was paired again.")],
[("All four checks must pass","For each of B42 and B43, the lower one-sided 95% accuracy bound must be positive for donor content and for targeted additions. The decision uses four marginal tests. The +1 percentage point effect is a planning assumption. The cutoff is zero."),
 ("Unknown dependence between checks","If the marginal powers are p1 through p4, the chance of passing all four lies between max(0, sum(p) - 3) and the smallest p. A zero lower bound means that a positive guarantee is unavailable. No independence between the readers is assumed."),
 ("At the +1 pp planning effect","With the 12/16 pp variation assumptions, joint probability is bounded by 0 to 44.7% on current primaries, 0 to 48.4% including reserves and 85.0 to 95.4% at the planned sample size. Under 16/20 pp, even the original floor falls to 37.1%.")],
[("Effect size must be chosen independently","Under 12/16 pp variation, 1.94 pp on each contrast would reach an 80% joint floor with current counts. Under 16/20 pp it would take 2.58 pp. These are sensitivity calculations. Do not choose a threshold just because the sample can detect it."),
 ("Discrete paired check","In 20,000 synthetic experiments, one changed expression moved a donor block by 25 pp or a photograph by 50 pp. At a true +1 pp and 12/16 pp SD, the simulated marginal powers were 43.2% and 76.5%, close to the normal estimates of 44.7% and 77.4%."),
 ("Limits","The synthetic law matches specified means and variances with positive changes, negative changes and ties. It cannot identify the frequency of multiple changes in a real photograph or show that the assumed variation holds.")],
[("The role of conflicts","For each reader, both sets of successful layouts must be nonempty and disjoint for separate selection to beat the best shared layout. Each conflict adds 50 / n percentage points to the mean. A tie alone contributes nothing."),
 ("Why three conflicts are a fragile boundary","At 256 photos and exactly three conflicts, the chance that a bootstrap sample has none is 4.89%. With 20,000 draws, the probability of a positive bound across hypothetical seeds is 76.8%. The analysis fixes seed 42 and never selects a favorable seed."),
 ("Other requirements remain","Each reader must also exceed +1 pp against both default and seeded random selection. Targeted additions and correct-image margin must improve. The plotted probabilities cannot establish that either reader passes all five requirements.")],
[("Scale of an expansion","Even with every eligible reserve, Issue #80 lacks 1,229 blocks. The observed pooled yield was 371 of 1,800. At that rate, about 11,926 new photos would be needed in expectation, or 12,316 for 90% probability of filling this gap."),
 ("Independent design for Issue #76","With 95 blocks still needed and a pooled yield of 33 out of 144, the corresponding figures are 830 and 926 photos. The two 90% targets are individual probabilities. They do not guarantee 90% for both studies together."),
 ("The unused pool stays protected","The 8,780 unused representatives were never opened for this audit. The projection assumes fresh independent blocks, fixed screening and stable yield. A new recruitment plan would need separate clearance and an independent validation set.")]]
for j,path in enumerate(images):
    page(j+2)
    C.drawImage(str(path),12,414,width=616,height=355.38,preserveAspectRatio=True)
    y=378
    for title,body in details[j]:
        y=note(y,title)
        y=para(y,body,11)-6
    assert y>55,(j,y)
    C.showPage()

page(8)
txt(36,735,"Numerical checks",25,True)
y=para(696,"The first table varies the unit-level standard deviations. It assumes the same true +1 percentage point change for each of the two readers and each of the two contrasts.",11.5)
def pct(v): return f"{v:.1%}"
rows=[]
for lab,title in [("primary","Primary"),("ceiling","With reserves"),("planned","Design")]:
    t=p["gate80"][lab]
    for z in t["scenarios"]:
        h=z["at_one"]
        rows.append([title,"/".join(map(str,z["sd"])),pct(h["donor"]),pct(h["additions"]),
                     f"{pct(h['floor'])} to {pct(h['ceiling'])}",f"{z['effect80_pp']:.2f} / {z['effect90_pp']:.2f}"])
y=subtable(y-3,["Issue #80","SD (pp)","Donor","Additions","All four pass","80 / 90% MDE"],rows,[97,65,72,78,131,123])
y=para(y,"MDE is the common effect in percentage points needed to reach the stated conservative joint-power floor. The bounds model within-reader and between-reader dependence as unknown.",10.5)
y=note(y-5,"Issue #76   /   event thresholds")
rows=[]
for lab in ("primary","ceiling","planned"):
    z=p["gate76"][lab]
    rows.append([f"{z['photos']} / {z['blocks']}",str(z["shared"]["limiting_min_events"]),
                 str(z["half_gain"]["limiting_min_events"]),str(z["full_gain"]["limiting_min_events"]),
                 f"{z['margin_mde80_in_sd']:.3f} SD",pct(z['shared']['curve'][20]['one'])])
y=subtable(y,["Photos / blocks","Shared","Half gain","Full gain","Margin MDE","At 2%"],rows,[116,78,84,83,112,93])
y=para(y,"Shared is the minimum number of conflict photos for the ideal positive-bound test. Half gain and full gain are minimum improving-photo counts for the strict +1 pp criterion when each improving photo adds one or two successes respectively. These are scenarios for the default and random comparisons separately.",10.8)
y=para(y,"Margin MDE is in SDs of a block average for 80% marginal power. No reader variability in nats is assumed. At 2% gives one reader's finite-resample conflict power. For the 119-photo design, the targeted-addition marginal MDE spans 3.65 to 4.56 pp under SDs of 16 and 20 pp.",10.8)
assert y>57,y
C.showPage()
page(9)
txt(36,735,"Interpretation and reproducibility",25,True)
y=note(693,"What would justify moving forward?")
y=para(y,"If +1 pp remains the scientifically relevant gain, first obtain an independent variability and supply estimate. With exactly two photographs per intact donor block, the lower-variance scenario needs 1,475 blocks for a conservative 80% joint target. The higher-variance scenario needs 2,491. These are conditional design calculations. The registered 1,600-block target is unchanged.")
y=note(y-6,"Prospective power")
y=para(y,"For the normal model, subtract 1.644854 from the assumed mean gain times the square root of independent units divided by their standard deviation, then evaluate the standard normal CDF. For a shared-layout event, let k be the number of conflict photographs among n. The chance of zero gains in a bootstrap draw is (1 - k/n) raised to n.")
y=para(y,"At 20,000 draws the linear fifth percentile combines order statistics 1,000 and 1,001. Strict comparisons retain this boundary. Count sampling is distribution-equivalent to resampling whole photos in these scenarios. It does not reproduce the reader evaluator's exact index sequence. The audit used seed 42. No seed was chosen from the results.")
y=note(y-6,"Data boundary")
y=para(y,"The input is the completed machine review, including the withheld refusal. Private assignments stayed in the controlled environment. Machine eligibility may select for language, size or scene difficulty. Independent approval is outstanding. Neither gate has been scored. No training, paid API calls or evaluation of protected photographs took place in this audit.")
y=note(y-5,"Sources and replication")
for label,uri in [("Issue #73    /    Original panel assignment and sensitivity assumptions","/issues/73#issuecomment-8112324470"),("Issue #73    /    Verification of membership and donor geometry","/issues/73#issuecomment-8112777230"),("Issue #80    /    Reader tests and decision rule","/issues/80"),("Issue #76    /    Required shared-layout comparison","/issues/76#issuecomment-8111382248"),("PR #98    /    Methods and aggregate-only reproduction","/blob/"+commit+"/docs/refclef-panel-power.md"),("PR #98    /    Power code","/blob/"+commit+"/tools/refclef_power.py")]:
    txt(36,y,label,10,True,blue,link=repo+uri)
    y-=19
assert y>53,y
C.showPage()
C.save()
doc=pypdf.PdfReader(base)
assert len(doc.pages)==9 and all(z.extract_text().strip() for z in doc.pages)
pdf=pypdfium2.PdfDocument(str(base))
sheet=Image.new("RGB",(3*418,3*538),"#CFD9E0")
for i in range(9):
    im=pdf[i].render(scale=.64).to_pil()
    sheet.paste(im,(418*(i%3)+4,538*(i//3)+4))
sheet.save(folder.parent/"overview-98.png")
print(len(doc.pages),"pages,",sum(len(z.get("/Annots",[])) for z in doc.pages),"links")
