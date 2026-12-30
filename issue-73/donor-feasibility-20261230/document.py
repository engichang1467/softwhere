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
q=json.loads((folder/"counts.json").read_text())
v=json.loads((folder/"variance.json").read_text())
s=json.loads((folder/"supply.json").read_text())
assert (q["80"]["primary"]["exact"],q["76"]["primary"]["exact"])==(734,58)
repo="https://github.com/engichang1467/softwhere"
pr="99"
commit=sys.argv[1]
base=folder/"refclef-donor-feasibility.pdf"
C=canvas.Canvas(str(base),pagesize=(640,825),pageCompression=1,invariant=1)
C.setTitle("SoftWhere | Can donor matching recover enough statistical power?")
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
    txt(108,30,"Protocol",9,True,blue,link=repo+"/issues/73#issuecomment-8228250395")
    txt(181,30,"Screening",9,True,blue,link=repo+"/issues/86#issuecomment-8226889234")
    txt(281,30,"PR #"+pr,9,True,blue,link=repo+"/pull/"+pr)
    txt(365,30,"Code "+commit[:10],9,True,blue,link=repo+"/commit/"+commit)
    txt(499,30,"Donor audit",9,True,gray)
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
txt(36,731,"Can donor matching recover",29,True)
txt(36,696,"enough statistical power?",29,True)
txt(36,658,"RefCLEF development audit    /    30 December 2026",14,False,gray)
for j,(label,value) in enumerate([("ORIGINAL  #80","329"),("HYPOTHETICAL  #80","734"),("REGISTERED  #80","1,600")]):
    x=36+j*190
    txt(x,603,label,10,True,teal)
    txt(x,564,value,27,True)
y=para(518,"Pairing compatible singletons could more than double the number of primary donor blocks. It still leaves the study underpowered for a one percentage point gain under the original planning assumptions.",14)
y=note(y-8,"The constraint")
y=para(y,"Issue #80 needs both frozen readers to pass both comparisons. Even including the reserves, reconstructed joint power cannot exceed 77.3% in the reference scenario. Issue #76 would gain donor blocks, but the photo-only layout tests would still have just 119 primary photos.")
y=note(y-6,"What could change the decision")
y=para(y,"Design a separate, disjoint calibration study before committing to a new cohort. Measure cluster variability with the exact reader, decoder, prefix and four-patch controls. Independently establish whether a reconstructed donor is scientifically acceptable.")
y=note(y-6,"What we did")
y=para(y,"This offline analysis uses the previous machine screen. It preserves every original assignment. All proposed edges existed only in memory. No reader inference, training, external model request or use of the 8,780 protected photos occurred.")
assert y>55
C.showPage()

details=[
[("What makes a new pair eligible","Each photo already had to pass both expression checks. A singleton is a qualifying photo whose original partner failed. In the hypothetical design, two singletons share an identical rounded 518-pixel letterbox inside one original role. Both directions use the same set of valid 14-pixel sites."),
 ("Why the ceilings differ","The primary and reserve strata stay separate. Even without geometry constraints, Issue #80 can form at most 735 primary and 91 reserve blocks. Pooling the odd leftovers would incorrectly add one more. The corresponding maximum for Issue #76 is 59 plus 10."),
 ("Two separate checks","An independent image-identity join, native mask check and parity calculation reproduced the counts. Rebuilding all eligible pairs or relaxing the rule to equal site support gave the same counts here. The actual pairings need not be identical.")],
[("How the scales were inferred","Multiply the published interval width by the square root of the cluster count, then divide by twice the critical multiplier. The PR #70 simultaneous interval used 3.717. For PR #72 we approximate each nominal 95% interval with 1.96."),
 ("What changed between studies","The earlier donor tests changed the photograph and its visual prefix together. PR #70 used fixed-cache B readers. PR #72 used scalar D readers. Its C/D site swaps differ from targeted versus random additions. Historical photo means could contain multiple pairs."),
 ("What remains unknown","The maximum historical scales are 10.11 and 13.12 percentage points (pp). The proxy maximum does not establish a RefCLEF upper confidence limit. We also test 1.5 and 2 times those scales. No unpublished historical scores entered this analysis.")],
[("The joint decision","For both B42 and B43, measure patch content with a fixed recipient prefix and four targeted versus random additions to a common 68-site core. All four lower one-sided 95% bounds must be positive. Invalid predictions remain failures."),
 ("Unknown dependence","Given the four marginal powers, the joint probability lies between max(0, their sum minus 3) and their minimum. The calculation does not assume independent tests or independent seeds. A zero floor means that the marginals cannot guarantee positive joint power."),
 ("Reading the ranges","With reserves and historical maximum SDs, the interval spans 62.2% to 88.4%. At the 12/16 pp reference it spans 17.5% to 77.3%. Even the arithmetic ceiling of 826 blocks has an upper bound of 77.3% under the same reference assumptions.")],
[("A scientifically meaningful effect comes first","At 12/16 pp variability, reconstruction moves the primary gain needed for an 80% floor from 1.94 to 1.42 pp. At 16/20 pp the requirement moves from 2.58 to 1.84 pp. These calculations leave the original thresholds unchanged."),
 ("Discrete changes","We simulated 20,000 studies with a three-point distribution matching each assumed mean and variance. One expression changes a two-photo block by 25 pp or a photo by 50 pp. At a +1 pp effect and the reference SDs, primary marginal power was 72.0% for donors and 76.4% for additions."),
 ("Independent variance pilot","A one-sided simultaneous upper bound on SD within 15% of sample SD needs 147 independent units in the Gaussian approximation. Two hundred blocks give a multiplier of 1.126. Check coverage under sparse, discrete changes before adopting that pilot.")],
[("Reading the scenarios","Frozen pairs retain the existing links and accept only intact, new preassigned blocks. Matching existing singletons alone lowers the projection to 8,700 photos including reserves. With independent singleton matching in the fresh cohort it becomes 3,800."),
 ("Excluding all reserves","When only primary survivors count, the corresponding totals are 14,000 frozen, 9,700 matching existing only, 4,300 matching both and 5,000 under the 25% singleton loss stress. New and old photos never pair. Both studies receive disjoint candidate budgets."),
 ("Do not spend the protected pool","The dashed line describes the untouched inventory. It is not an allocation. The forecasts assume new data have comparable screening and geometry. Separate fitting, confirmation and transfer sets must remain disjoint from every audit and pilot.")],
[("Why 95% per study","Two marginal supply probabilities of at least 95% give a joint lower bound of 90% under the assumed model, regardless of their dependence. The simulations estimate those probabilities. They cannot guarantee population yield or reader-test power."),
 ("What changes with distribution shift","Matching existing singletons only leaves 80 photos of arithmetic headroom against the protected-pool size. Holding 8,000 new Issue #80 candidates fixed, an intact rate of 20% instead of 20.61% reduces the exact chance of filling 776 blocks from 97.3% to 83.4%."),
 ("Uncertainty","The simulation resamples observed block classes. Unseen geometries have zero probability under this model. The stress case independently removes 25% of fresh singletons from matching in expectation. Neither condition models all possible domain shifts.")]]
for j,path in enumerate(images):
    page(j+2)
    C.drawImage(str(path),12,414,width=616,height=355.38,preserveAspectRatio=True)
    y=380
    for title,body in details[j]:
        y=note(y,title)
        y=para(y,body,11)-6
    assert y>54,(j,y)
    C.showPage()

page(8)
txt(36,735,"Check the numbers",25,True)
y=para(688,"Power calculations assume a common +1 percentage point (pp) change. Each pair of standard deviations refers to reciprocal blocks and photographs, in that order.",11.5)
rows=[]
for label in ("proxy","reference","proxy_1.5","stress","proxy_2"):
    sd=v["scales"][label]
    a,b=(v["gate80"][k]["exact"]["scenarios"][label] for k in ("primary","ceiling"))
    span=lambda x:f"{x['one']['floor']:.1%} to {x['one']['ceiling']:.1%}"
    sizes=v["proportional"][label]["80"]
    rows.append([f"{sd[0]:.1f} / {sd[1]:.1f}",span(a),span(b),f"{sizes['sufficient']:,}"])
y=subtable(y,["SDs (pp)","734 blocks / 1,471","824 blocks / 1,654","Blocks for 80%"],rows,[100,166,165,135])
y=para(y,"The last column assumes a different, proportional design with two photographs per intact block. The other columns retain qualified singletons for photo-only additions. The cells bound the probability that both readers pass both comparisons.",10.5)
y=note(y-5,"Fresh candidates at the first 95% grid point")
rows=[]
for k,t in [("frozen","Frozen"),("existing_only","Existing only"),("fresh_exact","Both"),("attrition25","Both, stress")]:
    a,b=(s[j]["ceiling"][k]["crossings"]["p95"]["current"] for j in ("80","76"))
    rows.append([t, f"{a['photos']:,}",f"{b['photos']:,}",f"{a['photos']+b['photos']:,}",
                 f"{a['prob']+b['prob']-1:.1%}"])
y=subtable(y,["With reserves","Issue #80","Issue #76","Total","Joint floor*"],rows,[143,98,98,103,124])
y=para(y,"*Plug-in union-bound floor at the simulated marginal probabilities. This describes meeting the original block count. There are 20,000 simulated cohorts per grid point, spaced 100 photos apart. The estimates condition on the observed yield and geometry frequencies.",10.5)
y=para(y,"At the 3,800 total, simulated supply probabilities are 97.19% and 99.41%. The respective 95% Wilson intervals are 96.95-97.41% and 99.29-99.51%. They quantify Monte Carlo noise alone.",10.5)
assert y>54,y
C.showPage()
page(9)
txt(36,735,"What would change the decision?",24,True)
y=note(687,"1    Confirm the target and variance separately")
y=para(y,"Agree on a scientifically relevant gain before choosing sample sizes. Estimate block and photo variability in a disjoint variance-only pilot with B42 and B43, scalar decoding, a fixed recipient prefix and the intended four-patch interventions. Keep the means sealed. Variance estimation and screening require their own independent approval.")
y=note(y-5,"2    Freeze donor validity and the expansion plan")
y=para(y,"Matching geometry protects the patch grid, but can select a different population of donors. Specify semantic exclusions and duplicate controls prospectively. Test the stable-yield assumption on new, independently cleared data before relying on the supply forecast. Do not form old-to-new pairs.")
y=note(y-5,"3    Keep Issue #76 separate")
y=para(y,"The image-margin sensitivity could improve from 0.488 to 0.326 block SDs at 80% marginal power for primaries. At a hypothetical 2% conflict frequency, the shared-layout pass probability for one reader remains 40.9% on the same 119 photos. Four additional checks per reader remain. Issue #80 must first pass on real data.")
y=note(y-5,"Sources and reproduction")
for title,path in [("Preregistered protocol and assumptions","/issues/73#issuecomment-8228250395"),
                   ("PR #98   /   Original panel capacity","/pull/98#issuecomment-8227813622"),
                   ("PR #70   /   Fixed-cache visual controls","/pull/70#issuecomment-8082299759"),
                   ("PR #72   /   Scalar donor comparison","/pull/72#issuecomment-8108982477"),
                   ("PR #72   /   Scalar site swaps","/pull/72#issuecomment-8105053586"),
                   ("PR #99   /   Reproduction notes","/blob/"+commit+"/docs/refclef-donor-analysis.md"),
                   ("PR #99   /   Variance and power calculations","/blob/"+commit+"/tools/donor_variance.py")]:
    txt(36,y,title,10,True,blue,link=repo+path)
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
sheet.save(folder.parent/"overview-99.png")
print(len(doc.pages),"pages,",sum(len(z.get("/Annots",[])) for z in doc.pages),"links")
