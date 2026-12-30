"""Render the public RefCLEF variance brief from the checked aggregates."""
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
from math import sqrt,fsum
from statistics import NormalDist
def read(name):
    return json.loads((folder/(name+".json")).read_bytes())
q,v,s,h=map(read,["cohort","dispersion","coverage","hardware"])
assert (q["selected_photos"],q["selected_blocks"],q["intact_blocks_untouched"])==(400,200,329)
assert v["design_floor_reached"] is False and not v["scientific_release"] and not v["training"]
assert len(s['synthetic'])==48 and s["draws"]==20_000
def pct(value):
    return f"{value*100:.2f}%"
def band(row):
    a=row["sd_band_pp"]
    return f"[{a[0]}, {a[1]})" if a is not None else "Withheld"
groups=[(reader,name,v["scales"][tag][k]) for reader,tag in [("B42","42-B"),("B43","43-B")] for name,k in [("Content","content"),("Additions","additions")]]
norm=NormalDist()
def floor(units,limits):
    p=[norm.cdf(sqrt(units*n)/u - norm.inv_cdf(.95)) for u,n in zip(limits,(1,2,1,2),strict=True)]
    return max(0.,1-fsum(1-v for v in p))
U=[c["upper_pp"] for _,_,c in groups]
assert abs(floor(1600,U)-v["floor"])<1e-12
repo="https://github.com/engichang1467/softwhere"
pr="101"
commit="d44dcfcec375845646948b1b31b446fa44f149ac"
run="e1b2a319f6265e6ff67139e85b4ab1dd0d14ab10"
base=folder/"refclef-variance-pilot.pdf"
C=canvas.Canvas(str(base),pagesize=(640,825),pageCompression=1,invariant=1)
C.setTitle("SoftWhere | RefCLEF variance pilot and planning limits")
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
    txt(108,30,"Protocol",9,True,blue,link=repo+"/issues/73#issuecomment-8229281196")
    txt(181,30,"Screening",9,True,blue,link=repo+"/issues/86#issuecomment-8226889234")
    txt(281,30,"PR #"+pr,9,True,blue,link=repo+"/pull/"+pr)
    txt(365,30,"Code "+commit[:10],9,True,blue,link=repo+"/commit/"+commit)
    txt(499,30,"Variance pilot",9,True,gray)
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

def finish(y):
    assert y>57,y
    C.showPage()
def chart(i):
    page(i+1)
    C.drawImage(str(images[i-1]),27,437,width=586,height=338,preserveAspectRatio=True,anchor="c")
    C.setStrokeColor(HexColor(light))
    C.line(36,432,604,432)
    return 407

POSTFLIGHT="The original postflight comparison treated an in-memory tuple and its JSON list as different. Both immutable summaries had already passed the reader checks. A 78-second cold reload verified the same bindings on all four chips without rescoring any block. The independent audit reproduced the resulting report byte for byte."
REGRESSION="The frozen evaluator passed 8,254 tests. The reporting revision passed 8,262, including 135 focused checks. Both suites skipped nine tests and emitted 27 warnings each. The final reporting revision passed hosted CPU and distributed recovery checks and GitGuardian. Its synthetic grid reproduced the preflight file byte for byte."
page(1)
txt(36,735,"Could the planned study detect",27,True)
txt(36,702,"a one-point improvement?",27,True)
txt(36,666,"Frozen-reader variance pilot    /    30 December 2026    /    PR #101",13,False,gray)
for j,(heading,value) in enumerate([("RECIPROCAL BLOCKS","200"),("PHOTOGRAPHS","400"),("GENERATIONS","6,400")]):
    x=36+j*193
    txt(x,607,heading,10,True,teal)
    txt(x,568,value,29,True)
C.setFillColor(HexColor("#FDF1E9"))
C.rect(36,452,566,86,stroke=0,fill=1)
txt(51,508,"DESIGN HOLD",11,True,rust)
txt(51,477,f"Joint planning floor of {pct(v['floor'])} against an 80% requirement",17,True,ink)
y=para(416,"The registered method cannot certify 80% joint power from this pilot. Even its most optimistic permissible uncertainty limits give a 19.97% floor for a one percentage point improvement in all four comparisons at the proposed study size. A low floor leaves actual power unresolved.",11.6)
y=note(y-8,"What the team learned")
y=para(y,"Two independent reconstructions agreed on the same 200 pairs. Both frozen readers completed every condition and the repeated checks. The study measured variability only. It cannot say whether correct image content helps grounding, which reader is better, or whether a learned selector would improve answers.",11.4)
y=note(y-6,"What stays protected")
y=para(y,"Keep Issues #80 and #76 on hold and training paused. Retire these 400 photos and their connected duplicate groups from later fitting, transfer and confirmation. Preserve all 329 intact primary blocks and the 8,780 untouched representatives. Review the statistical design before drawing another photograph.",11.4)
y=para(y-8,"Pages 2-3 explain the interventions. Pages 4-6 assess uncertainty and sample size. Pages 7-9 cover TPU execution, reproducibility and the next decision.",10.6)
finish(y)

y=chart(1)
y=note(y,"Who qualified")
y=para(y,"Each singleton had two expressions that passed the frozen machine screen. Its original partner did not meet the same standard. We kept original roles fixed, grouped these singletons by exact rounded letterbox layout and paired adjacent aspect ratios. Group hashes broke ties. We ranked unordered pairs by the registered seed-42 hash and took the first 200 without replacement.")
y=note(y-6,"What we verified")
y=para(y,"Independent ticket and image-identity checks recovered the same 400 distinct photographs. Native image IDs, JPEGs, decoded pixel identities and duplicate groups were unique. Each pair was reciprocal and non-self. It had identical 518-pixel geometry and fully supported 14-pixel sites. Checks covered the two targets, masks and the original orientation.")
y=note(y-6,"What remains uncertain")
y=para(y,"In 20 of 200 pairs, a normalized phrase appeared in both photos. Removing such pairs after the draw would change the study. Even different phrasing can refer to a similar object. Matching geometry rules out a simple padding explanation but cannot establish semantic exchangeability or independent human agreement.")
finish(y)

y=chart(2)
y=note(y,"Isolating high-resolution content")
y=para(y,"The frozen LookWhere teacher ranks valid sites on a 37 by 37 lattice with raster tie-breaking. The original and donor conditions share the recipient's 72 ordered sites, its five prefix tokens and the expression. We check physical input before attention so donor pixels cannot also change the preview. Each photo serves once as donor and once as recipient for its partner.")
y=note(y-6,"Isolating four additions")
y=para(y,"Keep the top 68 sites. For the targeted condition, rank unused full sites by exact box overlap. For the control, sample four uniformly using image identity and seed 42. Both expressions and both readers share that control. The targeted layout uses privileged reference information. It is a diagnostic for useful patch locations. Deployment would require an independent method.")
y=note(y-6,"Counting the trials")
y=para(y,"Two image-only gated readers each evaluated 800 requests under four conditions. An additional repeat of the first block on each rank and reader required agreement of through-stop tokens, physical inputs and decisions. The 128 repeated generations contribute nothing to the estimated scales.")
finish(y)

y=chart(3)
y=note(y,"Why use a second-moment limit?")
y=para(y,"Ties can leave few nonzero differences. A conventional Gaussian scale interval can then look narrow, even when the true spread is appreciable. Its worst empirical coverage was 56.105%. The one-sided bounded method reached at least 99.765% before upward rounding in this simulation grid.")
y=note(y-6,"How the simulation works")
y=para(y,"Seed 42 generates 20,000 studies per setting. Symmetric and one-sided changes occur at 0%, 1%, 5% or 20%. Step sizes are 25 or 100 percentage points (pp) per content block and 50 or 100 pp per photo for additions. Two photos in a donor block move independently in one scenario and together in another.")
y=note(y-6,"How to read the target")
y=para(y,"Each of four upper limits receives a one-sided error allocation of 0.05 divided by four. The plotted 98.75% target is marginal. The simulation tests examples of sampling behavior. It does not prove coverage in a new population or test the reader effect. The public coverage table includes the full grid, including zero controls.")
finish(y)

y=chart(4)
y=note(y,"How the four limits enter planning")
y=subtable(y-3,["Reader","Comparison","Units","SD band, pp","Limit, pp","Power at +1 pp"],
    [(reader,name,200 if name=="Content" else 400,band(c),c["upper_pp"],pct(c["planning_power"])) for reader,name,c in groups],[74,106,67,103,85,124])
y=para(y-3,"For each contrast, q is the mean squared difference in fraction units. In the additions contrast, first average the two squared photo differences in each block. Solve 200 times the binary relative entropy from q to u equal to log(80), taking the upper root. Round 100 times the square root of u up to an even point. The variance cannot exceed the second moment.",10.8)
y=para(y,"The centered sample SD band must preserve at least five possible absolute means under the disclosure test. Sparse or identifiable results can trigger suppression. We report the conservative limit separately for each comparison. Do not reconstruct the withheld B43 band. No means, signs, individual generations or success rates enter this report.",10.8)
finish(y)

y=chart(5)
y=note(y,"What the planning calculation assumes")
y=para(y,"Use 1,600 blocks for content and 3,200 photos for additions. For upper limit U in pp and n planning units, calculate the standard normal CDF at (sqrt(n)/U - 1.644854). Combine the four probabilities as their sum minus three, clipped at zero. This avoids assuming independent readers.")
y=note(y-6,"Why more favorable observations could not clear the rule")
y=para(y,"Even a mathematical second moment of zero would give a 14.72 pp upper limit at 200 blocks. Rounding to 16 pp gives a 54.89% joint floor before suppression. Under the minimum-support rule, the most favorable allowed inputs are 18 pp for content and 20 pp for additions. They yield at most 19.97% on this conservative floor.")
y=note(y-6,"Limits of extrapolation")
y=para(y,f"Holding the released limits fixed, the floor is {pct(floor(3200,U))} at 3,200 hypothetical blocks and {pct(floor(4000,U))} at 4,000. These figures illustrate sensitivity only. Positive within-pair dependence can make the photo calculation optimistic. No new sample size has been approved.")
finish(y)

y=chart(6)
y=note(y,"Execution on the existing four-chip v6e")
y=para(y,f"Every chip owned 50 complete donor blocks for each reader. We serialized B42 and B43 and checked all 400 reader-block completions. The observer captured {h['observations']:,} full four-chip samples over {h['instrumented_seconds']/60:.1f} minutes, with a largest sample gap of {h['largest_gap_seconds']:.2f} seconds. Sample means include loading and synchronization.")
y=note(y-6,"What the counters can tell us")
y=para(y,f"Across chips, observed duty averaged {h['duty_pct']['mean_all']:.1f}% and TensorCore use averaged {h['tensorcore_pct']['mean_all']:.1f}%. Peak sampled HBM occupancy reached {max(h['hbm_pct']['max_by_chip']):.1f}%. These are periodic monitor readings. They cannot establish hardware saturation, identify the limiting kernel or justify changing the decoder.")
y=note(y-6,"Numerical comparability")
y=para(y,"Both readers used greedy batch-one generation with an unpadded prompt, a single image marker, no KV cache and at most 24 generated tokens. The pilot kept the scalar decoder throughout. No optimizer ran, and we excluded all repeated calls from the variance pilot denominator.")
finish(y)

page(8)
txt(36,734,"Reproducibility and the execution record",23,True)
y=note(689,"Frozen inputs")
y=para(y,"Both B readers use the update-128, microstep-512 checkpoints. They have distinct selectors, the same frozen teacher and Qwen3-1.7B at revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. The 154-pixel preview and the 518-pixel native view feed the same 72-site budget. BF16 compute retains FP32 master weights.")
for t,value in [("B42   /   checkpoint SHA-256","8b24f0e5117fc93ff426f649f10ea8352312c699de26962da65b580fb3f90f09"),
                ("B43   /   checkpoint SHA-256","cbfb0599002c71ab854eb08d503e29b5d50816ce8269d00413ac6b72871d9a23")]:
    txt(36,y,t,9.8,True,teal)
    txt(36,y-16,value,9.8)
    y-=43
y=note(y-6,"Preflight corrections")
y=para(y,"The first launch rejected coordinates encoded as whole-valued floats before generation. The correction accepts exact integer coordinates only. A separate overlap calculation agreed on all 800 targets using a test core. We stopped the second startup before a completed block to remove a path that could persist signed values. Neither attempt supplied results.")
y=note(y-5,"Postflight checks")
y=para(y,"All eight reader installations passed the 103-tensor check. Each process rechecked weights and source bindings after evaluation. Signed differences stayed in memory with swap and core dumps disabled. On disk, each reader committed only a coarsened summary with provenance and layout commitments.")
y=para(y,POSTFLIGHT)
y=note(y-4,"Implementation and tests")
y=para(y,REGRESSION,10.6)
txt(36,y-1,"Frozen evaluator   /   "+run[:12],10,True,blue,link=repo+"/commit/"+run)
txt(324,y-1,"Audit implementation   /   "+commit[:12],10,True,blue,link=repo+"/commit/"+commit)
finish(y-15)

page(9)
txt(36,736,"What should happen next?",25,True)
y=note(690,"1     Protect the research panels")
y=para(y,"Keep the pilot exclusions as a mandatory input for future study rosters. A connected duplicate of any pilot photo must also be excluded. Retain the original assignment records and the 329 intact primary blocks. No reserve or protected pool has been released.")
y=note(y-6,"2     Recalculate capacity before collecting more data")
y=para(y,"The earlier estimate of 734 possible primary blocks included the 200 now retired. Keeping the same primary pairing leaves at most 329 intact plus 205 undrawn reconstructed blocks, or 534 candidates. This arithmetic does not qualify those candidates for use. The remaining partnerless photographs do not solve the original shortfall.")
y=note(y-6,"3     Redesign the precision check without unsealing effects")
y=para(y,"Before any new data draw, stress-test a blinded rule for sparse outcomes under independent and correlated photo pairs. Calculate the cohort size it needs at a justified effect size. Record the target, error allocation, disclosure constraints and stop rule prospectively. Do not select a new rule on these readers' effect directions.")
y=note(y-6,"4     Keep the scientific decisions separate")
y=para(y,"The next decision concerns study design. Issue #80 still needs independent eligibility and visual-pathway evidence. Issue #76 still needs the shared-layout oracle for both readers. These dispersion estimates do not release either issue or permit selector training under Issue #77.")
y=note(y-5,"Evidence and implementation")
for title,path in [("Issue #73   /   Registered protocol","/issues/73#issuecomment-8229281196"),
                   ("PR #88   /   Checkpoint and selector fingerprints","/pull/88#issuecomment-8178321708"),
                   ("PR #98   /   Original panel audit","/pull/98#issuecomment-8227813622"),
                   ("PR #99   /   Donor supply before the pilot","/pull/99#issuecomment-8228770861"),
                   ("Issue #73   /   Disclosure rule and ceiling","/issues/73#issuecomment-8229734604"),
                   ("PR #101   /   Execution log","/pull/101#issuecomment-8229901498"),
                   ("PR #101   /   Planning and disclosure code","/blob/"+commit+"/tools/refclef_variance_stats.py"),
                   ("PR #101   /   Aggregate readback","/blob/"+commit+"/tools/audit_variance_output.py")]:
    txt(36,y,title,10,True,blue,link=repo+path)
    y-=18
finish(y)
C.save()
doc=pypdf.PdfReader(base)
assert len(doc.pages)==9 and all(z.extract_text().strip() for z in doc.pages)
pdf=pypdfium2.PdfDocument(str(base))
sheet=Image.new("RGB",(3*418,3*538),"#CFD9E0")
for i in range(9):
    im=pdf[i].render(scale=.64).to_pil()
    sheet.paste(im,(418*(i%3)+4,538*(i//3)+4))
sheet.save(folder.parent/"overview-101.png")
print(len(doc.pages),"pages,",sum(len(z.get("/Annots",[])) for z in doc.pages),"links")
