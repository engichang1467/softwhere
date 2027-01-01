"""Package the reviewed PNG set into one portable report. Requires reportlab and Pillow."""
from pathlib import Path
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
import sys

root=Path(__file__).resolve().parent
slug=sys.argv[1]
pages=[root/n for n in sys.argv[2:]]
if len(pages)!=len(set(pages)) or set(pages)!=set(root.glob("*.png")):
    raise ValueError("unexpected figure inventory")
doc=canvas.Canvas(str(root/(slug+".pdf")),pageCompression=1,invariant=1)
doc.setAuthor("SoftWhere")
doc.setTitle(slug.replace("-", " "))
for i,img in enumerate(pages,1):
    with Image.open(img) as im:
        w,h=im.size
    W=1000
    H=W*h/w
    doc.setPageSize((W,H+34))
    doc.drawImage(ImageReader(str(img)),0,34,width=W,height=H)
    doc.setFillColor(HexColor("#142c41"))
    doc.rect(0,0,W,34,fill=1,stroke=0)
    doc.setFillColor(HexColor("#ffffff"))
    doc.setFont("Helvetica-Bold",10)
    doc.drawString(27,13,"SOFTWHERE    /    "+slug.replace("-"," ").upper())
    doc.setFont("Helvetica",10)
    doc.drawRightString(W-27,13,f"Engineering evidence only     |     {i} / {len(pages)}")
    doc.showPage()
doc.save()

