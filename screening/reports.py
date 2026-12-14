"""Generate a bounded, in-memory research report without saving patient data."""
import io
import re
import sys
from pathlib import Path
from datetime import datetime,timezone
from catalogue import CATALOG

try:
    import reportlab
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parent/"data"/"reportlibs"))
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas


def clean(s):
    if not isinstance(s,str) or len(s)>800 or any(ord(c)<32 for c in s):
        raise ValueError("Invalid summary")
    return s.replace("–","-").replace("·","/").encode("latin-1","replace").decode("latin-1")


def report(case):
    if not isinstance(case,dict) or not re.fullmatch(r"MP-[0-9A-F]{8}",str(case.get("id",""))):
        raise ValueError("Invalid case")
    entries=case.get("entries")
    if not isinstance(entries,list) or not 1<=len(entries)<=26:
        raise ValueError("Select results first")
    age=case.get("age")
    if age is not None and (type(age)!=int or not 0<=age<=120):
        raise ValueError("Invalid age")
    def field(key,options):
        value=case.get(key)
        if value is None:
            return "Unknown"
        if type(value)!=int or value not in (0,1):
            raise ValueError("Invalid profile")
        return options[value]
    profile=[("AGE",str(age) if age is not None else "Unknown"),("RECORDED SEX",field("sex",["Female","Male"])),
             ("PREGNANCY",field("pregnant",["No","Yes"])),("KNOWN DIABETES",field("diagnosed",["No","Yes"]))]
    buf=io.BytesIO()
    c=Canvas(buf,pagesize=A4)
    c.setTitle("MedPredict research report "+case["id"])
    w,h=A4
    now=datetime.now(timezone.utc).strftime("%d %b %Y  /  %H:%M UTC")
    ink,teal,muted="#153739","#006F64","#455F64"
    def box(x,y,width,height,color):
        c.setFillColor(HexColor(color))
        c.roundRect(x,y,width,height,6,fill=1,stroke=0)
    def text(x,y,s,size=10,color=ink,bold=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        c.drawString(x,y,s)
    def page():
        c.setFillColor(HexColor(ink))
        c.rect(0,h-90,w,90,fill=1,stroke=0)
        text(36,h-30,"MEDPREDICT   /   RESEARCH LAB",10,"#8BE1CC",True)
        text(36,h-64,"Case report",23,"#FFFFFF",True)
        text(415,h-40,case["id"],13,"#FFFFFF",True)
        text(415,h-61,now,9,"#BFE0DC")
        box(36,h-150,w-72,46,"#E8F3EF")
        for i,(key,val) in enumerate(profile):
            text(48+128*i,h-121,key,8,teal,True)
            text(48+128*i,h-138,val,11,ink,True)
        text(36,h-170,"Research only. No diagnosis or clinical use. Model scores are separate and cannot be combined.",10,ink,True)
        text(36,h-186,"Local case summary. Example results are unrelated to the profile. No independent validation in India.",9,muted)
        c.setStrokeColor(HexColor("#C6DCD7"))
        c.line(36,53,w-36,53)
        text(36,36,"Do not delay care. For an emergency in India, call 112 immediately.",9,muted)
        text(w-85,36,"Page "+str(c.getPageNumber()),9,teal,True)
        return h-204
    y=page()
    for item in entries:
        if not isinstance(item,dict) or type(item.get("example"))!=bool:
            raise ValueError("Invalid result")
        key=item["key"]
        title,_,_,_,_,_,caveat=CATALOG[key]
        details=item["details"]
        if not isinstance(details,list) or len(details)>5:
            raise ValueError("Invalid details")
        lines=[]
        for row in details:
            lines.extend(simpleSplit(clean(row),"Helvetica",10,w-100))
        notes=simpleSplit(caveat,"Helvetica",9,w-100)
        status=clean(item["status"])
        if len(status)>24 or len(lines)>23:
            raise ValueError("Invalid content")
        headline=simpleSplit(clean(item["headline"]),"Helvetica-Bold",12,w-100)
        stamp=datetime.fromisoformat(clean(item["when"])).strftime("%d %b %Y %H:%M UTC")
        height=48+16*len(headline)+13*len(lines)+12*len(notes)
        if y-height<65:
            c.showPage()
            y=page()
        example=item["example"]
        box(36,y-height,w-72,height,"#FFF5E8" if example else "#F2F6F7")
        text(48,y-18,title,11,ink,True)
        text(250,y-18,("EXAMPLE" if example else "CASE")+"  /  "+status.replace("_"," ").upper(),8,teal,True)
        text(441,y-18,stamp,8,muted)
        line=y-38
        for row in headline:
            text(48,line,row,12,"#963E1E" if status=="emergency" else teal,True)
            line-=16
        for row in lines:
            text(48,line,row)
            line-=13
        for row in notes:
            text(48,line-2,row,9,muted)
            line-=12
        y-=height+10
    c.save()
    buf.seek(0)
    return buf
