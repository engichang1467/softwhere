// Offline figure from the registered prefix and matching hardware telemetry.
// No sample values enter via source code or command arguments.
import fs from 'node:fs';
const art=(title,subtitle,chartlabel,fn,foot,pageH=760)=>{
let pts=[],W=1220,ink="#102B39",mut="#456171",teal="#00695E",blue="#254D94",soft="#EFF4F7",amber="#9F451E",light="#D8E4E8"
const esc=x=>String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;")
const tx=(x,y,s,size=20,style=400,color=ink,anchor="start")=>{if(!Number.isFinite(x+y))throw Error('coordinate');pts.push('<text x="'+x+'" y="'+y+'" font-weight="'+style+'" font-size="'+size+'" text-anchor="'+anchor+'" fill="'+color+'">'+esc(s)+'</text>')}
const box=(x,y,w,h,color,r=0)=>{if(!Number.isFinite(x+y+w+h)||Math.min(w,h)<0)throw Error("box");pts.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+color+'" rx="'+r+'"/>')}
const line=(x,y,u,v,c=light,stroke=1)=>{pts.push('<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+stroke+'"/>')}
const dot=(x,y,c=teal,r=5)=>{pts.push('<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>')}
const path=(d,c=teal,w=2)=>pts.push('<path d="'+d+'" stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round" fill="none"/>')
box(0,0,W,pageH,"#FFFFFF");box(0,0,9,pageH,teal);tx(48,49,"SOFTWHERE    /    TEXTAWARE",17,700,teal);tx(1170,49,chartlabel,17,700,mut,"end")
tx(46,107,title,37,700);tx(47,145,subtitle,20,400,mut);line(47,177,1172,177)
fn({tx,box,line,dot,path,ink,mut,teal,blue,soft,light,amber})
line(47,pageH-67,1172,pageH-67)
tx(48,pageH-28,foot,16,400,mut)
return '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="'+pageH+'" viewBox="0 0 1220 '+pageH+'" role="img" aria-labelledby="title desc">\n<title id="title">'+esc(title)+'</title>\n<desc id="desc">'+esc(subtitle+' '+foot)+'</desc>\n<g font-family="Arial, Helvetica, sans-serif">\n'+pts.join('\n')+'\n</g>\n</svg>\n'
};
const draw=(s,d)=>{
if(s.receipt_set_sha256!==d.committed_prefix||s.rank_receipts!==d.series.at(-1).rank_receipts||!s.prefix_verified||s.conflicts!==0||s.training_updates!==0)throw Error("scope")
const elapsed=d.series.at(-1).t1;
const units=elapsed>=5400?3600:60;
const total=s.total_receipts;
const fmt=x=>x.toLocaleString('en-US')
const frac=100*s.rank_receipts/total;
const header=fmt(s.rank_receipts)+" of "+fmt(total)+" receipts verified"
const subtitle=fmt(s.outcomes)+" committed condition outcomes     /     "+fmt(s.requests)+" directed requests     /     "+fmt(s.training_updates)+" training updates"
return art(header,subtitle,'K72    /    '+s.snapshot_utc.slice(0,10)+'   '+s.snapshot_utc.slice(11,16)+' UTC',({tx,box,line,dot,path,ink,mut,teal,blue,light,soft,amber})=>{
const left=115,right=1150,g=x=>left+(right-left)*x/elapsed;
function trace(getter,scale,color,w=3){let curve="",pen=false;for(let v of d.series){let value=getter(v);if(value===undefined||value===null){pen=false;continue};curve+=(pen?" L":" M")+g(v.t1).toFixed(2)+" "+scale(value).toFixed(2);pen=true}if(curve)path(curve,color,w)}
const step=Math.max(1,Math.ceil(s.rank_receipts/4)), max=step*4
let ys=q=>455-q/max*185
tx(51,220,'Cumulative rank receipts',23,700)
tx(1151,220,frac.toFixed(2)+'% of receipts',19,700,teal,'end')
for(let j=0;j<=4;j++){let v=step*j,y=ys(v);line(left,y,right,y);tx(94,y+5,fmt(v),16,500,mut,'end')}
trace(v=>v.rank_receipts,ys,teal,4);dot(right,ys(s.rank_receipts),teal,5)
tx(50,512,'Hardware display samples',23,700)
for(const [x,c,str] of [[580,teal,'Duty cycle'],[749,blue,'HBM capacity used'],[1000,amber,'MXU usage']]){line(x,506,x+25,506,c,4);tx(x+35,512,str,16,650,ink)}
let pct=q=>750-q/100*186
for(let j of [0,25,50,75,100]){let y=pct(j);line(left,y,right,y);tx(94,y+6,j+'%',16,500,mut,'end')}
trace(v=>v.duty_pct,pct,teal);trace(v=>v.hbm_pct,pct,blue);trace(v=>v.mxu_pct,pct,amber)
for(let j=0;j<=5;j++){let v=elapsed*j/5;tx(g(v),788,(v/units).toFixed(1),16,450,mut,'middle')}
tx(637,826,"Elapsed time ("+(units===3600?"hours":"minutes")+")",18,600,mut,'middle');
box(50,851,1122,70,soft,6)
tx(71,879,'Each point summarizes a '+d.bin_seconds/60+'-minute window across four ranks. The final window may be shorter.',18,600)
tx(71,905,"Samples come from tpu-top. These values have a different scope from the isolated XProf decoder measurements.",16,400,mut)
},'Progress only. The frozen historical study requires all receipts and a separate CPU verification before accuracy is reported.',1010)
};
if (process.argv.length!==4) throw Error("Usage: node receipts.mjs checkpoint.json display.json");
const [s,d]=process.argv.slice(2).map(p=>JSON.parse(fs.readFileSync(p,"utf8")));
if(s.stage!=="performance_only"||s.snapshot_utc!==d.snapshot_utc||
   d.series.reduce((n,v)=>n+v.samples,0)>s.samples.samples||
   Object.values(s.by_rank).flat().reduce((a,b)=>a+b,0)!==s.rank_receipts||
   s.by_rank["42-B"].length!==4||s.rank_receipts<=0||s.rank_receipts>s.total_receipts||
   !/^[0-9a-f]{64}$/.test(s.registration_sha256))throw Error("invalid sample");
process.stdout.write(draw(s,d));
