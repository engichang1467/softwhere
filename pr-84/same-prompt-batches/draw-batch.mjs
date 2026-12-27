import fs from "node:fs";
const v=JSON.parse(fs.readFileSync(process.argv[2],"utf8"))
if(!v.synthetic_only||v.accelerator_measured||v.training||v.analytical_design_counts.length!==4)throw Error("Invalid scope")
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
const rows=v.analytical_design_counts;
const fmt=n=>n.toLocaleString("en-US")
let fig=art("How batching changes generation calls","Same question per group   /   13 controls retained   /   One independent identity call per request","CALL COUNTS   /   PROJECTED",({box,tx,line,ink,teal,mut,blue,amber,soft})=>{
const baseline=rows[0].grouped_calls
tx(50,226,"Width",19,600)
tx(192,226,"Calls across four checkpoints",19,600)
tx(950,226,"Total",19,600,ink,"end")
tx(1150,226,"Reduction",19,600,ink,"end")
for (const [i,r] of rows.entries()){
 let parts=Object.entries(r.blocks).map(([n,count])=>[Number(n),count])
 if(parts.reduce((a,b)=>a+b[0]*b[1],0)!==baseline||parts.reduce((a,b)=>a+b[1],0)!==r.grouped_calls)throw Error("Invalid rows")
 let left=190, y=268+i*74
 tx(65,y+9,String(r.width),24,750)
 box(left,y-21,600,38,soft,0)
 for (const [width,n] of parts){
  let w=600*n/baseline
  box(left,y-21,w,38,width===1?blue:teal)
  left+=w
 }
 tx(950,y+6,fmt(r.grouped_calls),21,640,ink,"end")
 tx(1150,y+6,i?(100*(1-r.grouped_calls/baseline)).toFixed(1)+"%":"Baseline",21,650,i?teal:mut,"end")
}
box(190,554,22,16,blue,3);tx(225,569,"Singleton calls",17,600,ink)
box(410,554,22,16,teal,3);tx(445,569,"Multi-row calls",17,600,ink)
box(49,610,1120,90,soft,8)
tx(68,645,"Every width generates the same "+fmt(baseline)+" fresh rows and keeps the previous D outputs and checks.",18,600)
tx(68,675,"A larger call can take longer and use more memory. Only a four-chip comparison can measure wall time.",17,480,mut)
},"These are scheduling counts. The active TPU study still generates one answer at a time. No hardware speedup is claimed.",790)
process.stdout.write(fig)
