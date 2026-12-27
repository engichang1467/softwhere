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
const d=JSON.parse(fs.readFileSync(process.argv[2],'utf8'))
if(d.accelerator_measured!==false || d.groups.length!==4 || d.paired_windows!==720)throw Error('Unexpected evidence')
const main='When does reusing a visual projection save time?'
const sub='Single cross-attention layer   /   K72   /   Synthetic inputs   /   FP32   /   One CPU thread'
const svg=art(main,sub,'ENGINEERING TEST    /    CPU ONLY',({tx,box,line,dot,ink,mut,teal,blue,light,soft,amber})=>{
const lo=0.75,hi=Math.max(2.5,...d.groups.map(g=>Math.ceil(g.hi*4)/4))
const scale=v=>228+667*(v-lo)/(hi-lo)
tx(53,225,'Forward calls',19,700)
tx(230,225,'Native time ÷ time with reuse',19,700)
tx(955,225,'Median',18,700,ink,'middle');tx(1155,225,'Wins',19,700,ink,'end')
for(let x=1;x<=hi;x+=.5){
 const a=scale(x)
 line(a,247,a,548,x===1?amber:light,x===1?2:1)
 tx(a,575,x.toFixed(1)+'×',17,600,x===1?amber:mut,'middle')
}
for(let [i,g] of d.groups.entries()){
 const y=280+i*76
 tx(57,y+7,g.steps+' call'+(i?'s':''),21,700)
 line(scale(g.lo),y,scale(g.hi),y,i?teal:amber,6)
 for(let x of [g.lo,g.hi])line(scale(x),y-7,scale(x),y+7,i?teal:amber,2)
 dot(scale(g.mid),y,i?teal:amber,8)
 tx(957,y+6,g.mid.toFixed(3)+'×',19,700,i?teal:amber,'middle')
 tx(1155,y+6,g.wins+' / '+g.total,18,600,ink,'end')
}
box(50,606,1120,99,soft,8)
tx(71,637,'Dots show the median of six paired timing ratios per row. Lines span the observed range.',18,600)
tx(71,664,'Each ratio summarizes 30 balanced trials at one prompt length and seed. A win means reuse was faster.',17,400,mut)
tx(71,689,'Prompts of 32, 64 and 128 tokens · Seeds 42 and 43 · Every timed attention output matched bit for bit.',17,400,mut)
},'These timings cover one component. TPU speed, full decoder parity on trained weights and overall wall time remain unmeasured.',800)
process.stdout.write(svg)
