const INK = "#46584b", GRID = "#dce3d9", FOREST = "#285541";
const PALETTE = ["#d3e0d2","#b7cbb9","#8bab93","#628e71","#3c6b53"];
const number = new Intl.NumberFormat("en-US",{notation:"compact",maximumFractionDigits:1});

function common(canvas, paint) {
  const render = () => {
    if (!canvas.isConnected) { observer.disconnect(); return; }
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const d = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(w*d);
    canvas.height = Math.round(h*d);
    const ctx = canvas.getContext("2d");
    ctx.scale(d,d);
    ctx.font = "12px Segoe UI, Arial, sans-serif";
    ctx.fillStyle = INK;
    paint(ctx,w,h);
  };
  const observer = new ResizeObserver(render);
  observer.observe(canvas);
  render();
}

const tick = (value, kind) => {
  if (kind === "usd") return "$" + number.format(value);
  if (kind === "percent") return value.toFixed(1) + "%";
  return value >= 100 ? number.format(value) : Number(value.toFixed(3)).toString();
};

function path(ctx, points, color) {
  ctx.beginPath();
  points.forEach(([x,y],i) => { if (i) ctx.lineTo(x,y); else ctx.moveTo(x,y); });
  ctx.strokeStyle = color;
  ctx.stroke();
}

function plot(ctx,w,h,lo,hi,kind,xlabels) {
  const left=60, right=w-17, top=18, bottom=h-29;
  const y = v => bottom-(v-lo)/(hi-lo)*(bottom-top);
  const x = i => xlabels.length === 1 ? (left+right)/2 : left+i/Math.max(xlabels.length-1,1)*(right-left);
  ctx.textBaseline="middle";
  ctx.textAlign="right";
  for(let n=0;n<=4;n++){
    const v=lo+(hi-lo)*n/4, at=y(v);
    path(ctx,[[left,at],[right,at]],GRID);
    ctx.fillText(tick(v,kind),left-7,at);
  }
  ctx.textBaseline="top";
  const step=Math.max(1,Math.ceil((xlabels.length-1)/Math.max(2, Math.floor(w/74))));
  ctx.textAlign="center";
  for(let i=0;i<xlabels.length;i++) if (i%step===0 || (i===xlabels.length-1 && i%step>1)) {
    const label=String(xlabels[i]), half=ctx.measureText(label).width/2;
    ctx.fillText(label,Math.max(half+2,Math.min(w-half-2,x(i))),bottom+9);
  }
  return {x,y,left,right,top,bottom};
}

export function drawLines(canvas, labels, series, kind){
  common(canvas,(ctx,w,h)=>{
    const values=series.flatMap(s=>s.values).filter(Number.isFinite);
    if (!values.length) return;
    const min=Math.min(...values),max=Math.max(...values);
    const pad=Math.max((max-min)*.12,kind==="usd" ? 10000 : .001);
    const {x,y}=plot(ctx,w,h,Math.max(0,min-pad),max+pad,kind,labels);
    for(const s of series){
      const points=s.values.map((v,i)=>[x(i),y(v)]), color=s.color||FOREST;
      ctx.lineWidth=2;
      path(ctx,points,color);
      ctx.fillStyle=color;
      for(const [u,v] of points){ctx.beginPath();ctx.arc(u,v,3,0,Math.PI*2);ctx.fill();}
    }
  });
}

export function drawBars(canvas, rows, kind) {
  const data=rows.filter(([,v])=>Number.isFinite(v));
  common(canvas,(ctx,w,h)=>{
    if (!data.length) return;
    const left=Math.min(172,w*.44), right=w-67;
    const min=Math.min(0,...data.map(([,v])=>v)), max=Math.max(.000001,...data.map(([,v])=>v));
    const size=(h-18)/data.length;
    const x=v=>left+(v-min)/(max-min)*Math.max(right-left,20);
    path(ctx,[[x(0),7],[x(0),h-12]],GRID);
    data.forEach(([label,value],i)=>{
      const y=11+i*size;
      ctx.textBaseline="middle";
      ctx.textAlign="right";
      ctx.fillStyle=INK;
      let txt=label;
      while(txt.length>2 && ctx.measureText(txt).width>left-11) txt=txt.slice(0,-2)+"…";
      ctx.fillText(txt,left-7,y+size*.37);
      ctx.fillStyle=i===0?FOREST:"#7c9c86";
      ctx.fillRect(Math.min(x(0),x(value)),y+2,Math.max(1,Math.abs(x(value)-x(0))),Math.max(6,size*.56));
      ctx.textAlign="left";
      ctx.fillStyle=INK;
      ctx.fillText(tick(value,kind),Math.max(x(0),x(value))+6,y+size*.37);
    });
  });
}

export function drawScatter(canvas, points) {
  common(canvas,(ctx,w,h)=>{
    if(!points.length) return;
    const ymax=Math.max(...points.map(p=>p[1])), ymin=Math.min(...points.map(p=>p[1]));
    const xrange=Math.max(...points.map(p=>p[0]))*1.03;
    const axis=plot(ctx,w,h,Math.max(0,ymin-.006),ymax+.006,"number",
      [0,xrange/3,xrange*2/3,xrange].map(x=>Math.round(x)+" ms"));
    for(const [latency,error,frontier] of points){
      const x=axis.left+latency/xrange*(axis.right-axis.left), y=axis.y(error);
      ctx.beginPath();ctx.arc(x,y,frontier?5:4,0,Math.PI*2);
      ctx.fillStyle=frontier?FOREST:"#9aab9d";ctx.fill();
    }
  });
}

export function drawMap(canvas, geo, records) {
  const polygon = geo.features.flatMap(f => {
    const coords=f.geometry.type==="Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates;
    return coords.map(rings=>({rings,name:f.properties.BoroName.toLowerCase().replaceAll(" ","_")}));
  });
  const coords=polygon.flatMap(x=>x.rings.flat());
  const bounds=coords.reduce(([a,b,c,d],[x,y])=>[Math.min(a,x),Math.min(b,y),Math.max(c,x),Math.max(d,y)],
    [Infinity,Infinity,-Infinity,-Infinity]);
  const sorted=[...records].sort((a,b)=>a.median_usd-b.median_usd);
  // Place each name at the centre of that borough's largest shape.
  const shape=ring=>{
    let area=0,x=0,y=0;
    const [ox,oy]=ring[0];
    ring.forEach(([px,py],i)=>{
      const [qx,qy]=ring[(i+1)%ring.length];
      const ax=px-ox,ay=py-oy,bx=qx-ox,by=qy-oy,cross=ax*by-bx*ay;
      area+=cross;x+=(ax+bx)*cross;y+=(ay+by)*cross;
    });
    return {area:Math.abs(area),x:ox+x/(3*area),y:oy+y/(3*area)};
  };
  const labels=geo.features.map(f=>{
    const parts=f.geometry.type==="Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates;
    const main=parts.map(rings=>shape(rings[0])).sort((a,b)=>b.area-a.area)[0];
    return [f.properties.BoroName,main.x,main.y];
  });
  common(canvas,(ctx,w,h)=>{
    const [x1,y1,x2,y2]=bounds, cos=.76;
    const factor=Math.min((w-30)/(x2-x1)/cos,(h-18)/(y2-y1));
    const transform=([x,y])=>[(w-factor*(x2-x1)*cos)/2+(x-x1)*factor*cos,
      (h-factor*(y2-y1))/2+(y2-y)*factor];
    for(const item of polygon){
      const index=sorted.findIndex(r=>r.borough_name===item.name);
      ctx.fillStyle=index===-1?"#d9dcd6":PALETTE[index];
      ctx.strokeStyle="#fffefa";
      ctx.lineWidth=1.2;
      ctx.beginPath();
      for(const ring of item.rings){
        ring.map(transform).forEach(([x,y],i)=>{if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);});
        ctx.closePath();
      }
      ctx.fill("evenodd");
      ctx.stroke();
    }
    ctx.textBaseline="middle";ctx.textAlign="center";ctx.font="600 12px Segoe UI, Arial, sans-serif";
    ctx.lineWidth=3;ctx.strokeStyle="#fffefa";ctx.fillStyle="#20362a";
    for(const [label,lng,lat] of labels){const [x,y]=transform([lng,lat]);ctx.strokeText(label,x,y);ctx.fillText(label,x,y);}
  });
}
