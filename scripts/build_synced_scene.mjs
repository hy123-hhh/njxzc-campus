/** Cloud build: serialize the same primitive surfaces that drive the offline renderer. */
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {createContext,runInContext} from 'node:vm';
import {createHash} from 'node:crypto';
import {Vector2,ShapeUtils} from '../vendor/three/three.module.js';

const root=new URL('../',import.meta.url);
const path=n=>new URL(n,root);
const read=n=>readFileSync(path(n),'utf8');
const json=n=>JSON.parse(read(n));
const offline=read('docs/离线预览.html').replace(/\r\n/g,'\n');
const shared=offline.match(/<script>([\s\S]*?)<\/script>/)?.[1];
const photo=offline.match(/MODEL_GROUND\.src='data:image\/jpeg;base64,([^']+)'/)?.[1];
const ground=Buffer.from(photo,'base64');
const original=Buffer.from(offline.match(/id="planimg" src="data:image\/jpeg;base64,([^"]+)"/)[1],'base64');
const controls=new Map();
const canvas=new Proxy({}, {get(_,key){if(key==='measureText')return s=>({width:String(s).length*7});if(key==='createLinearGradient')return ()=>({addColorStop(){}});return ()=>{};}});
const element=k=>({id:k,src:'data:image/jpeg;base64,AA',value:'',checked:true,width:1400,height:920,options:[],style:{},addEventListener(){},getContext:()=>canvas,add(o){this.options.push(o);if(this.options.length===1)this.value=o.value;},remove(i){this.options.splice(i,1);}});
const doc={getElementById(k){if(!controls.has(k))controls.set(k,element(k));return controls.get(k);},createElement:element};
const sandbox=createContext({document:doc,window:{addEventListener(){}},Image:function(){this.complete=false;},Option:function(t,v){this.text=t;this.value=String(v);},performance:{now:()=>0},requestAnimationFrame:()=>0,console});
{const anchor='order.forEach(o=>o.f());';if(!shared.includes(anchor))throw Error('renderer anchor changed');runInContext(shared.replace(anchor,'globalThis.captureDrawRec=drawRec;'+anchor),sandbox,{timeout:8000});}
const scene=runInContext(`(()=>{
 let env=[],building=[],bucket=env;
 poly3=(points,fill,stroke,bias)=>{if(typeof fill==='string'&&!fill.startsWith('rgba'))bucket.push({points,fill,bias});};
 closedStroke=(P,col,w,y=.55)=>{
   const colors=col.startsWith('rgba')?'#c9b2a4':col;
   linePlan([...P,P[0]],.54,colors,y);
 };
 sc=3.15;ang=0;
 drawCentralGarden();trialRoadMass();drawWestEntrance();modelGateIsland();drawFields();
 for(const r of DATA.filter(r=>r.c==='water')){
  poly3(terrainCorners(r.p,1.05).map(([x,z])=>[x,.14,z]),mat.waterDeep);
 }
 modelShoreRim();
 const pref=DATA.filter(r=>r.c==='building');
 for(const [i,r] of pref.entries()){
   const p=r.p,cx=p.reduce((s,q)=>s+q[0],0)/p.length,cz=p.reduce((s,q)=>s+q[1],0)/p.length;
   bucket=[];captureDrawRec(r);
   building.push({points:p,faces:bucket,height:trialEave(cx,cz,p)});
 }
 return {building,env,trees:TREES};
})()`,sandbox,{timeout:25000});

const records=json('data/outlines.json').polygons.filter(p=>p.class==='building');
if(records.length!==111||scene.building.length!==records.length)throw Error('building count changed');
const pointKey=p=>JSON.stringify(p.map(q=>q.join(',')).sort());
const identities=new Map(records.map(p=>[pointKey(p.points),p]));
const rgb=s=>{
 if(/^#[\da-f]{6}$/i.test(s))return [1,3,5].map(i=>parseInt(s.slice(i,i+2),16));
 if(s.startsWith('rgb('))return s.slice(4,-1).split(',').map(Number);
 throw Error('unrecognized '+s);
};
const color=s=>rgb(s).map(a=>{const n=a/255;return n<=.04045?n/12.92:((n+.055)/1.055)**2.4;});
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const subtract=(a,b)=>a.map((v,i)=>v-b[i]);
const normalize=v=>{const L=Math.hypot(...v);return v.map(a=>a/(L||1));};
const mesh=()=>({pos:[],normal:[],colors:[],uv:[]});
function face(m,P,fill){
 if(P.length<3)return;
 const normal=P.reduce((n,a,i)=>{const v=cross(a,P[(i+1)%P.length]);return n.map((x,k)=>x+v[k]);},[0,0,0]);
 if(Math.hypot(...normal)<1e-6)return;
 const axis=[0,1,2].sort((a,b)=>Math.abs(normal[b])-Math.abs(normal[a]))[0];
 const [i,j]=[0,1,2].filter(k=>k!==axis);
 const signed=P.reduce((a,p,k)=>{const q=P[(k+1)%P.length];return a+p[i]*q[j]-p[j]*q[i];},0);
 if(Math.abs(signed)<1e-7)return;
 const points=P.map(a=>new Vector2(a[i],a[j]));
 const rgb=color(fill);
 for(const t of ShapeUtils.triangulateShape(points,[])){
  let [a,b,c]=t.map(i=>P[i]);
  let norm=normalize(cross(subtract(b,a),subtract(c,a)));
  let desired=normal;
  if(axis===1&&normal[1]<0)desired=normal.map(a=>-a);
  if(norm.reduce((r,a,i)=>r+a*desired[i],0)<0){[b,c]=[c,b];norm=norm.map(a=>-a);}
  for(const p of [a,b,c]){m.pos.push(...p);m.normal.push(...norm);m.colors.push(...rgb);}
 }
}
function build(source,flavor){
 const env=mesh();
 const colored=flavor==='textured';
 for(const f of source.env)face(env,f.points,colored?f.fill:'#979f99');
 const arbors=mesh();
 const crown=['#4e5e39','#53603b','#3f5034','#5b663d','#8b7544'];
 function cyl(m,x,z,y,Y,r,R,sides,fill){
  const ring=(r,y)=>Array.from({length:sides},(_,i)=>{const a=i*Math.PI*2/sides;return [x+r*Math.cos(a),y,z+r*Math.sin(a)];});
  const a=ring(r,y),b=ring(R,Y);
  for(let i=0;i<sides;i++){const k=(i+1)%sides;face(m,[a[i],b[i],b[k],a[k]],fill);}
  face(m,b,fill);
 }
 if(flavor!=='layout')for(const t of source.trees){
  const i=Math.abs(Math.floor(t.x*7+t.z*3));
  const c=colored?crown[i%13===12?4:i%4]:'#808f83';
  cyl(arbors,t.x,t.z,.1,t.h*.62,t.r*.13,t.r*.10,4,'#6b5140');
  cyl(arbors,t.x,t.z,t.h*.46,t.h*.72,t.r*.54,t.r*.88,7,c);
  cyl(arbors,t.x-.12,t.z+.18,t.h*.72,t.h,t.r*.88,t.r*.30,7,c);
 }
 const byId=new Map();
 for(const b of source.building){
  const meta=identities.get(pointKey(b.points));if(!meta||!meta.id)throw Error('unmatched building');
  const id=meta.id.replace(/^(building_025[a-dg-j])[1-4]$/,'$1');
  const m=byId.get(id)||mesh(); byId.set(id,m);
  for(const f of b.faces)face(m,f.points,colored?f.fill:'#c0c5c0');
 }
 const slab=mesh();
 const w=900/1.81,d=1197.5/1.81;
 const floor=[[-w,0,-d],[w,0,-d],[w,0,d],[-w,0,d]];
 face(slab,floor,'#617054');
 for(let i=0;i<slab.pos.length;i+=3){slab.uv.push((slab.pos[i]+w)/(2*w),(slab.pos[i+2]+d)/(2*d));}
 const raw=[], views=[], accessors=[], nodes=[], meshes=[];
 let end=0;
 function view(bytes,target){
  const offset=end;raw.push(bytes);end+=bytes.length;
  const pad=(4-end%4)%4;if(pad){raw.push(Buffer.alloc(pad));end+=pad;}
  return views.push({buffer:0,byteOffset:offset,byteLength:bytes.length,...(target?{target}:{})})-1;
 }
 function access(values,type,withBounds=false){
  // Explicit little-endian float components matching glTF validation rules.
  const bytes=Buffer.alloc(values.length*4);values.forEach((v,i)=>bytes.writeFloatLE(v,i*4));
  const item={bufferView:view(bytes,34962),componentType:5126,count:values.length/(type==='VEC3'?3:2),type};
  if(withBounds){
   item.min=[Infinity,Infinity,Infinity]; item.max=[-Infinity,-Infinity,-Infinity];
   for(let i=0;i<values.length;i++){const j=i%3;item.min[j]=Math.min(item.min[j],values[i]);item.max[j]=Math.max(item.max[j],values[i]);}
  }
  return accessors.push(item)-1;
 }
 function put(m,name,mat,extras){
  if(!m.pos.length)return;
  const attributes={POSITION:access(m.pos,'VEC3',true),NORMAL:access(m.normal,'VEC3')};
  if(m.uv.length)attributes.TEXCOORD_0=access(m.uv,'VEC2');
  else attributes.COLOR_0=access(m.colors,'VEC3');
  const mi=meshes.push({name,primitives:[{attributes,material:mat,mode:4}]})-1;
  nodes.push({name,mesh:mi,...(extras?{extras}:{})});
 }
 put(slab,'规划图地面',1,{campus_fixed:true});
 put(env,'场地与水岸',0,{campus_fixed:true});
 put(arbors,'树木',0,{campus_fixed:true});
 for(const [id,m] of byId)put(m,id,0,{building_id:id});
 const cacheTag=createHash('sha256').update(offline).digest('hex').slice(0,12);
 const out={asset:{version:'2.0',generator:'campus-shared-scene-v1',extras:{source:cacheTag,flavor}},
  scene:0,scenes:[{nodes:nodes.map((_,i)=>i)}],nodes,meshes,bufferViews:views,accessors,
  materials:[{name:'scene_vertex',doubleSided:true,pbrMetallicRoughness:{metallicFactor:0,roughnessFactor:.86}},
   {name:'ground',doubleSided:true,pbrMetallicRoughness:{metallicFactor:0,roughnessFactor:1,baseColorTexture:{index:0}}}],
  images:[{bufferView:view(colored?ground:original),mimeType:'image/jpeg'}],textures:[{source:0}],buffers:[]};
 out.buffers=[{byteLength:end}];
 let j=Buffer.from(JSON.stringify(out));j=Buffer.concat([j,Buffer.alloc((4-j.length%4)%4,32)]);
 const header=Buffer.alloc(12),jh=Buffer.alloc(8),bh=Buffer.alloc(8);
 header.write('glTF');header.writeUInt32LE(2,4);header.writeUInt32LE(28+j.length+end,8);
 jh.writeUInt32LE(j.length);jh.write('JSON',4);bh.writeUInt32LE(end);bh.write('BIN\0',4);
 const file=Buffer.concat([header,jh,j,bh,...raw]);
 writeFileSync(path('models/campus_'+flavor+'.glb'),file);
 return {bytes:file.length,surfaces:source.env.length,building_ids:byId.size,source:cacheTag,checksum:createHash('sha256').update(file).digest('hex')};
}
mkdirSync(path('models'),{recursive:true});
const report=Object.fromEntries(['textured','geometry','layout'].map(flavor=>[flavor,build(scene,flavor)]));
writeFileSync(path('models/synced_scene_report.json'),JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify(report,null,2));
