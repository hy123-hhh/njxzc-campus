"""Verify GLB container bounds, shared source, building IDs and both athletics surfaces."""
import hashlib,json,math,struct
from pathlib import Path

root=Path(__file__).resolve().parent.parent
def read(n):return json.loads((root/n).read_text(encoding="utf8"))
report=read("models/synced_scene_report.json")
tag=hashlib.sha256((root/"docs/离线预览.html").read_bytes().replace(b"\r\n",b"\n")).hexdigest()[:12]
dorms=read("data/dorm_shapes.json")["buildings"]
ids=None
for key,row in report.items():
 b=(root/f"models/campus_{key}.glb").read_bytes()
 assert hashlib.sha256(b).hexdigest()==row["checksum"]
 magic,v,sz,jlen,jtag=struct.unpack_from("<4sIII4s",b)
 assert (magic,v,sz,jtag)==(b"glTF",2,len(b),b"JSON")
 d=json.loads(b[20:20+jlen])
 blen,btag=struct.unpack_from("<I4s",b,20+jlen)
 assert btag==b"BIN\x00" and blen==d["buffers"][0]["byteLength"]==len(b)-28-jlen
 assert d["asset"]["extras"]=={"source":tag,"flavor":key}
 ns={n.get("extras",{}).get("building_id") for n in d["nodes"]}-{None}
 assert len(ns)==87 and set(dorms)<=ns and (ids is None or ids==ns)
 ids=ns
 for view in d["bufferViews"]:
  assert view["byteOffset"]%4==0 and view["byteOffset"]+view["byteLength"]<=blen
 env=next(n for n in d["nodes"] if n["name"]=="场地与水岸")
 acc=d["accessors"][d["meshes"][env["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
 posview=d["bufferViews"][acc["bufferView"]]
 pts=struct.iter_unpack("<fff",b[28+jlen+posview["byteOffset"]:28+jlen+posview["byteOffset"]+posview["byteLength"]])
 bd=[(x,y,z) for x,y,z in pts if .25<y<.60]
 for x,zN,zS in [(1028,1826,2100),(1423,178,455)]:
  for z in [zN,zS]:
   xx,zz=(x-900)/1.81,(z-1197.5)/1.81
   assert any(math.hypot(xx-a,zz-c)<.30 for a,_,c in bd),(key,x,z)
 print(f'[ok] {key} · {row["bytes"]:,} 字节 · 87 个可选建筑 ID · 南北跑道外轮廓一致')
