"""Generate C and D from V10 frames. Pass the Pybot stlfiles directory as argv[1]."""
from pathlib import Path
import sys
import manifold3d as m
import numpy as np
import trimesh
M,C=m.Manifold,m.CrossSection
out=Path(__file__).parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else out.parents[1]/'Pybot stlfiles'
def load(path):
 a=trimesh.load_mesh(path)
 return M(m.Mesh(np.ascontiguousarray(a.vertices,'f'),np.ascontiguousarray(a.faces,'uint32')))
def frame(n,z):
 return load(next(src.glob(n+'*V10.stl'))).rotate((90,0,0)).rotate((180,0,90)).translate((34,0,z))
T0=frame('TOP_TRIANGLE',51.29999)
B0=frame('Z_BASE',148.79998)
def rect(x,y,w,h,r=0):
 a=C.square((w-2*r,h-2*r),center=True).translate((x,y))
 return a.offset(r,quality=32) if r else a
def slab(a,z,h):return a.extrude(h).translate((0,0,z))
def box(x,y,w,d,z,h,r=0):return slab(rect(x,y,w,d,r),z,h)
def rod(x,y,z,r,h):return M.cylinder(h,r,quality=48).translate((x,y,z))
def rx(x,y,z,r,h):return rod(y,z,x,r,h).rotate((90,0,90))
def ry(x,y,z,r,h):return rod(x,z,-y-h,r,h).rotate((90,0,0))
def slot(x,y,z,l,r,h):return C.batch_hull([C.circle(r,quality=48).translate((x,k)) for k in (z-l/2,z+l/2)]).extrude(h).rotate((90,0,0)).translate((0,y+h,0))
def strip(x,y,u,v,r):
 return C.batch_hull([C.circle(r,quality=48).translate(p) for p in [(x,y),(u,v)]])
def export(p,obj):
 assert obj.status()==m.Error.NoError and len(obj.decompose())==1,p
 a=obj.to_mesh()
 t=trimesh.Trimesh(a.vert_properties[:,:3],a.tri_verts)
 t.apply_translation(-t.bounds[0])
 t.export(p)
 assert trimesh.load_mesh(p).is_volume and len(load(p).decompose())==1,p
 return t
def clear(a,b):
 v=(a^b).volume()
 assert abs(v)<0.001,v
def design(name):
 c=name=='C'
 x=6 if c else 10.8  # rear face of the upright plate
 f=34.5
 ax,ay=(16,20.5) if c else (20.8,23.5)
 # Sensor plate. Centre opening for solder tails
 top=box(x+2,0,4,34,0,24)
 top-=box(x+2,0,6,11,8,11)
 for s in (-1,1):
  y=s*ay
  foot=strip(x+2,s*14,x+2,y,4.5)+strip(x+2,y,ax,y,4.5)
  foot+=rect(x+1,y,2,9)  # square the outer corners at the bed
  top+=slab(foot,0,4)
  top-=rod(ax,y,-1,1.65,7)
  top-=rx(x-1,s*9.5,13.5,1.65,6)
  # Open-ended relief for the connector on either side.
  top-=box(x+2,s*18,6,8,5.5,20)
 # Print on the rear face.
 top=top.trim_by_plane((1,0,0),x)
 # Plate uses the two front mounting ears, nominal 19 pitch.
 # Fork centre assumed 12.5 from short end. Bound connector across full PCB width.
 pcb=box(x+6.5,4,1,33,8.5,10)+box(x+8.75,0,3.5,24.5,10.35,6.3)
 pcb+=box(x+3,18,6,5,8.5,10)
 spacer=rod(0,0,0,3,2)-rod(0,0,-1,1.65,4)
 fixed_screws=M()
 for s in (-1,1):
  pcb+=box(x+14.1,s*4,7.4,4.9,10.35,6.3)
  pcb-=rx(x+5,s*9.5,13.5,1.65,8)
  fixed_screws+=rx(x-3,s*9.5,13.5,1.5,14)+rx(x+10.5,s*9.5,13.5,2.8,2)
  fixed_screws+=rx(x-2.5,s*9.5,13.5,3.2,2.5)
  fixed_screws+=spacer.rotate((0,90,0)).translate((x+4,s*9.5,13.5))
 base=box(26.5,0,24,15,0,5,1.6)
 if not c:
  base-=box(26.5,0,26,4.2,-1,3)
 holes=[(i,s*4.8) for i in (18,28) for s in (-1,1)]
 post=box(f,2.5,7,3.8,4,31)
 base+=post
 heads=M()
 for i,j in holes:
  base-=rod(i,j,-1,1.4,8)
  heads+=rod(i,j,5,2.45,2)
 # Thin leading edge, reinforced slot spine. Flat side rests against post.
 tip=x+12.1
 blade=box((tip+f+3.5)/2,0,f+3.5-tip,1.2,5.25,53)
 blade+=box(f,-1.45,7,3.9,5.25,53)
 bolts=M()
 for h in (17,31):
  blade-=slot(f,-5,h-5,10,1.65,8)
  base-=ry(f,-1,h,1.65,8)
  bolts+=ry(f,-6.5,h,1.5,14)+ry(f,-6.5,h,3,3.1)+ry(f,4.4,h,3.2,2.5)
 return top,base,blade,spacer,pcb,fixed_screws,heads,bolts
def check(name,items):
 top,base,blade,spacer,pcb,hardware,heads,bolts=items
 clear(top,T0);clear(base,B0);clear(base,heads);clear(top,hardware);clear(pcb,hardware)
 clear(base,bolts);clear(bolts,heads)
 x=6 if name=='C' else 10.8
 # Reserve space for plug and lead behind both possible connector positions.
 fixed=top+hardware+T0
 for s in (-1,1):
  module=pcb if s==1 else pcb.mirror((0,1,0))
  plug=box(x-5,s*18,16,7,7.5,12)
  clear(top+hardware+T0,module+plug)
  fixed+=module+plug
 # Bound both motors across their slot travel, including central space.
 # X >= 52 nominal for a 43 mm body. Reserve a further 4 mm forward.
 motors=box(89,0,82,110,-150,240)
 screw=rod(51,0,-150,11,240)
 front=rod(-16,0,-150,10,240)
 for obj in [top,hardware,pcb,base,heads,bolts,blade,plug]:
  clear(obj,motors+screw+front)
 ax,ay=(16,20.5) if name=='C' else (20.8,23.5)
 for y in (-ay,ay):
  # M3 head above the foot, nut below the 2 mm web
  nut=rod(ax,y,-4.40001,3.2,2.4)
  cap=rod(ax,y,4,3.2,3.5)
  clear(nut,T0)
  clear(cap,top+hardware+pcb+plug+plug.mirror((0,1,0)))
  assert (rod(ax,y,-1.9,2,1.8)^T0).volume()>22
  fixed+=nut+cap+rod(ax,y,-6,1.5,10)
 for i in (18,28):
  for j in (-4.8,4.8):
   pilot=rod(i,j,-4,1.25,4)
   assert (pilot-B0).volume()<.001
 # sweep both adjustment endpoints and the intervening range
 for lift in [0,5,10]:
  flag=blade.translate((0,0,lift))
  clear(flag,bolts);clear(flag,base);clear(flag,heads)
  moving=base+heads+bolts+flag
  for gap in range(36,81):
   clear(fixed,moving.translate((0,0,-gap)))
  assert (flag^rx((6 if name=='C' else 10.8)+15,0,57+lift,.3,1)).volume()>0
 print(name,'clearance OK')
def build(name):
 items=design(name)
 check(name,items)
 folder=out/name
 folder.mkdir(exist_ok=True)
 meshes=[]
 fixed=items[0]
 x=6 if name=='C' else 10.8
 fixed=fixed.rotate((0,-90,0)).translate((0,0,-x))
 # First layer must support the window perimeter and the two feet.
 bed=fixed.slice(.01)
 assert len(bed.decompose())==1 and bed.area()>550
 assert (fixed.slice(3.99)-bed).area()<.001
 print(name,'bed contact mm²',bed.area())
 for label,obj in zip(['01-fixed','02-carriage','03-flag','04-spacer','05-spacer'],[fixed,items[1],items[2].rotate((-90,0,0)),items[3],items[3]]):
  t=export(folder/(label+'.stl'),obj)
  t.apply_translation((0,0 if not meshes else meshes[-1].bounds[1,1]+4,0))
  meshes.append(t)
 pair=trimesh.util.concatenate(meshes[:2 if name=='D' else 3])
 path=out/(name+'-retrofit.stl')
 pair.export(path)
 assert len(load(path).decompose())==(2 if name=='D' else 3) and trimesh.load_mesh(path).is_volume
 tray=trimesh.util.concatenate(meshes)
 assert tray.is_volume
 tray.export(out/(name+'-print.stl'))
 assert len(load(out/(name+'-print.stl')).decompose())==5
 print(name,tray.extents)
if __name__=='__main__':
 for name in 'CD':build(name)
