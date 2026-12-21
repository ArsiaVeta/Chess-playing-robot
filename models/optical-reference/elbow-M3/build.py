"""Upper elbow carrier. Millimetres, local +X toward shoulder, +Z up."""
from pathlib import Path
import sys
import manifold3d as m
import numpy as np
import trimesh
M,C=m.Manifold,m.CrossSection
out=Path(__file__).parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else out.parents[1]/'Pybot stlfiles'
def read(p):
 a=trimesh.load_mesh(p)
 return M(m.Mesh(np.ascontiguousarray(a.vertices,'f'),np.ascontiguousarray(a.faces,'uint32')))
arm=read(src/'longtopshank1.stl').translate((-78.25,-12.25,0)).rotate((0,180,0))
# Ribbed face upwards. Datum is 8.4 above the joint between shanks.
arm=arm.rotate((180,0,0)).translate((0,0,-8.4))
bottom=read(src/'longbottomshank1.stl').translate((-.245,-97.94,-28.8-8.4)).rotate((0,0,90))
def disc(x,y,r,n=60):return C.circle(r,quality=n).translate((x,y))
def pin(x,y,r,z,h,n=60):return M.cylinder(h,r,quality=n).translate((x,y,z))
def rect(x,y,w,d,r=0):
 a=C.square((w-2*r,d-2*r),center=True).translate((x,y))
 return a.offset(r,quality=32) if r else a
def slab(a,z,h):return a.extrude(h).translate((0,0,z))
def box(x,y,w,d,z,h):return slab(rect(x,y,w,d),z,h)
def nut(x,y,z):return pin(x,y,3.18,z,2.4,6)-pin(x,y,1.51,z-.1,3)
holes=(37.63,65.85)
pcbholes=(26.5,45.5)
ties=((25,-8.6),(42,8.6))
# Separate cap gives screwdriver access over both shoulder holes.
base=slab(rect(34,0,31,24,3)+rect(55,0,26,22,3)+disc(65.85,0,4.4),0,6)
base-=pin(23.4,0,4.35,-1,4.4)
base-=slab(rect(55.2,0,11.8,13,1),-1,8)
for x in holes:
 base-=pin(x,0,1.65,-1,9)+pin(x,0,3.3,2.6,5)
deck=slab(rect(33.9,0,30.6,24,3),6,3.6)
deck-=slab(rect(36,0,11.8,10,1),6.8,5)
for x in pcbholes:
 deck+=pin(x,0,3,9.59,2.01)
 deck-=pin(x,0,1.65,5,10)+pin(x,0,3.38,5,3.7,6)
for x,y in ties:
 base-=pin(x,y,1.65,-1,10)+pin(x,y,3.38,-1,3.7,6)
 deck-=pin(x,y,1.65,5,10)
shim=pin(0,0,8.8,3,3)-pin(0,0,1.65,2,5)
board=box(40,0,33,10,11.6,1)+box(54,0,5,10,5.6,6)
board+=box(36,0,24.5,6.3,12.6,3.5)
for y in [-4,4]:board+=box(36+y,0,4.9,6.3,16,7.4)
hardware=M()
for x in pcbholes:
 board-=pin(x,0,1.68,11,7)
 hardware+=pin(x,0,1.5,6.1,10)+pin(x,0,2.75,16.1,2)+nut(x,0,6.3)
for x,y in ties:
 hardware+=pin(x,y,1.5,0,9.6)+pin(x,y,2.85,9.6,2)+nut(x,y,.3)
bolts=M()
for x in holes:
 bolts+=pin(x,0,1.5,-35,37.6)+pin(x,0,2.8,2.6,3)
# Two bearing lands only. Avoid the trapezoid, the near bolt and the ribs.
# The shallow recess over each countersink prevents a plug locking into it.
oldbase=base
feet=[]
for x,w in zip(holes,(7.5,7.6)):
 pad=slab(rect(x,0,w,14,1.6),-4.4,4.4)
 pad-=arm
 pad-=pin(x,0,3.55,-4.6,1.55 if x==holes[0] else .55)
 pad-=pin(x,0,1.65,-5,6)
 feet.append(pad)
 base+=pad
flag=read(next((out.parent/'shoulder-v3/STL').glob('02-*.stl'))).translate((-9.5,-9.5,0)).rotate((180,0,0)).translate((0,0,29))
def clear(a,b):
 v=(a^b).volume()
 assert abs(v)<.001,v
def export(obj,path):
 assert len(obj.decompose())==1
 data=obj.to_mesh()
 a=trimesh.Trimesh(data.vert_properties[:,:3],data.tri_verts)
 a.apply_translation(-a.bounds[0])
 a.export(path)
 assert trimesh.load_mesh(path).is_volume and len(read(path).decompose())==1
 return a
if __name__=='__main__':
 objs=[base,deck,arm,bolts,board,hardware]
 for i,obj in enumerate(objs):
  for j,other in enumerate(objs[:i]):
   if (obj^other).volume()>.001:print('overlap',i,j,(obj^other).volume())
   clear(obj,other)
 plug=box(54,0,7,11,-8,13.6)
 clear(plug,base+arm+deck)
 for x in holes:clear(pin(x,0,1.5,-7,7),arm)
 clear(arm,bottom)
 clear(bottom,base+bolts+hardware+plug)
 clear(pin(23.4,0,3.55,-4,5),base)
 for foot in feet:
  assert (foot.translate((0,0,-.01))^arm).volume()>.3
  clear(foot,bolts)
  assert len(foot.decompose())==1
 adapters=[]
 for foot,label in zip(feet,['04-near','05-far']):
  t=export(foot.rotate((180,0,0)),out/(label+'.stl'))
  if adapters:t.apply_translation([14,0,0])
  adapters.append(t)
 trimesh.util.concatenate(adapters).export(out/'retrofit.stl')
 fixed=base+deck+bolts+board+hardware
 for deg in range(360):clear(fixed,flag.rotate((0,0,deg))+shim)
 meshes=[]
 for obj,label in [(base.rotate((180,0,0)),'01-base'),(deck,'02-sensor'),(shim,'03-shim')]:
  a=export(obj,out/(label+'.stl'))
  a.apply_translation([0,meshes[-1].bounds[1,1]+4 if meshes else 0,0])
  meshes.append(a)
 tray=trimesh.util.concatenate(meshes)
 path=out/'elbow-M3.stl'
 tray.export(path)
 assert len(read(path).decompose())==3 and trimesh.load_mesh(path).is_volume
 print('OK',tray.extents)
