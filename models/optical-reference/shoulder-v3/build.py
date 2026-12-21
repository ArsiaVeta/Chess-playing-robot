"""Top reference kit. Local coordinates in mm, all exports oriented for printing.
Run with manifold3d, numpy, trimesh. PCB measurements are nominal.
"""
from pathlib import Path
import math
import manifold3d as m
import numpy as np
import trimesh

M,C=m.Manifold,m.CrossSection
OUT=Path(__file__).parent/'STL'
OUT.mkdir(exist_ok=True)
PITCH=19
T=1.2
CAP_HEIGHT=3   # cap top relative to upper link incl. tape correction
DECK=23        # underside of horizontal flag bridge above mounting pad bottom
ARM=152.6
R=36
X,Y=44.5,0
S=math.hypot(X,Y)
A=math.degrees(math.atan2(Y,X))
def strip(x,y,u,v,w):
    return C.batch_hull([C.circle(w/2,quality=40).translate(p) for p in [(x,y),(u,v)]])
def rect(x,y,w,h,r=0):
    b=C.square((w-2*r,h-2*r)).translate((x-w/2+r,y-h/2+r))
    return b.offset(r,quality=32) if r else b
def slab(s,z,h):
    return s.extrude(h).translate((0,0,z))
def pin(x,y,r,z,h,n=64):
    return M.cylinder(h,r,quality=n).translate((x,y,z))
def export(name,obj):
    assert obj.status()==m.Error.NoError and len(obj.decompose())==1,name
    p=obj.to_mesh()
    a=trimesh.Trimesh(p.vert_properties[:,:3],p.tri_verts)
    a.apply_translation(-a.bounds[0])
    path=OUT/(name+'.stl')
    a.export(path)
    a=trimesh.load_mesh(path)
    assert a.is_volume,name
    print(name,a.extents.round(2),round(a.volume))
def pcb():
    p=slab(rect(0,0,30,14,2),0,6)
    p-=slab(rect(0,0,11.6,11,1),3.2,4)
    for x in [-PITCH/2,PITCH/2]:
        p-=pin(x,0,1.8,-1,9)+pin(x,0,3.38,-1,4,6)
    return p
def lip(radius):
    # blade centred on +X, tangential width 14
    ring=pin(0,0,radius+T/2,0,8,384)-pin(0,0,radius-T/2,-1,10,384)
    return ring ^ slab(rect(radius,0,6,14),-1,10)
pad=pcb()
export('01-elbow-pad-1x',pad)
# E. Printed upside down. Bearing screw runs through the central boss.
h=DECK-CAP_HEIGHT
el=slab(strip(0,0,R,0,16)+C.circle(9.5,quality=64),-3,3)+pin(0,0,9.5,0,h)+lip(R)
el-=pin(0,0,1.8,-4,h+6)
export('02-elbow-1x',el)
# Shoulder. Origin on front shaft. X points toward elbow, Y to side of foot.
# Direct attachment at the two front faces of Z_BASE V10.
D=20
FACE=10.35
GLUE=.15
LOW=D-10
root=FACE+GLUE
beam=rect((root+X+16)/2,0,X+16-root,16,1.3)
sh=slab(beam,D,4)
for sign in (-1,1):
    # Two adhesive lands. Recess the remaining wall, leaving the central slit free.
    sh+=slab(rect(root+2.25,sign*4.9,4.5,6.6),LOW,4.6)
    sh+=slab(rect(root+2.6,sign*4.9,3.8,6.6),LOW,11)
    rib=C.hull_points([(root+4,LOW),(root+4,D+1),(root+14,D+1)])
    sh+=slab(rib,-1.2,2.4).rotate((90,0,0)).translate((0,sign*6,0))
sh-=slab(rect(root+2,0,6,3.2),LOW-1,16)
for x in [X-PITCH/2,X+PITCH/2]:
    sh-=slab(strip(x-1.6,0,x+1.6,0,3.6),D-1,6)
sh-=slab(rect(X,0,11.4,10,1),D-1,6)
flag=slab(rect(37.5,0,19,13,1.5),0,3)+lip(X).translate((0,0,3))
flag-=pin(38.1,0,5,-1,6)
export('03-shoulder-carrier-1x',sh.rotate((180,0,0)))
export('10-shoulder-flag-1x',flag)
for num,t in [(4,1),(5,2)]:
    export(f'0{num}-flag-lift-{t}mm',flag ^ slab(rect(36,0,30,18),0,t))
export('11-PCB-spacer-1mm',pin(0,0,3,0,1)-pin(0,0,1.8,-1,3))
# Z. +Y outward, x=0 on the optical line (34 in the original STL).
# Upright PCB centred 13 above the fixed triangle. Back accessible for nuts.
def zplate():
    p=slab(rect(0,0,31,20,2),0,4)
    p-=slab(rect(0,0,11.6,12,1),-1,6)
    for x in [-9.5,9.5]:
        p-=slab(strip(x-1.6,0,x+1.6,0,3.6),-1,6)
    return p.rotate((90,0,0)).translate((0,64,13))
top=strip(-9,22,8,11.5,7.6)+strip(0,17,0,58,12)+rect(0,60,31,8,2)
zt=slab(top,0,4)+zplate()
export('06-Z-top-1x',zt.mirror((1,0,0)))
# Moving upright. Blade at x=0, fastening flange on one side.
bot=strip(-7,22,7,13.2,8)+strip(0,18,0,90,12)+rect(0,86,17,21,3)
zb=slab(bot,0,4)+slab(rect(3.2,88,5.2,12),3,29)
def cross(y,z):
    return pin(y,z,1.8,-9,18).rotate((90,0,90))
for z in [11,25]:zb-=cross(88,z)
export('07-Z-carriage-1x',zb.mirror((1,0,0)))
# Flat blade thickened outside the opening. Pair of vertical adjustment slots.
blade=slab(rect(83,31,22,54,1),-.6,T)+slab(rect(88,31,12,54,1),-3,3.6)
# Local y,z,x -> x,y,z
for z in [11,25]:blade-=slab(strip(88,z-5,88,z+5,3.6),-4,6)
blade=blade.rotate((90,0,90))
export('08-Z-flag-1x',blade.mirror((1,0,0)).rotate((0,-90,0)))
export('09-PCB-spacer-2mm',pin(0,0,3,0,2)-pin(0,0,1.8,-1,4))

# Conservative rectangular envelopes for a nominal fork, excluding connector and cable.
def fork():
    p=slab(rect(0,0,25,11),-1.6,1.6)+slab(rect(0,0,24.5,6.3),0,3.5)
    for sign in (-1,1):
        p+=slab(rect(sign*4,0,4.9,6.3),3.4,7.4)
    return p
def clear(a,b):
    assert (a^b).volume()<1e-5
e=(pad+fork().translate((0,0,9.6))).translate((R,0,0))
s=sh+fork().rotate((180,0,0)).translate((X,0,D-3.6))
# Guide shaft and nominal 44 mm boss
clear(s,pin(0,0,4,-10,100)+pin(0,0,22,0,9.5))
def other_axis(obj):
    return obj.mirror((1,0,0)).translate((ARM,0,0))
for i in range(-180,181):
    cap=el.rotate((180,0,i)).translate((0,0,DECK))
    clear(cap,e+other_axis(flag))
    if abs(i)<=90:
        arm=(flag+other_axis(e)).rotate((0,0,i))
        clear(arm,s)
for offset in [-.5,0,.5]:
    clear(flag.rotate((0,0,0)),s.translate((0,0,offset)))
zfork=fork().rotate((-90,0,0)).translate((0,67.6,13))
for height in range(30,81):
    clear(zt+zfork,(zb+blade).translate((0,0,-height)))
print('Nominal motion checks passed')

# One build plate including height adjustment shims. Use instead of separate parts.
parts=[]
def put(n,x,y,turn=False):
    a=trimesh.load_mesh(next(OUT.glob('%02d-*.stl'%n)))
    if turn:
        a.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2,[0,0,1]))
    a.apply_translation([x,y,0]-a.bounds[0])
    for b in parts:
        assert np.any((a.bounds[0,:2]>=b.bounds[1,:2]+2.9) |
                      (b.bounds[0,:2]>=a.bounds[1,:2]+2.9)),n
    parts.append(a)
put(3,0,0)
put(10,55,0)
put(4,0,20)
put(5,23,20)
for i in range(8):
    put(9 if i<6 else 11,47+i%4*10,20+i//4*10)
patch=trimesh.util.concatenate(parts)
patch.export(OUT.parent/'shoulder-only.stl')
assert trimesh.load_mesh(OUT.parent/'shoulder-only.stl').is_volume
put(7,0,42,True)
put(6,0,69,True)
put(8,63,69)
put(2,63,96)
put(1,90,0)
for i in range(4):put(9,94+i*9,26)
tray=trimesh.util.concatenate(parts)
tray.export(OUT.parent/'all-in-one.stl')
assert trimesh.load_mesh(OUT.parent/'all-in-one.stl').is_volume
print('Plate',tray.extents,len(parts))
