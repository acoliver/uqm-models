"""Registered Commander portrait material. The caller supplies artwork and detail functions."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from . import daylight as sky
from . import auricle, mentalis, orbital_planes, portrait_grain


def smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)

def register(p):
    x,y,z=p.T;k=2360.55/(2400-z);h=(1625.32-y)*k
    a=x*k*np.interp(h,[-80,0,39,73,100,119],[.92,1,1,1.01,.98,.96])
    a*=1+.046*np.exp(-((h-73)/10)**2-((abs(a)-23)/15)**2)
    b=np.interp(h,[-95,-19,0,39,50,73.8,82,118,140],[-94,-16,0,39.5,49.5,71.5,80,114.5,135])
    return np.c_[131.5+a,145.5+b]

def oval(ax, y, cx, cy, sx, sy):
    return np.exp(-((ax - cx) / sx) ** 4 - ((y - cy) / sy) ** 4)

def g(x,scale):return np.exp(-(x/scale)**2)
def sat(x):return np.clip(x,0,1)

def eye_surface_uv(p, yaw=0.0):
    """Register the eye patch on a spherical orbit, retaining its frontal center."""
    points=np.asarray(p)
    uv=register(points)
    angle=np.radians(np.clip(float(yaw),-90.0,90.0))
    if angle == 0.0:
        return uv
    x,_,z=points.T
    side=np.where(x<0.0,-1.0,1.0)
    center_x=32.0*side
    cross=(x-center_x)*np.cos(angle)+(z-112.0)*np.sin(angle)
    # The exposed iris narrows in profile. Limit the projection to the eye
    # aperture so the registered nose, mouth and jaw stay bound to the mesh.
    aperture=smooth((17-abs(points[:,1]-1625))/8)*smooth((26-abs(x-center_x))/8)
    uv[:,0]+=aperture*(cross-(x-center_x))*(.25+.89*np.sin(angle)**4)
    return uv

def anatomical_eye_uv(p, yaw=0.0):
    """Project the iris over the fixed orbit as the face turns into profile."""
    points=np.asarray(p)
    uv=eye_surface_uv(points,0.0)
    angle=np.radians(np.clip(float(yaw),-90.0,90.0))
    turn=abs(np.sin(angle))
    if turn == 0.0:
        return uv
    x,y,z=points.T
    # Only the eye facing the turn carries the iris around the orbital arc.
    eye_side=-np.sign(angle)
    center_x=32.0*eye_side
    outward=(x-center_x)*eye_side
    # A signed, monotone orbit coordinate avoids folding both sides of the eye
    # onto the same UV strip. The right orbit mirrors the left in model space.
    # Express the forward corneal arc relative to the registered iris of each
    # eye. The back of the orbit and the medial nasal wall retain their own UVs.
    center_u=eye_surface_uv(np.array([[center_x,1625.0,112.0]]),0.0)[0,0]
    offset=np.interp(outward,[-8.,0.,5.,9.,12.,16.,21.,26.],
                     [-7.65,-5.0,-3.5,2.5,8.5,12.5,18.5,26.])
    profile_u=center_u+eye_side*offset
    aperture=smooth((16.-np.abs(y-1625.))/7.)
    aperture*=smooth((26.-outward)/5.)*smooth((outward+8.)/1.)
    aperture*=smooth((z-94.)/5.)*smooth((148.-z)/10.)
    aperture*=smooth((z-112.+1.55*np.maximum(outward,0.))/6.)
    beyond_three_quarter=smooth((abs(np.degrees(angle))-67.5)/12.5)
    weight=aperture*turn**2*beyond_three_quarter
    uv[:,0]+=(profile_u-uv[:,0])*weight
    return uv

@dataclass(frozen=True)
class Expression:
    """Small expression offsets in mesh millimetres and restrained material weights."""
    aperture_increase_mm: float = 0.0
    mouth_corner_lift_mm: float = 0.0
    inner_brow_lowering_mm: float = 0.0
    under_eye_fill: float = 0.0
    chin_moderation: float = 0.0
    engagement: float = 0.


NEUTRAL_EXPRESSION = Expression()
COMMANDER_EXPRESSION = Expression(
    aperture_increase_mm=1.55,
    mouth_corner_lift_mm=1.95,
    inner_brow_lowering_mm=1.25,
    under_eye_fill=0.55,
    chin_moderation=0.30,
)


@dataclass(frozen=True)
class Portrait:
    """Inject detail(points), noise(x,y,z,scale,seed), sample(image,uv) and the two RGB maps."""
    detail: Callable
    noise: Callable
    sample: Callable
    reference: np.ndarray
    low: np.ndarray
    ear: object = None
    expression: Expression = NEUTRAL_EXPRESSION

    chin: mentalis.Form = mentalis.Form()
    planes: orbital_planes.OrbitalPlanes = orbital_planes.OrbitalPlanes()
    grain: float = 0.
    portrait_light: float = 0.
    weathering: float = 0.
    daylight: sky.Light = sky.Light()

    def surface(self,p,n,ao,yaw=0.):
        n, cavity = mentalis.relief(p,n,yaw,self.chin)
        x,y,z=p.T
        a=abs(x)
        broad,mid,pore,fine,spots=self.detail(p)
        light=sat(n@[-.51,.61,.61]);fill=sat(n@[.81,.23,.39])
        edge=sat(n@[-.92,.37,-.20])**3
        grazing=smooth((.34-n[:,2])/.22)
        if self.ear is not None:
            # Concave ear folds also present grazing normals. Keep the
            # silhouette kicker off these sheltered folds, preserving diffuse.
            ear=self.ear
            shelter=smooth((a-ear.inner_x)/7)*smooth((ear.outer_x-a)/5)
            shelter*=smooth((1.65-abs(y-ear.center_y)/ear.y_radius)/.45)
            shelter*=smooth((1.28-abs(z-ear.center_z)/ear.z_radius)/.42)
            grazing*=1.-.84*shelter
        cool=sat(n@[.965,.20,-.13])**3
        facing=sat(n@[-.285,.34,.896])
        lateral=smooth((a-34)/10)*smooth((101-a)/10)
        rim_zone=lateral*smooth((y-1495)/24)*smooth((1665-y)/24)*smooth((z+15)/24)*smooth((125-z)/30)
        face_rim=smooth((y-1492)/38)*smooth((z-18)/54)*smooth((86-a)/17)
        copper_rim=rim_zone*smooth((-x-34)/10)*grazing
        cool_bounce=rim_zone*smooth((x-36)/12)*grazing*face_rim
        warm_edge=edge*grazing*smooth((-x-20)/10)
        diffuse=(.43+.61*light+.197*fill)
        if self.ear is not None:
            face_light=smooth((y-1492)/38)*smooth((z-18)/54)*smooth((86-a)/17)
            softened=.54+.46*light+.17*fill
            diffuse+=.25*face_light*(softened-diffuse)
        body=smooth((1485-y)/90)
        arm=smooth((z-145)/65)*body
        sun=g(y-1410,90)*smooth((a-62)/110)+.8*g(y-1280,55)*smooth((a-126)/80)
        hue=(8*broad+5*mid+5*pore+4.6*fine-6*spots)*(1-.13*body)
        rgb=[158,92,62]+hue[:,None]*[1,.79,.65]+mid[:,None]*[3,-2,-3]
        ear=g(a-85,13)*g(y-1597,36)*g(z-28,34)
        flush=g(a-40,32)*g(y-1598,23)*smooth((z-54)/37)
        rgb+=sun[:,None]*[5,-2,-3]
        rgb+=body[:,None]*[2,1,1]
        rgb+=(ear+.62*flush)[:,None]*[6,-2,-1]
        rgb*=diffuse[:,None]
        shine=(.67*facing**19+.36*facing**58)*(.94+.27*mid+.47*fine+.3*pore)
        shine*=1+sat(g(y-1640,70)*smooth((z-67)/50))*.25-.28*body-.22*arm
        shine*=sat(.90+.3*broad+.3*mid)
        # Preserve the original body response. Grazing cheek normals must not
        # reflect the full blue kicker into the nasal fold.
        transition=smooth((y-1489)/32)
        cheek=g(y-1600,31)*smooth((z-90)/18)*smooth((68-a)/15)
        edge_mix=edge[:,None]*[129,57,24]
        edge_mix+=transition[:,None]*(warm_edge[:,None]*[136,59,22]-edge_mix)
        rgb+=shine[:,None]*[24,22,20]+edge_mix+(cool*(1-.92*cheek))[:,None]*[47,56,73]
        rgb+=copper_rim[:,None]*[48,20,6]+cool_bounce[:,None]*[2,3,4]
        # Broad strip light at camera left, with its falloff following the tangent
        # plane. Restrict the extra bounce to head and cervical surfaces.
        wrap=smooth((y-1492)/28)*smooth((-x-31)/17)*smooth((96-a)/14)
        wrap*=smooth((124-z)/28)*smooth((z+46)/26)
        wrap*=sat(n@[-.97,.12,.19])**3
        rgb+=wrap[:,None]*[62,27,10]
        # Diffuse bounce on downward cheek and brow planes. Fade to the neck material.
        face=smooth((y-1492)/38)*smooth((z-18)/54)*smooth((86-a)/17)
        bounce=face*(.19+.81*sat(1-light*1.35))*(.42+.58*sat(.5-n[:,1]))
        rgb+=bounce[:,None]*[20,11,7]
        rgb=np.where(face[:,None]>0,np.minimum(rgb,250.0),rgb)
        rgb=self._expression_material(p,rgb,yaw)
        rgb*=cavity[:,None]
        # Keep the existing scalar-power precision for skin outside the face.
        power=np.asarray(ao)[:,None]**.88
        rgb*=np.where(face[:,None]>0, np.asarray(ao)[:,None]**(.88-.30*face[:,None]), power)
        if self.ear is not None:
            from . import pinna
            return pinna.shade(p,n,np.clip(rgb,0,255.-3.*(wrap>0)[:,None]), yaw=yaw, landmarks=self.ear)
        return auricle.shade(p,n,np.clip(rgb,0,255.-3.*(wrap>0)[:,None]))

    def _expression_material(self,p,rgb,yaw):
        expression=self.expression
        if expression.under_eye_fill == 0.0 and expression.chin_moderation == 0.0:
            return rgb
        x,y,z=p.T;a=np.abs(x)
        front=smooth((y-1492.)/38.)*smooth((z-18.)/54.)*smooth((86.-a)/17.)
        front*=smooth((55.-abs(float(yaw)))/15.)
        if expression.under_eye_fill != 0.0:
            under=oval(a,y,32.,1608.,19.,12.)
            amount=np.clip(expression.under_eye_fill,0.,1.)*front*under
            rgb=rgb+amount[:,None]*(np.array([164.,103.,76.])-rgb)*.16
        if expression.chin_moderation != 0.0:
            chin=smooth((1548.-y)/12.)*smooth((y-1498.)/18.)
            chin*=g(a,37.)*smooth((z-75.)/34.)
            moderation=np.clip(expression.chin_moderation,0.,1.)*front*chin
            rgb=rgb+moderation[:,None]*np.array([4.,3.,2.])
        return rgb

    def _expression_uv(self,p,uv,visible,yaw):
        expression=self.expression
        if expression == NEUTRAL_EXPRESSION:
            return uv
        x,y,z=p.T;a=np.abs(x)
        frontal=smooth((55.-abs(float(yaw)))/15.)
        eye_side=-np.sign(yaw) if yaw else 0.
        eye_facing=1.-smooth((abs(yaw)-25.)/25.)*smooth((3.-x*eye_side)/8.)
        eye_valid=visible*frontal*eye_facing
        source=np.zeros(len(p),dtype=float)
        if expression.aperture_increase_mm != 0.0:
            aperture=oval(a,y,32.,1625.,20.,11.)*smooth((z-75.)/18.)
            delta=-np.tanh((y-1625.)/3.)*np.clip(expression.aperture_increase_mm,-3.,3.)*.5
            source+=delta*aperture*eye_valid
        if expression.inner_brow_lowering_mm != 0.0:
            inner=oval(a,y,12.,1640.,12.,8.)*smooth((z-75.)/18.)
            source+=np.clip(expression.inner_brow_lowering_mm,-3.,3.)*inner*eye_valid
        if expression.mouth_corner_lift_mm != 0.0:
            corner=smooth((a-10.)/5.)*smooth((31.-a)/7.)*g(y-1554.,7.)
            corner*=smooth((z-72.)/22.)*frontal*visible
            source-=np.clip(expression.mouth_corner_lift_mm,-3.,3.)*corner
        engagement=np.clip(expression.engagement,0.,1.)
        if engagement != 0.0:
            mouth_outer=smooth((a-10.)/4.)*smooth((36.-a)/8.)*g(y-1554.,7.)
            mouth_outer*=smooth((z-72.)/22.)*frontal*visible
            right_side=smooth((x+2.)/4.)
            mouth_lift=.55+right_side
            source-=engagement*mouth_lift*mouth_outer
            lower_outer=smooth((a-38.)/4.)*smooth((53.-a)/4.)*g(y-1611.,5.)
            lower_outer*=smooth((z-75.)/18.)*eye_valid*smooth((1623.-y)/5.)
            source-=engagement*(.25+.30*right_side)*lower_outer
        if not np.any(source):
            return uv
        displaced=p.copy()
        displaced[:,1]+=source
        # Use only the vertical component. Registration also scales x with height.
        result=uv.copy()
        result[:,1]+=register(displaced)[:,1]-register(p)[:,1]
        return result

    def shade(self,p,n,ao,d,yaw=0.0):
        rgb=self.surface(p,n,ao,yaw)
        idx=np.where((p[:,1]>1490)&(p[:,1]<1687)&(p[:,2]>23)&(abs(p[:,0])<81))[0]
        for start in range(0,len(idx),8192):
            ids=idx[start:start+8192];q=p[ids];x,y,z=q.T;a=abs(x);c=rgb[ids]
            uv=anatomical_eye_uv(q,yaw);u,v=uv.T
            # Reduce UV displacement and projected crease contrast as the face turns away.
            turn=smooth((abs(np.sin(np.radians(np.clip(yaw,-90.0,90.0))))-.08)/.72)
            oblique=np.maximum(smooth((np.abs(n[ids,0])-.20)/.55),turn)
            lid=oval(a,y,32,1625,19,10)
            uv[:,1]-=.28*(1-.78*oblique)*(y-1625)*lid
            near=d[np.rint(696+4*(1598-y)).astype(int),np.rint(580+4*x).astype(int)]
            vis=smooth((z-near+2)/2.5)
            uv=self._expression_uv(q,uv,vis,yaw)
            front=smooth((z-58)/40)*vis
            if self.planes.brow:
                uv=orbital_planes.shape_uv(q,uv,front,yaw,self.planes)
            eye=oval(a,y,32,1625,18+5*oblique,8.8+1.2*oblique);iris=oval(a,y,32,1625,6.7,4.9)
            brow=oval(a,y,32,1640,22,6.9)
            orbit=oval(a,y,32,1626,22,18)
            lip=oval(a,y,0,1554,26,8);nose=oval(a,y,8,1578,13,9)
            # Keep painted pigment, attenuate the baked key on the reference's left edge.
            tex=self.sample(self.reference,uv);low=self.sample(self.low,uv)
            residual=tex-low; glint=smooth((low[:,0]-151)/48)*smooth((-x-28)/14)
            weather=oval(a,y,23,1628,40,56)*smooth((1682-y)/18)*smooth((65-a)/20)
            weather=np.maximum(weather,oval(a,y,22,1571,24,24))
            # Suppress projected front illumination where the nose occludes the
            # orbit and the texture footprint collapses in a side view.
            medial=smooth((45.-a)/18.)*smooth((y-1550.)/18.)*smooth((1652.-y)/18.)
            # Preserve the visible iris and aperture as the nasal projection collapses.
            compression=turn**2*medial*(1.-smooth((a-19)/9)*smooth((18-abs(y-1625))/7))
            front*=1.-.94*compression
            glabella=oval(a,y,0,1638,28,28)
            profile_nose=turn*oval(a,y,8,1579,19,20)*smooth((24-a)/10.)
            high=np.clip(residual,-32,27)*(1-glint[:,None])
            under_lid=oval(a,y,33,1607,20,13)
            frown=oval(a,y,0,1638,9,26)
            high_weight=front*weather*(1.42-.40*under_lid)*(1-.10*glabella)*(1-.62*frown)*(1-.48*profile_nose)
            if self.planes.cheek:
                # Avoid amplifying painted shadows over the lit malar plane.
                ridge=oval(a,y,32.,1599.,23.,15.)*smooth((1618.-y)/8.)
                high_weight*=1.-.56*ridge*np.clip(self.planes.cheek,0.,1.)*(1.-turn)
            c+=high*high_weight[:,None]
            inner_brow=oval(a,y,12,1640,11,9)
            brow_pigment=.98*brow*(1-.72*inner_brow)
            pigment=np.maximum.reduce([eye,brow_pigment,.9*lip,.46*nose,.46*orbit])
            residual_amplification=.65-.53*pigment
            painted=tex+residual_amplification[:,None]*residual
            painted+=(.14-.1*lid[:,None])*(c-low)
            pigment*=1-.74*profile_nose
            pigment*=1-.62*oval(a,y,12,1640,15,21)
            painted_weight=front*pigment*(1-.82*glint)
            painted_weight*=1-.72*glabella
            painted_weight*=1-.58*profile_nose
            c+=(painted-c)*painted_weight[:,None]
            c*=(1-front*(.018*brow+.018*orbit))[:,None]
            c+=(front*iris)[:,None]*[1,-5,-7]
            # The upper fold and tear trough retain a soft crease as the iris foreshortens.
            crease=oval(a,y,32,1637,17.5,1.8)
            trough=oval(a,y,32,1613,13.5,2.4)
            crease_weight=front*(.006+.010*oblique)*crease
            trough_weight=front*(.004+.005*oblique)*trough
            c+=crease_weight[:,None]*[-25,-14,-9]
            c+=trough_weight[:,None]*[-12,-8,-5]
            # A diffuse inner-orbit streak fades into the cheek instead of reading as paint.
            c+=compression[:,None]*[8,5,3]
            catch=g(x-32*np.sign(x)+1.7,.88)*g(y-1626.55,.88)
            c+=(catch*front)[:,None]*[46,49,53]
            # Beard grows around the jaw on both sides, including surfaces hidden in the art.
            line=1569+.004*a*a
            side=smooth((line-y)/27)*smooth((y-1495-.32*a)/20)*smooth((z-31)/33)
            chin=smooth((1544-y)/10)*smooth((y-1498)/13)*g(a,32)*smooth((z-80)/30)
            moust=oval(a,y,8,1563,19,8)*smooth((z-100)/25)
            beard=np.maximum.reduce([side,chin,moust])*(1-.92*lip)
            grain=self.noise(x+.27*z,y-.20*x,z-.18*y,.74,83)
            fleck=sat((grain+.07)*1.6)**1.5
            amount=beard*(.115+.155*fleck)
            amount*=1.-np.clip(self.expression.chin_moderation,0.,1.)*chin
            c+=amount[:,None]*([27,30,38]-c)
            c+=np.clip(residual,-30,20)*(front*beard*.38*smooth((z-82)/42))[:,None]
            # A long softbox grazes the cheek and upper neck. Normals are in
            # camera space, local coordinates keep the bounce off the shirt and arms.
            normal=n[ids]
            boundary=smooth((1687.-y)/26.)*smooth((81.-a)/7.)*smooth((z-23.)/24.)
            lateral=smooth((a-36.)/20.)*smooth((y-1492.)/22.)*boundary
            incidence=sat(normal@[-.98,.08,.18])
            envelope=lateral*smooth((-x-30.)/22.)
            strip=envelope*(.23+.77*incidence**1.8)*(.85+.15*sat(ao[ids]))
            strip*=1.-.65*turn
            sheen=envelope*sat(normal@[-.74,.06,.67])**38*(1.-.80*turn)
            bounce=lateral*smooth((x-27.)/20.)*sat(normal@[.87,.12,.45])
            c+=bounce[:,None]*[21,6,-4]
            c+=strip[:,None]*[91,29,6]+sheen[:,None]*[34,27,15]
            # Nasal alar occlusion is local to the downward side of the wing.
            alar=oval(a,y,12,1581,7,4)*smooth((z-127.)/10.)*sat(.50-normal[:,1])
            c-=alar[:,None]*[36,22,15]
            # Compress the shoulder of the response so pores are still visible.
            hot=np.maximum(c-220.,0.)
            c-=lateral[:,None]*(hot-31.*np.tanh(hot/31.))
            if self.planes != orbital_planes.OrbitalPlanes():
                c=orbital_planes.shade(q,normal,front,yaw,c,self.planes)
            if self.grain:
                grain_strength=np.clip(self.grain,0.,1.)
                accent=front*(.84*eye+.32*brow)*(1.-turn)
                edge=portrait_grain.edge(tex,uv,self.sample,self.reference)
                c+=grain_strength*accent[:,None]*edge
                stubble=portrait_grain.whiskers(q)*beard
                c+=grain_strength*stubble[:,None]*[1.,.83,.68]
            if self.weathering:
                from . import field_detail
                c=field_detail.apply(q,c,yaw,self.weathering)
            if self.portrait_light:
                from . import portrait_key
                c=portrait_key.apply(q,normal,yaw,c,self.portrait_light)
            if self.daylight != sky.Light():
                c=sky.apply(q,normal,yaw,front,c,self.daylight)
            rgb[ids]=np.clip(c,0,255)
        return rgb
