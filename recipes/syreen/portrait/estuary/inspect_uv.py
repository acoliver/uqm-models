from estuary import material as m
from tidal import render as r
import numpy as np, cv2 as cv
from pathlib import Path
P=Path(__file__).parent
rows=[];checks=[]
for key,closed,loud in [('003',21,19),('040',11,3)]:
 a=r.inputs(key)
 for i in [closed,loud]:
  before=r.render(a,i);after=m.render(a,i)
  hidden=dict(a,oral_rgb=np.zeros_like(a['oral_rgb']));difference=np.max(abs(after.astype(float)-m.render(hidden,i)),axis=2)
  roi=np.s_[265:355,1490:1650];x,y,z=a['oral'][i].mean(0)@r.cam[:3]+r.cam[3];x,y=round(x),round(y)
  mouth=np.s_[y-7:y+7,x-18:x+18];orig=before[mouth];new=after[mouth];mask=(orig[:,:,1]>78)&(orig[:,:,0]>90)&(orig[:,:,2]>85);print(key,i,'old and new median dental green',np.median(orig[:,:,1][mask]),np.median(new[:,:,1][mask]),'oral mesh visible pixels',np.sum(difference>5));
  if i==closed:checks.append(np.median(new[:,:,1][mask])<np.median(orig[:,:,1][mask])-18)
  else:checks.append(np.sum(abs(new.astype(float)-orig))<10)
  rows.append(np.hstack([before[roi],after[roi]]))
cv.imwrite(str(P/'pair.jpg'),cv.resize(np.vstack(rows)[:,:,::-1],None,fx=3,fy=3,interpolation=cv.INTER_CUBIC));assert all(checks),checks
