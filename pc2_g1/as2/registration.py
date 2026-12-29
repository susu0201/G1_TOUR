"""AS2 fixed-map localization. No ROS publisher, file writes or pose injection."""
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.fft import rfft2,irfft2,next_fast_len
import numpy as np, cv2, json, io, sys, math, hashlib
cv2.setNumThreads(1)
maps=Path('/home/swf/robot_console_data/maps')
root=maps/'explore_1201_0551'
def fail(code):
 print('AS2_ERROR_'+code,file=sys.stderr)
 sys.exit(5)
def verified(name,sha):
 b=(root/name).read_bytes()
 if hashlib.sha256(b).hexdigest()!=sha:fail('map')
 return b
def norm(a):return a/np.linalg.norm(a)
def basis(n):
 z=norm(n);y=norm(np.cross(z,[1,0,0]));return np.stack([np.cross(y,z),y,z],1)
def rz(a):
 s,c=np.sin(np.deg2rad(a)),np.cos(np.deg2rad(a))
 return np.array([[c,s,0],[-s,c,0],[0,0,1]])
def vox(p,d):
 key=np.floor(p/d).astype(np.int64)@np.array([100000000,10000,1])
 return p[np.unique(key,return_index=True)[1]]
def ground(p,n,z0):
 n=norm(n);d=z0
 for band in [.27,.16,.105,.078,.065,.055,.05]:
  a=p[np.abs(p@n-d)<band]
  assert len(a)>150
  u=a-a.mean(0);w,V=np.linalg.eigh(u.T@u/len(a));v=V[:,0];n=v*np.sign(n@v);d=np.median(a@n)
 return n,d
h=.12
def icp(p,R,t,limits):
 for lim in limits:
  y=p@R+t;ds,ids=tree.query(y,distance_upper_bound=lim)
  mask=ds<lim
  if mask.sum()<60:break
  x=y[mask];z=raw[ids[mask]];w=1/(1+(ds[mask,None]/(lim*.6))**2)
  cx=(w*x).sum(0)/w.sum();cz=(w*z).sum(0)/w.sum()
  U,_,V=np.linalg.svd((x-cx).T@(w*(z-cz)));A=U@V
  if np.linalg.det(A)<0:U[:,-1]*=-1;A=U@V
  R=R@A;t=(t-cx)@A+cz
 return R,t
def quality(p,R,t):
 ds=tree.query(p@R+t)[0]
 return dict(n=len(ds),median=float(np.median(ds)),p90=float(np.percentile(ds,90)),within10=float(np.mean(ds<.1)),within15=float(np.mean(ds<.15)),score=float(np.mean(np.exp(-.5*(ds/.10)**2))))
def yawang(r):return float(np.degrees(np.arctan2(r[0,1],r[0,0])))
def tr(R,t):
 X=np.eye(4);X[:3,:3]=R.T;X[:3,3]=t
 return X.tolist()
def crop(p,n,d):
 z=p@n-d
 return p[(z>.20)&(z<2.48)]
def match(name,fit,valid,n,d):
 F=basis(n)
 f=vox(crop(fit,n,d),.075)
 f0=vox(f,.165);thin=f0[::max(1,len(f0)//3200)]
 init=coarse(f@F-[0,0,d])
 res=[]
 for rank,(_,x,y,angle) in enumerate(init,1):
  R=F@rz(angle)@B.T;t=np.array([x,y,-d])@B.T+origin
  R,t=icp(thin,R,t,[.4]*5+[.26]*7+[.175]*8)
  res.append((quality(f0,R,t)['score'],rank,R,t))
 refined=[]
 for _,rank,R,t in sorted(res,reverse=True)[:9]:
  R,t=icp(f0,R,t,[.25]*6+[.16]*10)
  R,t=icp(f,R,t,[.16]*6+[.115]*7)
  q=quality(f,R,t)
  refined.append((q['score'],rank,R,t,q))
 candidates=[]
 for _,rank,R,t,q in sorted(refined,reverse=True):
  if any(np.linalg.norm(t-v['xyz'])<.75 and abs((yawang(R)-v['yaw']+180)%360-180)<10 for v in candidates):continue
  candidates.append(dict(xyz=t.tolist(),yaw=yawang(R),matrix=tr(R,t),coarse_rank=rank,fit=q))
 best=candidates[0];R=np.array(best['matrix'])[:3,:3].T;t=np.array(best['xyz'])
 if len(valid):
  test=vox(crop(np.concatenate(valid),n,d),.075)
  for row in candidates:
   M=np.array(row['matrix']);row['holdout']=quality(test,M[:3,:3].T,M[:3,3])
 return candidates
N=672
edges=np.arange(.18,2.56,.29)
def signed(p,target):
 offset=mn if target else 0
 idx=np.rint((p[:,:2]-offset)/h).astype(int)
 j=np.searchsorted(edges,p[:,2])-1
 valid=(j>=0)&(j<len(edges)-1)
 if target:valid &= np.all((idx>=0)&(idx<size),1)
 X,Y=idx[valid].T
 A=np.zeros((len(edges)-1,N,N),np.float32);A[j[valid],X,Y]=1
 if target:
  for band in A:
   blur=cv2.GaussianBlur(band,(5,5),.83)
   band[:]=np.minimum(blur*3,1)
 return A
def coarse(p):
 p=vox(p,.08);allpos=[]
 ray=p-[0,0,alt];ln=np.linalg.norm(ray,axis=1)
 free=vox(np.concatenate([p[ln>r+.28]-ray[ln>r+.28]*(r/ln[ln>r+.28,None]) for r in np.arange(.32,min(8,ln.max()),.14)]),.10)
 for yaw in range(-180,180,2):
  P=signed(p@rz(yaw),False)
  E=signed(free@rz(yaw),False)
  P-=E*(1-P)*(P.sum()/E.sum())*.90
  v=irfft2(np.sum(T*np.conj(rfft2(P)),axis=0))[:size[0],:size[1]]
  peaks=np.where(v==cv2.dilate(v,np.ones((13,13),np.uint8)))
  for idx in np.argsort(-v[peaks])[:10]:
   i=peaks[0][idx];j=peaks[1][idx];x,y=mn+h*np.array([i,j])
   allpos.append((float(v[i,j]),x,y,yaw))
 kept=[]
 for val,x,y,yaw in sorted(allpos,reverse=True):
  if any(math.hypot(x-u,y-w)<1.15 and abs((yaw-r+180)%360-180)<15 for _,u,w,r in kept):continue
  kept.append((val,x,y,yaw))
  if len(kept)==28:break
 return kept
# 3D likelihood at returns minus likelihood in free space along the same rays.
basic=quality
def quality(p,R,t):
 q=basic(p,R,t)
 a=p[::max(1,len(p)//2400)];dist=np.linalg.norm(a,axis=1)
 free=np.concatenate([a*(1-r/dist[:,None]) for r in (.32,.51,.70)])
 ds=tree.query(free@R+t,distance_upper_bound=.4)[0]
 q['free']=float(np.mean(np.exp(-.5*(ds/.10)**2)))
 q['hit']=q['score'];q['score']-=.82*q['free']
 return q

def decide(winners):
 x,y=np.array([v['xyz'] for v in winners])[:,:2]
 spread=float(np.linalg.norm(x-y))
 turn=abs((winners[0]['yaw']-winners[1]['yaw']+180)%360-180)
 return spread,turn
def frames_in_window(t,p,idx,usable,lo,hi):
 window=(t>=lo)&(t<hi)
 size=np.diff(idx)
 selected=window&usable
 if int(selected.sum())<12 or size[selected].sum()<20000:
  enough_input=int(window.sum())>=12 and size[window].sum()>=20000
  fail('moving' if enough_input and np.any(window&~usable) else 'sensors')
 return [p[idx[i]:idx[i+1]] for i in np.flatnonzero(selected)]

def register(dset):
 global alt
 ts=dset['t'];imu=dset['imu'];p=dset['p'].astype(float);idx=dset['idx']
 t=(ts-ts[0])*1.e-9;ti=(imu[:,0]-ts[0])*1.e-9
 usable=dset['usable'] if 'usable' in dset else np.ones(len(ts),dtype=bool)
 def pick(lo,hi):
  return frames_in_window(t,p,idx,usable,lo,hi)
 valid=pick(4.8,6.8);winners=[];gaps=[]
 for lo,hi in ((.4,2.4),(2.6,4.6)):
  fit=np.concatenate(pick(lo,hi))
  acc=norm(imu[(ti>=lo)&(ti<hi),1:4].mean(0))
  near=fit[np.linalg.norm(fit,axis=1)<5];bins=np.arange(-2.4,-.7,.025)
  z=bins[np.argmax(np.histogram(near@acc,bins)[0])]+.0125
  n,d=ground(near,acc,z);alt=-d
  if not .7<alt<2.4 or np.dot(n,acc)<.98:fail('floor')
  candidates=match('window',fit,valid,n,d)
  win=candidates[0];winners.append(win)
  gaps.append(win['fit']['score']-candidates[1]['fit']['score'] if len(candidates)>1 else 0.)
 spread,angle=decide(winners)
 ratio=min(v['holdout']['within10'] for v in winners)
 gap=min(gaps)
 return winners,valid,n,d,ts,ratio,gap,spread,angle

def _load_ground_plane_from_root(map_root):
 for fname in ('as2_meta.json', 'meta.json'):
  p = Path(map_root) / fname
  if p.is_file():
   try:
    d = json.loads(p.read_text(encoding='utf-8'))
    gp = d.get('ground_plane') if isinstance(d, dict) else None
    if isinstance(gp, (list, tuple)) and len(gp) >= 3:
     vals = tuple(float(v) for v in gp[:3])
     if all(math.isfinite(v) for v in vals):
      return vals
   except Exception:
    pass
 occ_p = Path(map_root) / 'map.occ.npz'
 if occ_p.is_file():
  try:
   g = np.load(io.BytesIO(occ_p.read_bytes()))
   if 'plane' in g and len(g['plane']) >= 3:
    return tuple(float(v) for v in g['plane'][:3])
  except Exception:
   pass
 return None

def _auto_floor_seed(pts):
 z = pts[:, 2]
 lo, hi = float(np.percentile(z, 2)), float(np.percentile(z, 30))
 band = z[(z >= lo - 0.05) & (z <= hi + 0.35)]
 if len(band) >= 30 and (float(band.max() - band.min()) >= 0.06):
  bins = np.arange(float(band.min()), float(band.max()) + 0.05, 0.04)
  hist, edges = np.histogram(band, bins=bins)
  k = int(np.argmax(hist))
  return 0.5 * float(edges[k] + edges[k + 1])
 return float(np.percentile(z, 8))

def prepare(cloud, floor_seed=None, ground_plane=None):
 global raw,tree,grid,mn,size,N,B,origin,T
 header,body=cloud.split(b'DATA binary\n',1)
 lines=header.splitlines()
 if not all(line in lines for line in (b'FIELDS x y z',b'SIZE 4 4 4',b'TYPE F F F')):
  raise ValueError('AS2_ERROR_map: unsupported binary PCD header')
 raw=np.frombuffer(body,'<f4').reshape(-1,3).astype(float)
 raw=raw[np.isfinite(raw).all(axis=1)]
 if len(raw)<200:
  raise ValueError('AS2_ERROR_map: map cloud too small')
 tree=cKDTree(raw)
 grid=None
 occ_p = Path(root) / 'map.occ.npz'
 if occ_p.is_file():
  try:
   grid=np.load(io.BytesIO(occ_p.read_bytes()))
  except Exception:
   grid=None

 gp = ground_plane if (ground_plane is not None and len(ground_plane) >= 3) else None
 if gp is None and floor_seed is None:
  gp = _load_ground_plane_from_root(root)

 if gp is not None:
  a,b,c = float(gp[0]), float(gp[1]), float(gp[2])
  B=basis(np.array([-a,-b,1.]))
  origin=np.array([0.,0.,c])
 else:
  fseed = float(floor_seed) if floor_seed is not None else _auto_floor_seed(raw)
  normal,depth=ground(raw,np.array([0.,0.,1.]),fseed)
  if normal[2]<.96:
   raise ValueError('AS2_ERROR_floor: fitted floor normal tilted')
  B=basis(normal);origin=depth*normal

 proj = (raw - origin) @ B
 band_mask = (proj[:, 2] >= float(edges[0])) & (proj[:, 2] <= float(edges[-1]))
 ref_xy = proj[band_mask, :2] if int(band_mask.sum()) >= 200 else proj[:, :2]
 # Use robust 0.2..99.8% quantiles so glass/window fly-points outside the building never bloat the 2D FFT grid
 pmin = np.floor(np.percentile(ref_xy, 0.2, axis=0)) - 1.5
 pmax = np.ceil(np.percentile(ref_xy, 99.8, axis=0)) + 1.5
 mn = pmin.astype(float)
 size = np.maximum(16, np.ceil((pmax - mn) / h).astype(int))
 # Pad by >= 140 cells (~16.8m) so circular FFT correlation never wraps across opposite map edges
 N = max(384, int(next_fast_len(int(max(size[0], size[1])) + 140)))
 T=rfft2(signed(proj,True))

def seed(dset, name, sha):
 global root
 if (name,sha)!=('dGVzdDE_20261211','990f9cc19388fff996b345afcaa3887a165e630d61907d68204111bbe2f3b290'):
  fail('map')
 root=maps/name
 prepare(verified('map.pcd',sha),floor_seed=-1.34)
 winners,_,_,_,_,ratio,gap,spread,angle=register(dset)
 if not (ratio>=.70 and gap>=.08 and spread<.05 and angle<2):fail('fit')
 # Measured livox_frame transform for the G1 used to verify this map.
 sensor_to_base=np.array([
  [.99873896,-.00348247,.05008355,-.00721977],
  [-.00220614,-.99967196,-.02551669,.02050460],
  [.05015598,.02537402,-.99841902,-.04547660],
  [0.,0.,0.,1.],
 ])
 base=np.array(winners[-1]['matrix'])@np.linalg.inv(sensor_to_base)
 return dict(pose=dict(x=float(base[0,3]),y=float(base[1,3]),yaw=yawang(base[:3,:3].T)),sha=sha)

def solve(dset):
 prepare(verified('map.pcd','03c38d8152a18d15e4142526c6bd24e663703dd0e0a1a88cbeb6a36de001c910'))
 winners,valid,n,d,ts,ratio,gap,spread,angle=register(dset)
 win=winners[-1]
 x,y,z=win['xyz'];yaw=win['yaw']
 ix,iy=np.floor((np.array([x,y])-grid['origin'][:2])/.1).astype(int)
 cells=grid['cells']
 free=0<=iy<cells.shape[0] and 0<=ix<cells.shape[1] and int(cells[iy,ix])==0
 ok=bool(free and ratio>=.65 and gap>=.055 and spread<=.20 and angle<=5)
 summary=dict(confirmed=ok,free=bool(free),frames=len(ts),imu=len(dset['imu']),within=ratio,gap=gap,delta=spread,angle=angle,
              scans=len(valid),n=win['holdout']['n'],stamp=round(int(ts[-1])*1e-9,3),map='explore_1201_0551',sha='03c38d81')
 if ok:
  M=np.array(win['matrix'])
  vv=vox(crop(np.concatenate(valid),n,d),.075)@M[:3,:3].T+M[:3,3]
  pts=vv[np.linspace(0,len(vv)-1,min(1600,len(vv)),dtype=int)]
  ds=tree.query(pts)[0]
  summary.update(x=x,y=y,z=z,yaw=yaw,points=np.c_[np.round(pts[:,:2],3),(ds<.1).astype(int)].tolist())
 return summary
if __name__=='__main__':
 try:
  with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as data:
   result=seed(data,*sys.argv[2:]) if len(sys.argv)==4 and sys.argv[1]=='seed' else solve(data)
  print(json.dumps(result,separators=(',',':'),allow_nan=False))
 except (ValueError,AssertionError,IndexError,KeyError,OSError,np.linalg.LinAlgError): fail('fit')
