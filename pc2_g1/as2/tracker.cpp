#include <chrono>
#include <deque>
#include <opencv2/imgproc.hpp>
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point s){return std::chrono::duration<double,std::milli>(Clock::now()-s).count();}
// From STEP08.3.5 guard.cpp. Input AS2 scan stream via stdin. No ROS interfaces.
// Usage: tracker <seed_file> [planes_file] [warmup_sec] [fault_sec]
// Optional env:
//   AS2_GROUND_PLANE="a,b,c"   (default: 0.03181,-0.0028126,-0.56926)
//   AS2_LIDAR_HEIGHT="1.22"    (nominal MID-360 height above floor, m)
#include <Eigen/Dense>
#include <cstdio>
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <string>
using namespace std;
using V=Eigen::Vector3d;using M=Eigen::Matrix3d;
using S=Eigen::Matrix<double,6,1>;using H=Eigen::Matrix<double,6,6>;
struct MapPt{float xyz[3],n[3],plan;};
struct ScanPt{float x,y,z,dt;};
struct IM{double t;V g,a;};
struct Pt{V a,n;double plan;};
inline M rot(const V& v){double d=v.norm();if(d<1e-10)return M::Identity();return Eigen::AngleAxisd(d,v/d).toRotationMatrix();}
inline V logrot(M r){Eigen::AngleAxisd a(r);return a.axis()*a.angle();}
struct Grid{
 int X=650,Y=675,Z=76;
 static constexpr double h=.08;
 V origin=V(-21,-40,-2.2);
 V bmin=V::Zero(),bmax=V::Zero();
 vector<int> id;vector<Pt> points;
 inline int at(int x,int y,int z) const {return (x*Y+y)*Z+z;}
 inline Eigen::Vector3i pixel(const V& p) const {return ((p-origin)/h).array().floor().cast<int>();}
 inline int get(const V& p) const {
  auto c=pixel(p);
  if((unsigned)c.x()>=(unsigned)X || (unsigned)c.y()>=(unsigned)Y || (unsigned)c.z()>=(unsigned)Z)return -1;
  return id[at(c.x(),c.y(),c.z())];
 }
 void load(const string& planes_path){
  ifstream f(planes_path,ios::binary); MapPt q;
  points.clear();
  while(f.read((char*)&q,sizeof(q))){
   if(!isfinite(q.xyz[0])||!isfinite(q.xyz[1])||!isfinite(q.xyz[2]))continue;
   Pt pt={V(q.xyz[0],q.xyz[1],q.xyz[2]),V(q.n[0],q.n[1],q.n[2]),q.plan};
   if(points.empty()){bmin=bmax=pt.a;}
   else{bmin=bmin.cwiseMin(pt.a);bmax=bmax.cwiseMax(pt.a);}
   points.push_back(pt);
  }
  if(points.empty())throw runtime_error("planes:" + planes_path);
  // Dynamic bounds cover arbitrary map origins/extents while keeping 0.08m resolution
  origin=bmin-V(1.2,1.2,0.8);
  V span=(bmax-bmin)+V(2.4,2.4,1.6);
  X=clamp(int(ceil(span.x()/h)),16,1200);
  Y=clamp(int(ceil(span.y()/h)),16,1200);
  Z=clamp(int(ceil(span.z()/h)),16,160);
  id.assign(size_t(X)*size_t(Y)*size_t(Z),-1);
  vector<float> best(id.size(),.34f*.34f);
  for(int k=0;k<int(points.size());k++){
   const auto& pt=points[k];
   auto c=pixel(pt.a);V v=(pt.a-origin)-V::Constant(h*.5);
   for(int i=max(0,c.x()-4);i<=min(X-1,c.x()+4);i++){
    double dx=v.x()-i*h;
    for(int j=max(0,c.y()-4);j<=min(Y-1,c.y()+4);j++){
     double dy=v.y()-j*h,r=dx*dx+dy*dy;if(r>.116)continue;
     for(int l=max(0,c.z()-4);l<=min(Z-1,c.z()+4);l++){
      double dz=v.z()-l*h,ds=r+dz*dz;int ix=at(i,j,l);
      if(ds<best[ix]){best[ix]=float(ds);id[ix]=k;}
     }
    }
   }
  }
 }
};
struct Stats{int n=0,good=0,total=0;double h=0;};
struct Gyro{
 vector<IM> a;V bias=V::Zero();
 V delta(double t,double u){
  if(t>u)return -delta(u,t);
  int i=max(0,int(lower_bound(a.begin(),a.end(),t,[](const IM& v,double s){return v.t<s;})-a.begin())-1);
  V w=V::Zero();
  for(;i+1<int(a.size()) && a[i].t<u;i++){
   double dt=min(u,a[i+1].t)-max(t,a[i].t);
   if(dt>0)w+=((a[i].g+a[i+1].g)*.5-bias)*dt;
  }
  return w;
 }
};
struct Cell {
 int idx=-1,frame=-10000,num=0,fit=-1;
 V mean=V::Zero(),n=V::Zero();M Q=M::Zero();double plan=0;
 void add(const V& a,int key,int step){
  if(idx!=key||step-frame>45){idx=key;num=0;mean.setZero();Q.setZero();fit=-1;plan=0;}
  frame=step;
  V d=a-mean;double gain=1./min(++num,60);
  mean+=gain*d; Q=(1-gain)*(Q+gain*d*d.transpose());
 }
 void update(int step){
  if(fit==step)return;
  fit=step;
  if(num>=5){
   Eigen::SelfAdjointEigenSolver<M> eig(Q);
   auto s=eig.eigenvalues();
   n=eig.eigenvectors().col(0);
   plan=clamp(1.-4.*s[0]/max(1e-7,s[1]),0.,1.)*clamp(s[1]*5000.,.0,1.);
  }
 }
};
struct Local{
 static const int N=1<<19;
 vector<Cell> data;
 Local():data(N){}
 inline int key(int x,int y,int z){return (x+1500)*1024*128+(y+512)*128+(z+64);}
 inline Cell& at(int key){return data[(uint32_t(key)*2654435761u)>>13];}
 const double h=.225;
 void add(V a,int f){
  auto c=(a/h).array().floor().cast<int>().eval();int id=key(c.x(),c.y(),c.z());
  at(id).add(a,id,f);
 }
 Cell* find(V x,int f){
  auto c=(x/h-.5*V::Ones()).array().floor().cast<int>().eval();
  int first=key(c.x(),c.y(),c.z()); Cell* hit=nullptr; double best=.27*.27;
  for(int i=0;i<8;i++){
   int id=first+(i>>2)*131072+((i>>1)&1)*128+(i&1);
   auto& cell=at(id);
   if(cell.idx!=id||f-cell.frame>34)continue;
   double r=(x-cell.mean).squaredNorm();
   if(r<best){best=r;hit=&cell;}
  }
  if(hit)hit->update(f);
  return hit;
 }
};
inline void residual(const V& v,const V& e,const V& n,double ww,double pt,H& A,S& b){
 S J;J<<n,v.cross(n);A.noalias()+=ww*J*J.transpose();b.noalias()-=ww*e.dot(n)*J;
 A.topLeftCorner<3,3>().diagonal().array()+=pt;
 M C;C<<0,-v.z(),v.y(),v.z(),0,-v.x(),-v.y(),v.x(),0;
 A.topRightCorner<3,3>()-=pt*C;A.bottomLeftCorner<3,3>()+=pt*C;
 A.bottomRightCorner<3,3>()+=pt*(v.squaredNorm()*M::Identity()-v*v.transpose());
 b.head<3>()-=pt*e;b.tail<3>()-=pt*v.cross(e);
}
struct Patch{
 M U=M::Identity();V shift=V::Zero();
 double hit=0,cond=0;
};
struct Forward{
 static constexpr double h=.125;
 static constexpr int radius=92,cc=86,SZ=2*radius+1;
 cv::Mat atlas,prior,unary;
 double atlas_ox=-44.0,atlas_oy=-65.0;
 double pa=.03181,pb=-.0028126,pc=-.56926,lidar_h=1.22;
 deque<vector<V>> past;
 V est=V::Zero(),prev=V::Zero(),peak=V::Zero(),pending=V::Zero();
 M tilt=M::Identity();bool first=true;
 double gap=1,score=0;
 int votes=0,bad=0,streak=0,state=0,weak=0;
 Grid& grid;
 int band(double z) const {return z<=.24||z>2.59?-1:(z<.88?0:z<1.68?1:2);}
 double height(V x) const {return pa*x[0]+pb*x[1]+pc;}
 Forward(Grid& g,double a,double b,double c,double lh):pa(a),pb(b),pc(c),lidar_h(lh),grid(g){
  int pad=cc+radius+8;
  atlas_ox=g.bmin.x()-pad*h;
  atlas_oy=g.bmin.y()-pad*h;
  int cols=clamp(int(ceil((g.bmax.x()-g.bmin.x())/h))+2*pad,2*pad+16,1600);
  int rows=clamp(int(ceil((g.bmax.y()-g.bmin.y())/h))+2*pad,2*pad+16,1600);
  atlas=cv::Mat(rows,cols,CV_32FC3,cv::Scalar(0,0,0));
  for(auto& p:g.points){
   auto x=p.a;
   int u=int(floor((x[0]-atlas_ox)/h)),v=int(floor((x[1]-atlas_oy)/h)),j=band(x.z()-height(x));
   if(j>=0&&u>=0&&v>=0&&u<atlas.cols&&v<atlas.rows)atlas.at<cv::Vec3f>(v,u)[j]=1;
  }
  cv::dilate(atlas,atlas,cv::Mat());
  cv::GaussianBlur(atlas,atlas,cv::Size(7,7),1.2);
  prior=cv::Mat(SZ,SZ,CV_32F);
  for(int y=0;y<SZ;y++)for(int x=0;x<SZ;x++)prior.at<float>(y,x)=-min(1.0,2.0*h*h*((x-radius)*(x-radius)+(y-radius)*(y-radius)));
 }
 void search(V p){
  cv::Mat obs(2*cc+1,2*cc+1,CV_32FC3,cv::Scalar(0,0,0)),free=obs.clone();
  int i=int(floor((p.x()-atlas_ox)/h)),j=int(floor((p.y()-atlas_oy)/h));
  double fx=(p.x()-atlas_ox)/h-i,fy=(p.y()-atlas_oy)/h-j;
  for(auto& frame:past)for(const V& w:frame){
   V v=w-p;double z=v.z()-pa*v.x()-pb*v.y();
   for(int l=0;l<2;l++){
    double r=l?.79:1.;
    int x=int(floor(v.x()*r/h+cc+fx)),y=int(floor(v.y()*r/h+cc+fy)),k=band(lidar_h+z*r);
    if(k>=0&&x>=0&&y>=0&&x<obs.cols&&y<obs.rows)(l?free:obs).at<cv::Vec3f>(y,x)[k]=1;
   }
  }
  free-=free.mul(obs);auto A=cv::sum(obs),B=cv::sum(free);
  obs=obs/(A[0]+A[1]+A[2]+1)-free*(.47/(B[0]+B[1]+B[2]+1));
  int size=2*(cc+radius)+1;
  if(i<cc+radius||j<cc+radius||i+cc+radius>=atlas.cols||j+cc+radius>=atlas.rows){gap=score=0;return;}
  cv::matchTemplate(atlas(cv::Rect(i-cc-radius,j-cc-radius,size,size)),obs,unary,cv::TM_CCORR);
  // Forward lattice update only. No traceback or look-ahead.
  double ds=(p-prev).norm();prev=p;
  double penalty=.54/(.11+min(ds,.35));
  for(int l=0;l<2;l++){
   cv::Mat tmp=prior.clone();
   for(int d=1;d<=3;d++){
    auto top=prior.rowRange(0,SZ-d),bot=prior.rowRange(d,SZ);
    auto a=tmp.rowRange(0,SZ-d),b=tmp.rowRange(d,SZ);
    cv::max(a,bot-penalty*(d*h)*(d*h),a);
    cv::max(b,top-penalty*(d*h)*(d*h),b);
   }
   cv::transpose(tmp,prior);
  }
  prior=.945*prior+unary;
  double mx;cv::Point loc;
  cv::minMaxLoc(prior,nullptr,&mx,nullptr,&loc);
  prior-=mx;cv::max(prior,-1.25,prior);
  cv::Mat other=prior.clone();cv::circle(other,loc,6,cv::Scalar(-5),-1);
  cv::minMaxLoc(other,nullptr,&mx);
  gap=-mx;score=unary.at<float>(loc);
  peak=V((loc.x-radius)*h,(loc.y-radius)*h,0);
 }
 Patch align(const vector<V>& cloud,V t,V initial,M u,int iters){
  V s=initial;Patch res;
  for(int it=0;it<iters;it++){
   H A=H::Zero();S b=S::Zero();int hit=0,tot=0;
   for(const V& v0:cloud){
    V v=u*v0,x=t+s+v; bool test=v.z()>-1. && v.z()<1.2;
    tot+=test;int ix=grid.get(x);if(ix<0)continue;
    auto& m=grid.points[ix];V e=x-m.a;
    double ds=e.squaredNorm();if(ds>.105)continue;
    if(test&&ds<.0225)hit++;
    double d=e.dot(m.n);double k=it<2?.14:.078;
    double wt=(.17+.83*m.plan)/(1.+ds/.038)/(1.+d*d/(k*k));
    if(v.z()<-1.)wt*=.32;
    residual(v,e,m.n,wt,wt*.027,A,b);
   }
   double a=A(0,0),bxy=A(0,1),b2=A(1,1);
   res.cond=.5*(a+b2-hypot(a-b2,2*bxy))/max(1,tot);
   res.hit=double(hit)/max(1,tot);
   S reg;reg<<2.2,2.2,3.,140.,140.,90.;
   S mis;mis<<initial-s,logrot(tilt*u.transpose());
   A.diagonal()+=reg;b+=reg.cwiseProduct(mis);
   // Gentle local floor-height prior prevents slow idle Z-drift without disturbing 3D LiDAR tracking
   double z_floor_shift=height(t+s)+lidar_h-t[2];
   b[2]+=.65*(z_floor_shift-s[2]);A(2,2)+=.65;
   S diff=A.ldlt().solve(b);
   s+=diff.head<3>();u=rot(diff.tail<3>())*u;
   if(diff.norm()<.0007)break;
  }
  res.U=u;res.shift=s;return res;
 }
 double fix=0;
 Patch step(V t,M R,const vector<V>& pts,int seq,int inj){
  vector<V> w;w.reserve(pts.size());
  for(auto& x:pts)w.push_back(R*x);
  past.emplace_back();for(auto& x:w)past.back().push_back(x+t);
  if(past.size()>5)past.pop_front();
  if(seq%3==0)search(t);
  if(seq==inj)est+=V(2.5,-1.8,0);
  fix=0;
  V orig=est;auto a=align(w,t,est,tilt,5);
  double sep=(peak-est).head<2>().norm();
  if(seq%3==0&&sep>.26&&score>.33){
   V seed=peak;seed[2]=height(t+seed)+lidar_h-t[2];
   auto q=align(w,t,seed,M::Identity(),9);
   if(q.hit>.61 && q.cond>.045 && gap>.21 && score>.39 && q.hit>a.hit+.105 && (q.shift-peak).head<2>().norm()<.57){
    votes=((q.shift-pending).norm()<.50?votes+1:1);pending=q.shift;
    if(votes>=3){
     a=q;fix=(q.shift-est).norm();votes=0;state=streak=0;
    }
   }else votes=0;
  }else if(seq%3==0)votes=0;
  bool key=a.hit>.48 && a.cond>.010;
  bool dubious=a.hit<.61 || a.cond<.050 || sep>.45 || gap<.19 || votes>0 || fix>0;
  double gain=key?.42:(a.hit>.37?.20:.035);
  V d=a.shift-est;if(d.norm()>.19)d*=.19/d.norm();
  if(fix)est=a.shift;else est+=gain*d;
  if(a.hit>.37){
   V w=logrot(a.U*tilt.transpose());if(w.norm()>.019)w*=.019/w.norm();
   tilt=fix?a.U:rot(.38*w)*tilt;
  }
  if(a.hit<.37){bad++;streak=0;}else if(!dubious){streak++;bad=0;}else {streak=0;bad=max(0,bad-1);}
  weak=dubious?weak+1:0;
  if(bad>=4 || fix>0 || sep>1.0 || (weak>=8 && (gap<.10 || a.cond<.035)))state=0;
  else if(state==1 && dubious)state=2;
  else if(streak>=12)state=1;
  else if(state==0 && streak>=4)state=2;
  return a;
 }
};
int main(int argc,char** argv){
 if(argc<2)return 2;
 cv::setNumThreads(1);
 string name=argv[1];
 string planes_path = (argc>=3 && argv[2][0]) ? string(argv[2]) :
     (getenv("AS2_PLANES_FILE") ? string(getenv("AS2_PLANES_FILE")) : string("/home/swf/g1-nav2-20261218/planes"));
 double warmup_sec = (argc>=4 && argv[3][0]) ? max(2.0, atof(argv[3])) : 9.1;
 double imu_end_sec = max(1.5, warmup_sec - 0.1);
 int min_imu_samples = max(250, int((imu_end_sec - 0.5) * 140.0));
 double gp_a=.03181,gp_b=-.0028126,gp_c=-.56926,lidar_h=1.22;
 if(const char* gp_env=getenv("AS2_GROUND_PLANE")){
  double a=0,b=0,c=0;
  if(sscanf(gp_env,"%lf,%lf,%lf",&a,&b,&c)==3 && isfinite(a) && isfinite(b) && isfinite(c)){
   gp_a=a;gp_b=b;gp_c=c;
  }
 }
 if(const char* lh_env=getenv("AS2_LIDAR_HEIGHT")){
  double lh=atof(lh_env);
  if(isfinite(lh) && lh>0.4 && lh<2.5) lidar_h=lh;
 }
 double stop=1.e6;
 double fault=argc>4?atof(argv[4]):-1;
 auto begin=Clock::now();
 Grid g;g.load(planes_path);Local local;Forward atlas(g,gp_a,gp_b,gp_c,lidar_h);Gyro gyro;
 ios::sync_with_stdio(false);auto& f=cin;auto& o=cout;o<<fixed<<setprecision(9);
 M R;V t;V vel=V::Zero();double last=-1,recv,stamp,end;int n,F=-1,seq=0,imuCount,inj=-1;
 vector<ScanPt> data;vector<V> pts;deque<IM> pending;
 cerr<<"setup ms "<<elapsed(begin)<<" planes="<<planes_path<<" grid="<<g.X<<"x"<<g.Y<<"x"<<g.Z
     <<" plane=("<<gp_a<<","<<gp_b<<","<<gp_c<<") warmup="<<warmup_sec<<"s min_imu="<<min_imu_samples<<endl;
 while(f.read((char*)&recv,8) && recv<=stop){
  auto tick=Clock::now();F++;
  f.read((char*)&stamp,8);f.read((char*)&end,8);f.read((char*)&imuCount,4);f.read((char*)&n,4);
  if(!f || imuCount<0 || imuCount>2000 || n<10 || n>40000 || !isfinite(stamp) || !isfinite(end) || (last>=0 && stamp<=last)) return 3;
  for(int i=0;i<imuCount;i++){double v[4];f.read((char*)v,32);pending.push_back({v[0],V(v[1],v[2],v[3]),V::Zero()});}
  while(!pending.empty() && pending.front().t<=min(end,recv)){
   gyro.a.push_back(pending.front());pending.pop_front();
  }
  data.resize(n);f.read((char*)data.data(),16*n);
  if(!f)throw runtime_error("bad event");
  if(recv<warmup_sec)continue;
  if(seq==0){
   ifstream fi(name);for(int i=0;i<3;i++)fi>>R(i,0)>>R(i,1)>>R(i,2)>>t[i];
   if(!fi)throw runtime_error("bad init");
   int count=0;for(auto m:gyro.a)if(m.t>=.5&&m.t<imu_end_sec){gyro.bias+=m.g;count++;}
   if(count<min_imu_samples)throw runtime_error("insufficient warmup");
   gyro.bias/=count;
  }
  if(fault>0&&recv>=fault&&inj<0)inj=seq;
  double dt=last<0?.10:stamp-last;V prev=t;M lastR=R;
  if(last>=0){R=R*rot(gyro.delta(last,stamp));t+=dt*vel;}
  V tp=t;M rp=R;
  M turn[33];for(int i=0;i<=32;i++)turn[i]=rot(gyro.delta(stamp,stamp+(i-16)*.004));
  pts.clear();
  for(int j=F%3;j<n;j+=3){
   auto& p=data[j];V v=turn[clamp(int(lround(p.dt*250))+16,0,32)]*V(p.x,p.y,p.z)+R.transpose()*vel*p.dt;
   double h=(R*v).z();
   if(h>1.62 || h<-1.55)continue;
   pts.push_back(v);
  }
  // Pure local hash-voxel odometry (removed unused gw=0 global Am/bm Hessian computation to cut ARM64 CPU load)
  for(int it=0;it<6;it++){
   H A=H::Zero();S b=S::Zero();
   if(seq>0){
    for(const V& p:pts){
     V v=R*p; V x=v+t;
     bool low=v.z()<-1.01;
     double wt=low?.35:1.;
     Cell* cell=local.find(x,F);
     if(cell){
      V e=x-cell->mean;double d=cell->n.dot(e);
      double w=wt/(1+e.squaredNorm()/.029);
      double pl=cell->plan;
      double robust=it==0?.009:.003;
      residual(v,e,cell->n,w*pl/(1+d*d/robust),w*(.013+.045*(1-pl)),A,b);
     }
    }
   }
   S reg;reg<<1.9,1.9,1.6,85.,85.,70.;
   S correction;correction<<tp-t,logrot(rp*R.transpose());
   A.diagonal()+=reg;b+=reg.cwiseProduct(correction);
   double floor=gp_a*t[0]+gp_b*t[1]+gp_c+lidar_h;
   b[2]+=.55*(floor-t[2]);A(2,2)+=.55;
   S change=A.ldlt().solve(b);t+=change.head<3>();R=rot(change.tail<3>())*R;
   if(change.head<3>().norm()<.00045 && change.tail<3>().norm()<.00022)break;
  }
  for(const auto& p:pts)local.add(R*p+t,F);
  V inst=(t-prev)/dt;vel=.58*vel+.42*inst;
  if(vel.norm()>1.35)vel*=1.35/vel.norm();

  auto sol=atlas.step(t,R,pts,seq,inj);
  V position=t+atlas.est;M orientation=atlas.tilt*R;
  // Monitor unused returns separately from the online score.
  int val=0,ng=0;
  for(int j=(F+1)%3;j<n;j+=3){
   auto& p=data[j];
   V v=orientation*(turn[clamp(int(lround(p.dt*250))+16,0,32)]*V(p.x,p.y,p.z)+R.transpose()*vel*p.dt);
   if(v.z() < -1.0||v.z()>1.2||v.squaredNorm()>196)continue;
   val++;V x=position+v;int z=g.get(x);if(z>=0&&(x-g.points[z].a).squaredNorm()<.01)ng++;
  }
  double ms=elapsed(tick);
  o<<F<<" "<<recv<<" "<<stamp<<" "<<end<<" "<<gyro.a.back().t<<" "<<position.transpose()<<" "<<Eigen::Quaterniond(orientation).coeffs().transpose()
   <<" "<<atlas.state<<" "<<sol.hit<<" "<<sol.cond<<" "<<atlas.score<<" "<<atlas.gap<<" "<<atlas.fix<<" "<<ng/double(max(1,val))<<" "<<val
   <<" "<<t.transpose()<<" "<<atlas.peak.transpose()<<" "<<ms<<" "<<Eigen::Quaterniond(R).coeffs().transpose()<<endl;
  last=stamp;
  if(gyro.a.size()>3000)gyro.a.erase(gyro.a.begin(),gyro.a.end()-1500);
  if(seq%1200==0){o.flush();cerr<<name<<" "<<recv<<" "<<position.transpose()<<" "<<sol.hit<<" "<<atlas.state<<" "<<ms<<"ms\n";}
  seq++;
 }
 cerr<<name<<" done "<<seq<<" frames "<<elapsed(begin)*.001<<" s\n";
}
