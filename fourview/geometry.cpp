#include <cmath>
#include <algorithm>
using namespace std;
// Inputs: projected triangle vertices in raster coordinates, larger Z is nearer.
// Mode 0 stores closest face indices; positive D rasterizes vertical winding counts.
extern "C" void scan(double* p,int n,int w,int h,int D,double* z,int* f){
 for(int k=0;k<n;k++,p+=9){
  double x=p[0],y=p[1],a=p[3]-x,b=p[4]-y,c=p[6]-x,d=p[7]-y,det=a*d-b*c;
  if(abs(det)<1e-12)continue;
  int x0=max(0,int(ceil(min({x,p[3],p[6]})))), x1=min(w-1,int(floor(max({x,p[3],p[6]}))));
  int y0=max(0,int(ceil(min({y,p[4],p[7]})))),y1=min(h-1,int(floor(max({y,p[4],p[7]}))));
  for(int i=y0;i<=y1;i++)for(int j=x0;j<=x1;j++){
   double u=((j-x)*d-(i-y)*c)/det,v=(a*(i-y)-b*(j-x))/det;
   if(u<0||v<0||u+v>1)continue;
   double t=p[2]+u*(p[5]-p[2])+v*(p[8]-p[2]);int q=i*w+j;
   if(D){int m=int(ceil(t));if(m>=0&&m<D)f[q*D+m]+=det>0?1:-1;}
   else if(z[q]<t){z[q]=t;f[q]=k;}
  }
 }
}
#include <vector>
#include <cstdint>
struct event {double z;int dir;};
static double jitter(uint32_t n){
 n^=n>>16;n*=0x7feb352du;n^=n>>15;n*=0x846ca68bu;n^=n>>16;
 return (n+.5)/4294967296.;
}
extern "C" int overlap(double* a,int na,double* b,int nb,double step,double* totals){
 int w=round(84/step),h=round(40/step);
 std::vector<std::vector<event>> bins(w*h);
 for(int src=0;src<2;src++){
  double* p=src?b:a;
  for(int k=0;k<(src?nb:na);k++,p+=9){
   double x=p[0],y=p[1],u=p[3]-x,v=p[4]-y,c=p[6]-x,d=p[7]-y,det=u*d-v*c;
   if(abs(det)<1e-16)continue;
   int x0=max(0,int((min({x,p[3],p[6]})+42)/step)),x1=min(w-1,int((max({x,p[3],p[6]})+42)/step));
   int y0=max(0,int((min({y,p[4],p[7]})+20)/step)),y1=min(h-1,int((max({y,p[4],p[7]})+20)/step));
   for(int i=y0;i<=y1;i++)for(int j=x0;j<=x1;j++){
    int q=i*w+j;
    double tx=(j+jitter(2*q))*step-42-x,ty=(i+jitter(2*q+1))*step-20-y;
    double r=(tx*d-ty*c)/det,s=(ty*u-tx*v)/det;
    if(r<0||s<0||r+s>1)continue;
    bins[q].push_back({p[2]+r*(p[5]-p[2])+s*(p[8]-p[2]),(det>0?1:-1)*(src+1)});
   }
  }
 }
 int bad=0;
 for(auto& l:bins){
  if(l.empty())continue;
  sort(l.begin(),l.end(),[](event a,event b){return a.z<b.z;});
  int m=0,n=0;double prev=0;
  for(auto e:l){
   if(m||n)totals[m&&n?0:(m?1:2)]+=(e.z-prev)*step*step;
   if(abs(e.dir)==1)m+=e.dir;else n+=e.dir/2;prev=e.z;
  }
  if(m||n)bad++;
 }
 return bad;
}
// Contour distance of a union of convex parts. The active support edge
// gives the subgradient of the hard visibility selection.
struct Line { double a,b,c; int i,j; };
extern "C" void contours(const double* xy,const int* edges,const int* stops,int parts,
                         const double* samples,int n,double* out,int* ids) {
  vector<Line> L;
  for(int k=0;k<stops[parts-1];k++){
    int i=edges[2*k],j=edges[2*k+1];
    double x=xy[2*i],y=xy[2*i+1],u=xy[2*j]-x,v=xy[2*j+1]-y;
    double m=1./max(1.e-12,sqrt(u*u+v*v));
    L.push_back({v*m,-u*m,(u*y-v*x)*m,i,j});
  }
  for(int p=0;p<n;p++,out+=4,ids+=2) {
    double x=samples[2*p],y=samples[2*p+1],best=1.e12;
    int w=0;
    for(int r=0;r<parts;r++){
      int first=(r==0?0:stops[r-1]),e=first;
      double d=-1.e12;
      for(int k=first;k<stops[r];k++){
        const Line& l=L[k];
        double t=x*l.a+y*l.b+l.c;
        if(t>d){d=t;e=k;}
        if(d>=best)break;
      }
      if(d<best){best=d;w=e;}
    }
    const Line& l=L[w];
    const double* a=xy+2*l.i;const double* b=xy+2*l.j;
    double dx=b[0]-a[0],dy=b[1]-a[1];
    out[0]=best;out[1]=-l.a;out[2]=-l.b;
    out[3]=((x-a[0])*dx+(y-a[1])*dy)/max(dx*dx+dy*dy,1.e-15);
    ids[0]=l.i;ids[1]=l.j;
  }
}

// Additional guard on edited CAD solids. Sweep triangle boxes and test
// transverse intersections. Shared boundaries and coplanar contact are not
// reported here. Topology and analytic solids have separate CAD checks.
#include <array>
namespace {
struct Coord {
    double x, y, z;
    Coord operator-(const Coord& b) const { return {x-b.x,y-b.y,z-b.z}; }
    Coord cross(const Coord& b) const {
        return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};
    }
    double dot(const Coord& b) const { return x*b.x+y*b.y+z*b.z; }
};
struct Facet {
    Coord p[3];
    double lo[3], hi[3];
    explicit Facet(const double* t) {
        for (int j=0;j<3;++j) {
            p[j]={t[3*j],t[3*j+1],t[3*j+2]};
            lo[j]=min({t[j],t[3+j],t[6+j]});
            hi[j]=max({t[j],t[3+j],t[6+j]});
        }
    }
    bool crosses(const Facet& other) const {
        const Coord u=p[1]-p[0], v=p[2]-p[0], n=u.cross(v);
        double distances[3];
        for (int j=0;j<3;++j) distances[j]=n.dot(other.p[j]-p[0]);
        const double eps=1e-9*sqrt(n.dot(n));
        for (int j=0;j<3;++j) {
            int k=(j+1)%3;
            double a=distances[j], b=distances[k];
            if (!((a>eps && b<-eps) || (a<-eps && b>eps))) continue;
            Coord w=other.p[j]-p[0], d=other.p[k]-other.p[j];
            double det=-n.dot(d);
            double s=w.dot(d.cross(v))/det, t=d.dot(w.cross(u))/det;
            if (s>1e-9 && t>1e-9 && s+t<1-1e-9) return true;
        }
        return false;
    }
};
}
extern "C" int has_crossing(const double* triangles,int count) {
    vector<Facet> faces;
    faces.reserve(count);
    for (int i=0;i<count;++i) faces.emplace_back(triangles+9*i);
    sort(faces.begin(),faces.end(),[](const Facet& a,const Facet& b){return a.lo[0]<b.lo[0];});
    for (int i=0;i<count;++i) {
        const Facet& a=faces[i];
        for (int j=i+1;j<count && faces[j].lo[0]<=a.hi[0];++j) {
            const Facet& b=faces[j];
            if (b.lo[1]>a.hi[1] || b.hi[1]<a.lo[1] ||
                b.lo[2]>a.hi[2] || b.hi[2]<a.lo[2]) continue;
            if (a.crosses(b) || b.crosses(a)) return 1;
        }
    }
    return 0;
}
