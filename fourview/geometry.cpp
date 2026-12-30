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
