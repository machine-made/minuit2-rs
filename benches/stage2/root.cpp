// Stage-2 ROOT Minuit2 reference; run only under an exclusive LocalQ allocation.
#include <Minuit2/FCNBase.h>
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MnMigrad.h>
#include <Minuit2/MnUserParameters.h>
#include <chrono>
#include <cstdint>
#include <utility>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
using namespace ROOT::Minuit2;
struct Problem final : FCNBase {
  bool analytic = false;
  bool HasGradient() const override { return analytic; }
  std::string kind;
  int n;
  mutable unsigned calls = 0, grads = 0;
  std::vector<std::pair<double,double>> data;
  void init_data() {
    if (kind != "gaussian") return;
    unsigned seed = 12345;
    int components = n/2;
    for (int k=0; k<components; ++k) {
      double mean=3.0*k;
      for (double offset : {-1.5,-1.0,-0.5,0.0,0.5,1.0,1.5,2.0}) {
        double x=mean+offset, y=n%2 ? 0.02 : 0.0;
        for (int j=0; j<components; ++j) {
          double center=3.0*j, amp=1.0+0.1*double(j)/components;
          y += amp*std::exp(-0.5*std::pow((x-center)/0.6,2));
        }
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        y += 0.002*(double(seed)/double(UINT32_MAX)-0.5);
        data.emplace_back(x,y);
      }
    }
  }
  double model(const std::vector<double>& p, double x) const {
    double y=n%2 ? p[n-1] : 0.0;
    for (int k=0; k<n/2; ++k) y += p[2*k]*std::exp(-0.5*std::pow((x-p[2*k+1])/0.6,2));
    return y;
  }
  double Up() const override { return 1.0; }
  double operator()(const std::vector<double>& p) const override {
    ++calls;
    double sum = 0;
    if (kind == "rosenbrock") {
      for (int i=0; i<n-1; ++i) sum += std::pow(1-p[i],2)+100*std::pow(p[i+1]-p[i]*p[i],2);
    } else if (kind == "quadratic") {
      for (int i=0; i<n; ++i) sum += std::pow(1e4, double(i)/(n-1))*std::pow(p[i]-1,2);
    } else {
      for (const auto& xy : data) sum += std::pow(model(p,xy.first)-xy.second,2);
    }
    return sum;
  }
  std::vector<double> Gradient(const std::vector<double>& p) const override {
    ++grads;
    std::vector<double> g(n);
    if (kind == "rosenbrock") {
      for (int i=0; i<n-1; ++i) {
        double d=p[i+1]-p[i]*p[i];
        g[i] += -2*(1-p[i])-400*p[i]*d;
        g[i+1] += 200*d;
      }
    } else if (kind == "quadratic") {
      for (int i=0; i<n; ++i) g[i]=2*std::pow(1e4,double(i)/(n-1))*(p[i]-1);
    } else {
      for (const auto& xy : data) {
        double x=xy.first, residual=2*(model(p,x)-xy.second);
        for (int k=0; k<n/2; ++k) {
          double delta=x-p[2*k+1], kernel=std::exp(-0.5*std::pow(delta/0.6,2));
          g[2*k] += residual*kernel;
          g[2*k+1] += residual*p[2*k]*kernel*delta/(0.6*0.6);
        }
        if (n%2) g[n-1] += residual;
      }
    }
    return g;
  }
};
int main(int argc, char** argv) {
  if (argc != 4) return 2;
  Problem f;
  f.kind=argv[1]; f.n=std::atoi(argv[2]);
  bool analytic=std::string(argv[3])=="analytic";
  f.analytic=analytic;
  f.init_data();
  MnUserParameters pars;
  for (int i=0; i<f.n; ++i) {
    double initial = f.kind=="rosenbrock" ? -0.5 : 0.5;
    if (f.kind=="gaussian") initial = f.n%2 && i==f.n-1 ? 0.0 : i%2==0 ? 0.9 : 3.0*(i/2)+0.1;
    pars.Add("p"+std::to_string(i), initial, 0.1);
  }
  MnMigrad migrad(f,pars);
  auto start=std::chrono::steady_clock::now();
  auto min=migrad(0,0.1);
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
  std::cout << std::setprecision(17) << "{\"side\":\"cpp\",\"problem\":\"" << f.kind << "\",\"n\":" << f.n
    << ",\"analytic\":" << (analytic?"true":"false") << ",\"ns\":" << ns
    << ",\"nfcn\":" << min.NFcn() << ",\"value_calls\":" << f.calls
    << ",\"ngrad\":" << f.grads << ",\"valid\":" << (min.IsValid()?"true":"false")
    << ",\"fval\":" << min.Fval() << ",\"params\":[";
  auto p=min.UserState().Params();
  for (int i=0; i<f.n; ++i) std::cout << (i?",":"") << p[i];
  std::cout << "],\"covariance\":";
  if (min.UserState().HasCovariance()) {
    auto c=min.UserState().Covariance();
    std::cout << "[";
    for (int i=0; i<f.n; ++i) {
      std::cout << (i?",[":"[");
      for (int j=0; j<f.n; ++j) std::cout << (j?",":"") << c(i,j);
      std::cout << "]";
    }
    std::cout << "]";
  } else std::cout << "null";
  std::cout << "}\n";
}
