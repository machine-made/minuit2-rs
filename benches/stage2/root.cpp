// Stage-2 ROOT Minuit2 reference; run only under an exclusive LocalQ allocation.
#include <Minuit2/FCNBase.h>
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MnMigrad.h>
#include <Minuit2/MnUserParameters.h>
#include <chrono>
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
  double Up() const override { return 1.0; }
  double operator()(const std::vector<double>& p) const override {
    ++calls;
    double sum = 0;
    if (kind == "rosenbrock") {
      for (int i=0; i<n-1; ++i) sum += std::pow(1-p[i],2)+100*std::pow(p[i+1]-p[i]*p[i],2);
    } else if (kind == "quadratic") {
      for (int i=0; i<n; ++i) sum += std::pow(1e4, double(i)/(n-1))*std::pow(p[i]-1,2);
    } else {
      for (int i=0; i<n; ++i) {
        double target=0.25+0.5*double(i)/n;
        for (double offset : {-0.5,0.0,0.5}) {
          double t=target+offset;
          sum += std::pow(std::exp(-0.5*std::pow(t-p[i],2))-std::exp(-0.5*std::pow(t-target,2)),2);
        }
      }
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
      for (int i=0; i<n; ++i) {
        double target=0.25+0.5*double(i)/n;
        for (double offset : {-0.5,0.0,0.5}) {
          double t=target+offset, m=std::exp(-0.5*std::pow(t-p[i],2));
          g[i] += 2*(m-std::exp(-0.5*std::pow(t-target,2)))*m*(t-p[i]);
        }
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
  MnUserParameters pars;
  for (int i=0; i<f.n; ++i) pars.Add("p"+std::to_string(i), f.kind=="rosenbrock" ? -0.5 : 0.5, 0.1);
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
