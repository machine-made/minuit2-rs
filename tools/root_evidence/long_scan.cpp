// ROOT Minuit2 tag v6-36-08: a scan with 1,001 points.
// From the repository root, with an existing ROOT reference build:
//   evidence=$(mktemp -d)
//   g++ -O2 -std=c++17 -Ithird_party/root_ref/math/minuit2/inc \
//     tools/root_evidence/long_scan.cpp \
//     third_party/root_ref_build/minuit2/lib/libMinuit2.a \
//     third_party/root_ref_build/minuit2/lib/libMinuit2Math.a \
//     -lpthread -o "$evidence/long_scan"
//   "$evidence/long_scan" > "$evidence/long_scan.root.json"
// This writes the evidence stored at reports/verification/raw/trace/long_scan.root.json.
// Compare with cmp before copying it there. MnParameterScan.cxx:32 has a limit of 101 points, but
// only in a comment, so ROOT returns every point. The file holds every 25th point of the grid,
// as text, because some JSON readers round the last digit.

#include <Minuit2/FCNBase.h>
#include <Minuit2/MnScan.h>
#include <Minuit2/MnUserParameters.h>

#include <iomanip>
#include <iostream>
#include <vector>

using namespace ROOT::Minuit2;

struct Quadratic final : FCNBase {
   mutable unsigned int calls = 0;
   double operator()(std::vector<double> const &p) const override
   {
      ++calls;
      double const x = p[0] - 1.0;
      double const y = p[1] + 2.0;
      return x * x + 4.0 * y * y + 0.3 * p[0] * p[1];
   }
   double Up() const override { return 1.0; }
};

int main()
{
   Quadratic fcn;
   MnUserParameters start;
   start.Add("x", 0.4, 0.1);
   start.Add("y", -1.0, 0.1);
   auto const points = MnScan(fcn, start).Scan(0, 1001, -3.0, 5.0);

   std::cout << std::setprecision(17) << "{\"maxsteps\":1001,\"calls\":" << fcn.calls << ",\"returned\":" << points.size()
             << ",\"every_25th\":[";
   // The first point is the start, and the grid follows.
   for (std::size_t i = 1; i < points.size(); i += 25) {
      std::cout << (i == 1 ? "" : ",") << "\n[\"" << points[i].first << "\",\"" << points[i].second << "\"]";
   }
   std::cout << "\n]}\n";
}
