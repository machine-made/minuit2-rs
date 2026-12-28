// SPDX-License-Identifier: LGPL-2.1-or-later
// Calls Simplex of ROOT Minuit2 v6-36-08 on made-up function values and prints `cases.txt`.
//
// Build ROOT's library with `scripts/build_root_reference_runner.sh`, then from the repository root:
//
//   R=third_party/root_ref/math/minuit2; L=third_party/root_ref_build/minuit2/lib
//   g++ -std=c++17 -O2 -I$R/inc tests/simplex_steps/root.cpp $L/libMinuit2.a $L/libMinuit2Math.a -o root
//   ./root > tests/simplex_steps/cases.txt
//
// Many values are equal on purpose: they show on which side of a comparison a tie falls.
#include "Minuit2/FCNBase.h"
#include "Minuit2/FunctionMinimum.h"
#include "Minuit2/MnPrint.h"
#include "Minuit2/MnSimplex.h"
#include "Minuit2/MnUserParameters.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace ROOT::Minuit2;

namespace {

struct Random {
   std::uint64_t state;
   // SplitMix64.
   std::uint64_t next()
   {
      std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      return z ^ (z >> 31);
   }
   int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
   template <std::size_t N>
   double of(const double (&list)[N])
   {
      return list[below(N)];
   }
};

/// Kind 0 is a list without any function behind it. The others are a parabola whose values are
/// rounded, so that many are equal, for kind 1 to 1/8 and for kind 2 to 1e-6.
class Values : public FCNBase {
public:
   Values(Random &random, int kind) : fRandom(random), fKind(kind)
   {
      for (double &c : fC)
         c = 0.25 * (random.below(17) - 5);
   }
   double operator()(std::vector<double> const &x) const override
   {
      double value = 0.25 * (fRandom.below(13) - 4);
      if (fKind > 0) {
         const double y = x.size() > 1 ? x[1] : 0;
         const double digits = fKind == 1 ? 8 : 1048576;
         value = x[0] * (fC[0] + fC[1] * x[0] + fC[2] * y) + y * (fC[3] + fC[4] * y);
         value = std::round(digits * value) / digits;
      }
      fX.insert(fX.end(), x.begin(), x.end());
      fY.push_back(value);
      return value;
   }
   double Up() const override { return 1; }

   mutable std::vector<double> fX, fY;

private:
   Random &fRandom;
   int fKind;
   double fC[5];
};

void print(const std::vector<double> &list)
{
   for (double number : list)
      std::printf(" %.17g", number);
}

} // namespace

int main()
{
   MnPrint::SetGlobalLevel(-1);
   std::puts("# call limit, tolerance; start and error of each parameter; values; points; "
             "valid, calls, best value, best point");
   Random random{1};
   for (int i = 0; i < 300;) {
      const unsigned int n = 1 + random.below(3);
      const unsigned int limit = 10 + random.below(50);
      const double tolerance = random.of({0.1, 1, 100, 1e4});
      MnUserParameters params;
      std::vector<double> start;
      for (unsigned int k = 0; k < n; k++) {
         start.push_back(random.of({0, 0.25, -1, 2}));
         start.push_back(random.of({0.125, 1, 0.01}));
         params.Add("p" + std::to_string(k), start[2 * k], start[2 * k + 1]);
      }
      const Values values(random, random.below(3));
      const FunctionMinimum found = MnSimplex(values, params)(limit, tolerance);
      bool isNumber = true;
      for (double x : values.fX)
         isNumber = isNumber && !std::isnan(x);
      // With all values equal, ROOT can divide zero by zero and call the function there. We do not.
      if (!isNumber)
         continue;
      if (static_cast<std::size_t>(found.NFcn()) != values.fY.size()) {
         std::fprintf(stderr, "ROOT counts %d calls, not %zu\n", found.NFcn(), values.fY.size());
         return 1;
      }
      i++;
      std::printf("%u %.17g;", limit, tolerance);
      print(start);
      std::printf(";");
      print(values.fY);
      std::printf(";");
      print(values.fX);
      std::printf("; %d %d %.17g", found.IsValid(), found.NFcn(), found.Fval());
      print(found.UserParameters().Params());
      std::puts("");
   }
}
