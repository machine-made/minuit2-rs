// SPDX-License-Identifier: LGPL-2.1-or-later
// Calls `MnLineSearch` of ROOT Minuit2 v6-36-08 on made-up function values and prints `cases.txt`.
//
// Build ROOT's library with `scripts/build_root_reference_runner.sh`, then from the repository root:
//
//   R=third_party/root_ref/math/minuit2; L=third_party/root_ref_build/minuit2/lib
//   g++ -std=c++17 -O2 -I$R/inc tests/line_search/root.cpp $L/libMinuit2.a $L/libMinuit2Math.a -o root
//   ./root > tests/line_search/cases.txt
//
// Many values are equal on purpose: they show on which side of a comparison a tie falls.
#include "Minuit2/FCNBase.h"
#include "Minuit2/MinimumParameters.h"
#include "Minuit2/MnFcn.h"
#include "Minuit2/MnLineSearch.h"
#include "Minuit2/MnMachinePrecision.h"
#include "Minuit2/MnMatrix.h"
#include "Minuit2/MnParabolaPoint.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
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
};

/// A value for each call. Kind 0 is a list without any function behind it, kind 1 a parabola.
class Values : public FCNBase {
public:
   Values(Random &random, int kind, double f0, double slope)
      : fRandom(random), fKind(kind), fF0(f0), fSlope(slope), fCurvature((random.below(9) - 2) * 0.125)
   {
   }
   double operator()(std::vector<double> const &x) const override
   {
      double value = fF0 + 0.25 * (fRandom.below(13) - 5);
      if (fRandom.below(3) == 0)
         value = fF0;
      if (fKind == 1)
         value = std::round(64 * (fF0 + x[0] * (fSlope + fCurvature * x[0]))) / 64;
      if (fKind == 0 && fRandom.below(25) == 0)
         value = std::nan("");
      fX.push_back(x[0]);
      fY.push_back(value);
      return value;
   }
   double Up() const override { return 1; }

   mutable std::vector<double> fX, fY;

private:
   Random &fRandom;
   int fKind;
   double fF0, fSlope, fCurvature;
};

} // namespace

int main()
{
   std::puts("# start, step, slope, value at the start; values; points; best step and its value");
   Random random{1};
   std::set<std::string> seen;
   for (int i = 0; i < 400;) {
      // A start of 1e8 or more makes the smallest useful step long.
      const double starts[] = {0, 0, 0, 0, 0, 1, 1e8, 1e9};
      const double steps[] = {1, 1, 1, -1, 2, 0.5};
      const double start = starts[random.below(8)];
      const double step = steps[random.below(6)];
      const double slope = 0.5 * (random.below(12) - 9);
      const double f0 = random.below(4) - 1;
      Values values(random, random.below(4) == 0, f0, slope);
      MnAlgebraicVector x(1), direction(1);
      x(0) = start;
      direction(0) = step;
      MnFcn fcn(values);
      const MnParabolaPoint best =
         MnLineSearch()(fcn, MinimumParameters(x, f0), direction, slope, MnMachinePrecision());
      std::string line;
      const auto add = [&line](const char *before, double number) {
         char text[32];
         std::snprintf(text, sizeof text, "%.17g", number);
         line += before;
         line += std::isnan(number) ? "NaN" : text;
      };
      add("", start);
      add(" ", step);
      add(" ", slope);
      add(" ", f0);
      line += ";";
      for (double y : values.fY)
         add(" ", y);
      line += ";";
      for (double at : values.fX)
         add(" ", at);
      add("; ", best.X());
      add(" ", best.Y());
      // Each case is there once.
      if (!seen.insert(line).second)
         continue;
      i++;
      std::puts(line.c_str());
   }
}
