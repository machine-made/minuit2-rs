// SPDX-License-Identifier: LGPL-2.1-or-later
// Calls `MnFunctionCross` of ROOT Minuit2 v6-36-08 on made-up function values and prints `cases.txt`.
//
// Build ROOT's library with `scripts/build_root_reference_runner.sh`, then from the repository root:
//
//   R=third_party/root_ref/math/minuit2; L=third_party/root_ref_build/minuit2/lib
//   g++ -std=c++17 -O2 -I$R/inc tests/minos_steps/root.cpp $L/libMinuit2.a $L/libMinuit2Math.a -o root
//   ./root > tests/minos_steps/cases.txt
//
#include "Minuit2/FCNBase.h"
#include "Minuit2/MnCross.h"
#include "Minuit2/MnFunctionCross.h"
#include "Minuit2/MnPrint.h"
#include "Minuit2/MnStrategy.h"
#include "Minuit2/MnUserParameterState.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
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

/// The minimum is 0 at 0, and the level is 1. Kind 0 is a list without any function behind it, more
/// often close to the level. The others are a power of the distance from the minimum, with a dip.
class Values : public FCNBase {
public:
   Values(Random &random, int kind) : fRandom(random), fKind(kind)
   {
      fScale = 0.125 + random.below(1152) / 1024.;
      fPower = random.of({0.5, 1, 2, 4});
      fDip = random.below(2) == 0 ? 0 : random.below(2048) / 1024.;
      // ROOT loses digits in a parabola through points on a straight line.
      if (fPower == 1 && fDip == 0)
         fPower = 1.5;
   }
   double operator()(std::vector<double> const &x) const override
   {
      double value;
      do {
         value = fRandom.below(2) == 0 ? fRandom.below(2048) / 1024. : 1 + (fRandom.below(256) - 128) / 1024.;
      } while (std::find(fY.begin(), fY.end(), value) != fY.end());
      if (fKind > 0) {
         const double distance = std::fabs(x[0]);
         value = std::pow(fScale * distance, fPower) - fDip * distance * std::exp(-distance);
         value = std::round(1048576 * value) / 1048576;
      }
      fX.push_back(x[0]);
      fY.push_back(value);
      return value;
   }
   double Up() const override { return 1; }

   mutable std::vector<double> fX, fY;

private:
   Random &fRandom;
   int fKind;
   double fScale, fPower, fDip;
};

/// Three values below the level, of which the second is the best. ROOT then follows the slope of the
/// first two from the third one. We look for a slope that rises.
bool TurnsBack(const std::vector<double> &y)
{
   for (std::size_t i = 2; i < y.size(); i++)
      if (y[i - 1] < 1 && y[i - 2] <= y[i - 1] && y[i] < y[i - 1])
         return true;
   return false;
}

/// Points that nearly coincide give a parabola of rounding errors.
bool AreApart(const std::vector<double> &x)
{
   for (std::size_t i = 0; i < x.size(); i++)
      for (std::size_t j = 0; j < i; j++)
         if (std::fabs(x[i] - x[j]) < 1e-4)
            return false;
   return true;
}

} // namespace

int main()
{
   MnPrint::SetGlobalLevel(-1);
   std::puts("# direction; values; points; valid, distance in errors, calls");
   Random random{1};
   std::set<std::vector<double>> seen;
   for (int i = 0; i < 400;) {
      const double direction = random.below(2) == 0 ? 1 : -1;
      const Values values(random, random.below(3));
      MnUserParameterState state;
      state.Add("x", 0, 1);
      // MINOS moves this parameter, and Migrad keeps it.
      state.Fix("x");
      const unsigned int parameter[] = {0};
      const double middle[] = {direction}, step[] = {direction};
      const MnCross cross =
         MnFunctionCross(values, state, 0, MnStrategy(1))(parameter, middle, step, 0.1, 1000);
      // If the first two values are above the level, we look between them and the minimum.
      if (values.fY.size() > 1 && values.fY[0] > 1.01 && values.fY[1] > 1.01)
         continue;
      // ROOT goes on at a point that is not a number.
      if (std::any_of(values.fX.begin(), values.fX.end(), [](double x) { return !std::isfinite(x); }))
         continue;
      if (TurnsBack(values.fY) || !AreApart(values.fX))
         continue;
      // A profile that never reaches the level can be the same as another one.
      std::vector<double> steps = values.fX;
      steps.insert(steps.end(), values.fY.begin(), values.fY.end());
      if (!seen.insert(steps).second)
         continue;
      if (cross.NFcn() != values.fY.size()) {
         std::fprintf(stderr, "ROOT counts %u calls, not %zu\n", cross.NFcn(), values.fY.size());
         return 1;
      }
      i++;
      std::printf("%g;", direction);
      for (double y : values.fY)
         std::printf(" %.17g", y);
      std::printf(";");
      for (double x : values.fX)
         std::printf(" %.17g", x);
      std::printf("; %d %.17g %u\n", cross.IsValid(), cross.IsValid() ? cross.Value() : 0, cross.NFcn());
   }
}
