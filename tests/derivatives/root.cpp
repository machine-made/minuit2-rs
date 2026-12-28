// SPDX-License-Identifier: LGPL-2.1-or-later
// Calls the derivative calculators and `MnHesse` of ROOT Minuit2 v6-36-08 on made-up function
// values and prints `cases.txt`.
//
// Build ROOT's library with `scripts/build_root_reference_runner.sh`, then from the repository root:
//
//   R=third_party/root_ref/math/minuit2; L=third_party/root_ref_build/minuit2/lib
//   g++ -std=c++17 -O2 -I$R/inc tests/derivatives/root.cpp $L/libMinuit2.a $L/libMinuit2Math.a -o root
//   ./root > tests/derivatives/cases.txt
//
// Many values are equal on purpose: they show on which side of a comparison a tie falls.
#include "Minuit2/FCNBase.h"
#include "Minuit2/FunctionGradient.h"
#include "Minuit2/HessianGradientCalculator.h"
#include "Minuit2/InitialGradientCalculator.h"
#include "Minuit2/MinimumError.h"
#include "Minuit2/MinimumParameters.h"
#include "Minuit2/MinimumState.h"
#include "Minuit2/MnFcn.h"
#include "Minuit2/MnHesse.h"
#include "Minuit2/MnMatrix.h"
#include "Minuit2/MnPrint.h"
#include "Minuit2/MnStrategy.h"
#include "Minuit2/MnUserParameterState.h"
#include "Minuit2/Numerical2PGradientCalculator.h"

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

/// Kind 0 is a list without any function behind it, kind 1 the same after some equal values, and
/// kind 2 a parabola, sometimes with a saddle.
class Values : public FCNBase {
public:
   Values(Random &random, int kind, double f0) : fRandom(random), fKind(kind), fF0(f0), fEqual(random.below(14))
   {
      for (double &c : fC)
         c = 0.25 * (random.below(17) - 5);
   }
   double operator()(std::vector<double> const &x) const override
   {
      double value = fF0 + 0.25 * (fRandom.below(13) - 4);
      if (fRandom.below(4) == 0 || (fKind == 1 && static_cast<int>(fY.size()) < fEqual))
         value = fF0;
      if (fKind == 2) {
         const double y = x.size() > 1 ? x[1] : 0;
         value = fF0 + x[0] * (fC[0] + fC[1] * x[0] + fC[2] * y) + y * (fC[3] + fC[4] * y);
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
   double fF0;
   int fEqual;
   double fC[5];
};

template <class List>
void print(const List &list, unsigned int n)
{
   for (unsigned int i = 0; i < n; i++)
      std::printf(" %.17g", list[i]);
}

void print(const FunctionGradient &gradient, unsigned int n)
{
   print(gradient.Grad(), n);
   print(gradient.G2(), n);
   print(gradient.Gstep(), n);
}

} // namespace

int main()
{
   MnPrint::SetGlobalLevel(-1);
   std::puts("# calculator, strategy, call limit, value at the start; internal value, error and limits of each "
             "parameter; first and second derivatives and steps at the start; values; points; first and second "
             "derivatives and steps; for hesse also status, distance to the minimum and covariance");
   Random random{1};
   for (int i = 0; i < 600; i++) {
      const char *names[] = {"initial", "numerical", "hessian", "hesse", "hesse"};
      const std::string name = names[i % 5];
      const unsigned int n = 1 + random.below(2);
      const unsigned int strategy = random.below(3);
      const int limit = random.below(8) == 0 ? 8 : 1000;
      const double f0 = random.below(4) - 1;

      MnUserParameterState state;
      MnAlgebraicVector x(n), grad(n), g2(n), step(n);
      std::string parameters;
      for (unsigned int k = 0; k < n; k++) {
         const std::string id = "p" + std::to_string(k);
         const double lower = random.below(3) - 4, upper = random.below(3) + 1;
         const double error = random.of({0.1, 1, 10, 1e-3, 1e-9});
         // Next to a limit, a tiny error loses its digits.
         const int limits = error < 1e-3 ? 0 : random.below(5);
         state.Add(id, 0, error);
         if (limits == 1)
            state.SetLimits(id, lower, upper);
         if (limits == 2)
            state.SetLowerLimit(id, lower);
         if (limits == 3)
            state.SetUpperLimit(id, upper);
         x(k) = random.of({0, 0.3, -1.1, 0.9, 2, 1e-5});
         grad(k) = random.of({0, 1, -2, 0.5});
         g2(k) = random.of({2, 1, 0, -1, 8, 1e10, 1e-9});
         step(k) = random.of({0.1, 0.01, 1, 1e-3, 3, 1e-12, 0.2});
         char text[200];
         std::snprintf(text, sizeof text, " %.17g %.17g %s %s", x(k), error,
                       limits == 1 || limits == 2 ? std::to_string(lower).c_str() : "-inf",
                       limits == 1 || limits == 3 ? std::to_string(upper).c_str() : "inf");
         parameters += text;
      }
      const FunctionGradient start(grad, g2, step);
      const MinimumParameters at(x, f0);
      const MnUserTransformation &trafo = state.Trafo();
      const Values values(random, random.below(3), f0);
      const MnFcn fcn(values, trafo);

      std::printf("%s %u %d %.17g;%s;", name.c_str(), strategy, limit, f0, parameters.c_str());
      print(start, n);
      const auto finish = [&](const FunctionGradient &found) {
         std::printf(";");
         print(values.fY, values.fY.size());
         std::printf(";");
         print(values.fX, values.fX.size());
         std::printf(";");
         print(found, n);
      };
      if (name == "initial") {
         finish(InitialGradientCalculator(fcn, trafo)(at));
      } else if (name == "numerical") {
         finish(Numerical2PGradientCalculator(fcn, trafo, MnStrategy(strategy))(at, start));
      } else if (name == "hessian") {
         finish(HessianGradientCalculator(fcn, trafo, MnStrategy(strategy))(at, start));
      } else {
         const MinimumState before(at, MinimumError(n), start, 0.5, 0);
         const MinimumState after = MnHesse(strategy)(fcn, before, trafo, limit);
         finish(after.Gradient());
         const MinimumError &error = after.Error();
         std::printf("; %s %.17g", error.HesseFailed()        ? "failed"
                                   : error.HasReachedCallLimit() ? "limit"
                                   : error.InvertFailed()        ? "singular"
                                   : error.IsMadePosDef()        ? "changed"
                                                                 : "accurate",
                     after.Edm());
         for (unsigned int a = 0; a < n; a++)
            for (unsigned int b = 0; b < n; b++)
               std::printf(" %.17g", error.InvHessian()(a, b));
      }
      std::puts("");
   }
}
