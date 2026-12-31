// SPDX-License-Identifier: LGPL-2.1-or-later
// The fits of `fits.rs` with ROOT. The only argument is the number of starts.
#include <Minuit2/FCNBase.h>
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MnMinimize.h>
#include <Minuit2/MnPrint.h>
#include <Minuit2/MnUserParameters.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace ROOT::Minuit2;

static double sq(double x) { return x * x; }

// The functions have the order and the operations of `fits.rs`.
static double value(int function, const std::vector<double> &p)
{
   switch (function) {
   case 0: return 100 * sq(p[1] - p[0] * p[0]) + sq(1 - p[0]);
   case 1:
      return sq(p[0] + 10 * p[1]) + 5 * sq(p[2] - p[3]) + sq(sq(p[1] - 2 * p[2])) + 10 * sq(sq(p[0] - p[3]));
   case 2:
      return 100 * sq(p[1] - p[0] * p[0]) + sq(1 - p[0]) + 90 * sq(p[3] - p[2] * p[2]) + sq(1 - p[2]) +
             10.1 * (sq(p[1] - 1) + sq(p[3] - 1)) + 19.8 * (p[1] - 1) * (p[3] - 1);
   case 3: {
      double sum = 0;
      for (int i = 1; i <= 10; i++) {
         double t = 0.1 * i;
         sum += sq(std::exp(-t * p[0]) - std::exp(-t * p[1]) - p[2] * (std::exp(-t) - std::exp(-10 * t)));
      }
      return sum;
   }
   case 4:
      return sq(1.5 - p[0] * (1 - p[1])) + sq(2.25 - p[0] * (1 - p[1] * p[1])) +
             sq(2.625 - p[0] * (1 - p[1] * p[1] * p[1]));
   default: {
      double radius = std::sqrt(p[0] * p[0] + p[1] * p[1]);
      double turn = std::atan2(p[1], p[0]) / (2 * 3.141592653589793);
      return 100 * (sq(p[2] - 10 * turn) + sq(radius - 1)) + p[2] * p[2];
   }
   }
}

class Objective : public FCNBase {
public:
   explicit Objective(int function) : fFunction(function) {}
   double operator()(const std::vector<double> &p) const override
   {
      ++fCalls;
      return value(fFunction, p);
   }
   double Up() const override { return 1; }

   mutable unsigned fCalls = 0;

private:
   int fFunction;
};

int main(int argc, char **argv)
{
   const int starts = argc > 1 ? std::atoi(argv[1]) : 0;
   if (starts <= 0) {
      std::fputs("give the number of starts\n", stderr);
      return 1;
   }
   MnPrint::SetGlobalLevel(-1);
   const int parameters[] = {2, 4, 4, 3, 2, 3};
   unsigned long long random = 12345;
   for (int function = 0; function < 6; function++) {
      for (int start = 0; start < starts; start++) {
         std::vector<double> values(parameters[function]);
         for (double &x : values) {
            random = (random * 1103515245ULL + 12345ULL) % 2147483648ULL;
            x = -4 + 8 * (random / 2147483648.0);
         }
         for (unsigned limit : {0u, 25u, 50u, 100u, 200u, 400u}) {
            Objective objective(function);
            MnUserParameters user;
            for (std::size_t i = 0; i < values.size(); i++)
               user.Add("p" + std::to_string(i), values[i], 0.1);
            MnMinimize fit(objective, user, MnStrategy(1));
            const FunctionMinimum minimum = fit(limit, 0.1);
            std::printf("%d %d %u %d %d %u %.17g\n", function, start, limit, minimum.IsValid() ? 1 : 0,
                        minimum.NFcn(), objective.fCalls, minimum.Fval());
         }
      }
   }
}
