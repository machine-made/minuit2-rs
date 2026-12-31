// Runs the random fits of tests/random_fits with ROOT Minuit2 and prints one JSON result per line.
//
// scripts/refresh_random_fits.py writes the input, one case per line, words separated by spaces:
//   model n constants... derivatives up strategy tolerance max_calls method
//   n (value error lower upper fixed)... n minos... n contour... hesse
// The word "none" stands for no limit. The models are those of tests/random_fits/run.rs, with the
// same order of operations.

#include <algorithm>
#include <Minuit2/ContoursError.h>
#include <Minuit2/FCNBase.h>
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MinosError.h>
#include <Minuit2/MnContours.h>
#include <Minuit2/MnHesse.h>
#include <Minuit2/MnMigrad.h>
#include <Minuit2/MnMinos.h>
#include <Minuit2/MnPrint.h>
#include <Minuit2/MnScan.h>
#include <Minuit2/MnSimplex.h>
#include <Minuit2/MnStrategy.h>
#include <Minuit2/MnUserParameterState.h>
#include <Minuit2/MnUserParameters.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ROOT::Minuit2;
using Numbers = std::vector<double>;

struct Model : FCNBase {
   std::string name;
   Numbers c;
   int derivatives = 0;
   double up = 1.0;
   mutable long calls = 0;

   long TakeCalls() const
   {
      const long taken = calls;
      calls = 0;
      return taken;
   }

   double Up() const override { return up; }

   double operator()(const Numbers &p) const override
   {
      ++calls;
      if (name == "quadratic") {
         const double x = p[0] - 1.0, y = p[1] + 2.0, z = p[2] - 0.5;
         return 3.0 * x * x + 2.0 * y * y + z * z + x * y + 0.5 * y * z;
      }
      if (name == "valley") {
         const double a = p[1] - c[0] * p[0] * p[0], b = c[1] - p[0];
         return c[2] * a * a + b * b;
      }
      if (name == "chain") {
         double sum = 0.0;
         for (std::size_t i = 1; i < p.size(); ++i) {
            const double a = p[i] - c[0] * p[i - 1] * p[i - 1], b = c[1] - p[i - 1];
            sum = sum + c[2] * a * a + b * b;
         }
         return sum;
      }
      if (name == "correlated") {
         double sum = 0.0, squares = 0.0;
         for (const double x : p) {
            sum += x - c[1];
            squares += (x - c[1]) * (x - c[1]);
         }
         return squares - c[0] * sum * sum / static_cast<double>(p.size());
      }
      if (name == "powell") {
         const double a = p[0] + 10.0 * p[1], b = p[2] - p[3], d = p[1] - 2.0 * p[2], e = p[0] - p[3];
         return a * a + 5.0 * b * b + d * d * d * d + 10.0 * e * e * e * e;
      }
      if (name == "well") {
         const double a = p[0] * p[0] - 1.0;
         return a * a + 0.3 * p[0] + 4.0 * p[1] * p[1] + p[0] * p[1];
      }
      if (name == "decay") {
         double sum = 0.0;
         for (int i = 0; i < 12; ++i) {
            const double t = 0.5 * i;
            const double y = 2.0 / (1.0 + 0.7 * t) + 0.3 + 0.05 * ((i * 7) % 5 - 2);
            const double r = (y - (p[0] / (1.0 + p[1] * t) + p[2])) / 0.05;
            sum = sum + r * r;
         }
         return sum;
      }
      if (name == "peak") {
         double sum = 0.0;
         for (int i = 0; i < 16; ++i) {
            const double x = 0.3 * i - 2.0;
            const double t = (x - 0.5) / 0.8, u = (x - p[1]) / p[2];
            const double y = 2.0 / (1.0 + t * t) + 0.02 * ((i * 5) % 7 - 3);
            const double r = (y - p[0] / (1.0 + u * u)) / 0.1;
            sum = sum + r * r;
         }
         return sum;
      }
      if (name == "beale") {
         const double x = p[0], y = p[1];
         const double a = 1.5 - x + x * y, b = 2.25 - x + x * y * y, d = 2.625 - x + x * y * y * y;
         return a * a + b * b + d * d;
      }
      if (name == "root") {
         const double a = p[0] - 0.4;
         return std::sqrt(1.0 + a * a);
      }
      if (name == "offset") {
         const double a = p[0] - 1.0, b = p[1] - 1.0;
         return 1e5 + a * a + b * b * b * b + 0.5 * b * b + a * b;
      }
      if (name == "cubic") {
         const double a = p[0] - 2.0;
         return a * a * (1.0 + 0.1 * a);
      }
      if (name == "quartic") {
         const double a = p[0] * p[0] - 0.25;
         return a * a;
      }
      if (name == "kinks") {
         const double a = p[0] - 1.0, b = p[1] - 1.0;
         return std::fabs(a) + b * b + 0.5 * std::fabs(a + b);
      }
      if (name == "flat") {
         const double a = p[0] - 1.0, b = p[1] - 2.0;
         return a * a + 2.0 * b * b + a * b;
      }
      throw std::runtime_error("unknown model " + name);
   }

   bool HasGradient() const override { return derivatives > 0; }
   bool HasG2() const override { return derivatives == 2; }
   bool HasHessian() const override { return derivatives == 3; }

   Numbers Gradient(const Numbers &p) const override
   {
      if (name == "quadratic") {
         const double x = p[0] - 1.0, y = p[1] + 2.0, z = p[2] - 0.5;
         return {6.0 * x + y, 4.0 * y + x + 0.5 * z, 2.0 * z + 0.5 * y};
      }
      if (name == "valley") {
         const double a = p[1] - c[0] * p[0] * p[0];
         return {-4.0 * c[2] * c[0] * a * p[0] - 2.0 * (c[1] - p[0]), 2.0 * c[2] * a};
      }
      if (name == "well")
         return {4.0 * p[0] * (p[0] * p[0] - 1.0) + 0.3 + p[1], 8.0 * p[1] + p[0]};
      throw std::runtime_error(name + " has no derivatives");
   }

   // The full matrix, as ROOT expects it.
   Numbers Hessian(const Numbers &p) const override
   {
      const Numbers packed = Triangle(p);
      Numbers full;
      for (std::size_t i = 0; i < p.size(); ++i)
         for (std::size_t j = 0; j < p.size(); ++j) {
            const std::size_t row = std::max(i, j), column = std::min(i, j);
            full.push_back(packed[row * (row + 1) / 2 + column]);
         }
      return full;
   }

   // Lower triangle, row by row.
   Numbers Triangle(const Numbers &p) const
   {
      if (name == "quadratic")
         return {6.0, 1.0, 4.0, 0.0, 0.5, 2.0};
      if (name == "valley")
         return {c[2] * (12.0 * c[0] * c[0] * p[0] * p[0] - 4.0 * c[0] * p[1]) + 2.0, -4.0 * c[2] * c[0] * p[0],
                 2.0 * c[2]};
      if (name == "well")
         return {12.0 * p[0] * p[0] - 4.0, 1.0, 8.0};
      throw std::runtime_error(name + " has no derivatives");
   }

   Numbers G2(const Numbers &p) const override
   {
      const Numbers packed = Triangle(p);
      Numbers diagonal;
      for (std::size_t i = 0; i < p.size(); ++i)
         diagonal.push_back(packed[i * (i + 3) / 2]);
      return diagonal;
   }
};

std::string Number(double x)
{
   if (std::isnan(x))
      return "\"nan\"";
   if (std::isinf(x))
      return x > 0 ? "\"inf\"" : "\"-inf\"";
   char text[40];
   std::snprintf(text, sizeof text, "%.17g", x);
   return text;
}

std::string List(const Numbers &values)
{
   std::string text = "[";
   for (const double x : values)
      text += (text.size() > 1 ? "," : "") + Number(x);
   return text + "]";
}

const char *Bool(bool x)
{
   return x ? "true" : "false";
}

std::string Describe(const FunctionMinimum &minimum, long calls)
{
   const auto &state = minimum.UserState();
   Numbers values, errors;
   for (unsigned int i = 0; i < state.Params().size(); ++i) {
      values.push_back(state.Value(i));
      errors.push_back(state.Error(i));
   }
   std::ostringstream out;
   out << "{\"valid\":" << Bool(minimum.IsValid()) << ",\"call_limit\":" << Bool(minimum.HasReachedCallLimit())
       << ",\"above_edm\":" << Bool(minimum.IsAboveMaxEdm()) << ",\"forced\":" << Bool(minimum.HasMadePosDefCovar())
       << ",\"calls\":" << calls << ",\"fval\":" << Number(minimum.Fval()) << ",\"edm\":" << Number(minimum.Edm())
       << ",\"change\":" << (minimum.Error().IsAvailable() ? Number(minimum.Error().Dcovar()) : "null")
       << ",\"values\":" << List(values) << ",\"errors\":" << List(errors) << "}";
   return out.str();
}


template <class T>
std::vector<T> ReadList(std::istream &in)
{
   std::size_t n = 0;
   in >> n;
   std::vector<T> values(n);
   for (T &value : values)
      in >> value;
   return values;
}

std::string Run(const std::string &line)
{
   std::istringstream in(line);
   Model model;
   unsigned int strategy = 0, max_calls = 0;
   double tolerance = 0.0;
   std::string method;
   in >> model.name;
   model.c = ReadList<double>(in);
   in >> model.derivatives >> model.up >> strategy >> tolerance >> max_calls >> method;
   std::size_t n = 0;
   in >> n;
   MnUserParameters parameters;
   for (std::size_t i = 0; i < n; ++i) {
      double value = 0.0, error = 0.0;
      std::string lower, upper;
      int fixed = 0;
      in >> value >> error >> lower >> upper >> fixed;
      parameters.Add("p" + std::to_string(i), value, error);
      if (lower != "none" && upper != "none")
         parameters.SetLimits(i, std::stod(lower), std::stod(upper));
      else if (lower != "none")
         parameters.SetLowerLimit(i, std::stod(lower));
      else if (upper != "none")
         parameters.SetUpperLimit(i, std::stod(upper));
      if (fixed)
         parameters.Fix(i);
   }
   const auto minos = ReadList<unsigned int>(in);
   const auto contour = ReadList<unsigned int>(in);
   int hesse = 0;
   in >> hesse;
   if (!in)
      throw std::runtime_error("incomplete case: " + line);

   const MnStrategy level(strategy);
   auto fit = [&]() -> FunctionMinimum {
      if (method == "migrad")
         return MnMigrad(model, parameters, level)(max_calls, tolerance);
      if (method == "simplex")
         return MnSimplex(model, parameters, level)(max_calls, tolerance);
      if (method == "scan")
         return MnScan(model, parameters, level)(max_calls, tolerance);
      throw std::runtime_error("unknown method " + method);
   };
   FunctionMinimum minimum = fit();
   std::string out = "{\"fit\":" + Describe(minimum, model.TakeCalls());
   if (!minimum.IsValid())
      return out + "}";
   if (!minos.empty()) {
      const MnMinos search(model, minimum, level);
      std::string sides;
      for (const unsigned int parameter : minos) {
         const MinosError error = search.Minos(parameter);
         std::ostringstream side;
         side << (sides.empty() ? "" : ",") << "{\"valid\":[" << Bool(error.LowerValid()) << ","
              << Bool(error.UpperValid()) << "],\"at_limit\":[" << Bool(error.AtLowerLimit()) << ","
              << Bool(error.AtUpperLimit()) << "],\"calls\":" << model.TakeCalls()
              << ",\"errors\":" << List({error.Lower(), error.Upper()}) << "}";
         sides += side.str();
      }
      out += ",\"minos\":[" + sides + "]";
   }
   if (contour.size() == 3) {
      const auto points = MnContours(model, minimum, level).Contour(contour[0], contour[1], contour[2])();
      std::string text;
      for (const auto &point : points)
         text += (text.empty() ? "" : ",") + List({point.first, point.second});
      out += ",\"contour\":{\"calls\":" + std::to_string(model.TakeCalls()) + ",\"points\":[" + text + "]}";
   }
   if (hesse) {
      MnHesse{level}(model, minimum);
      out += ",\"hesse\":" + Describe(minimum, model.TakeCalls());
   }
   return out + "}";
}

int main()
{
   MnPrint::SetGlobalLevel(-1);
   for (std::string line; std::getline(std::cin, line);)
      std::cout << Run(line) << "\n";
}
