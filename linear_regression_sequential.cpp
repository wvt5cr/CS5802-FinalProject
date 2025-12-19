#include "csv.h"
#include "predict.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

void gradient(
  const std::vector<double>& x,
  const std::vector<double>& y,
  double a,
  double b,
  double &da,
  double &db
) {
  int N = x.size();
  da = 0.0;
  db = 0.0;

  for (int i = 0; i < N; ++i) {
    double e = (a * x[i] + b) - y[i];
    da += e * x[i];
    db += e;
  }

  da *= (2.0 / N);
  db *= (2.0 / N);
}

void my_GD(
  const std::vector<double>& x,
  const std::vector<double>& y,
  double step_size,
  double tol,
  int max_iters,
  double &a,
  double &b
) {
  int n = 0;
  a = 0.0;
  b = 0.0;

  while (true) {
    double da, db;
    gradient(x, y, a, b, da, db);

    n++;

    if (std::max(std::abs(da), std::abs(db)) < tol)
      break;

    if (n > max_iters) {
      std::cout << "Warning: Maximum iterations reached" << std::endl;
      break;
    }

    a -= step_size * da;
    b -= step_size * db;
  }

  std::cout << "Iterations: " << n << std::endl;
}

int main() {
  std::vector<double> x, y;

  // Read CSV
  io::CSVReader<2> in("data.csv");
  in.read_header(io::ignore_extra_column, "x", "y");

  double xv, yv;
  while (in.read_row(xv, yv)) {
    x.push_back(xv);
    y.push_back(yv);
  }

  double a, b;
  double step_size = 0.01;
  double tol = 1e-6;
  int max_iters = 10000;

  auto start = std::chrono::high_resolution_clock::now();
  my_GD(x, y, step_size, tol, max_iters, a, b);
  auto stop = std::chrono::high_resolution_clock::now();

  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);

  std::cout << "Training time: " << duration.count() << " ms" << std::endl;
  std::cout << "a (slope): " << a << std::endl;
  std::cout << "b (intercept): " << b << std::endl;

  std::cout << "Prediction (x=10): " << predict(10, a, b) << std::endl;

  return 0;
}

