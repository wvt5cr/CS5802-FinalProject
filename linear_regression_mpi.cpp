#include "csv.h"
#include "predict.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include <mpi.h>

void gradient_mpi(
  const std::vector<double>& x_local,
  const std::vector<double>& y_local,
  double a,
  double b,
  double &da,
  double &db
) {
  double da_local = 0.0;
  double db_local = 0.0;
  int N_local = static_cast<int>(x_local.size());

  for (int i = 0; i < N_local; ++i) {
    double e = (a * x_local[i] + b) - y_local[i];
    da_local += e * x_local[i];
    db_local += e;
  }

  MPI_Allreduce(&da_local, &da, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&db_local, &db, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  int N_global = 0;
  MPI_Allreduce(&N_local, &N_global, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

  da *= (2.0 / N_global);
  db *= (2.0 / N_global);
}

void my_GD(
  const std::vector<double>& x_local,
  const std::vector<double>& y_local,
  double step_size,
  double tol,
  int max_iterations,
  double &a,
  double &b
) {
  int rank;

  int n = 0;
  a = 0.0;
  b = 0.0;

  int stop_working = 0;
  while (true) {
    double da, db;
    gradient_mpi(x_local, y_local, a, b, da, db);

    n++;

    if (rank == 0) {
      if (std::max(std::abs(da), std::abs(db)) < tol)
        stop_working = 1;

      if (n > max_iterations) {
        std::cout << "Warning: Maximum iterations reached" << std::endl;
        stop_working = 1;
      }

      a -= step_size * da;
      b -= step_size * db;
    }

    MPI_Bcast(&stop_working, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&a, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&b, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (stop_working)
      break;
  }

  if (rank == 0)
    std::cout << "Iterations: " << n << std::endl;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  std::vector<double> x_all, y_all;
  std::vector<double> x_local, y_local;

  if (rank == 0) {
    io::CSVReader<2> in("data.csv");
    in.read_header(io::ignore_extra_column, "x", "y");

    double xv, yv;
    while (in.read_row(xv, yv)) {
      x_all.push_back(xv);
      y_all.push_back(yv);
    }
  }

  int N = static_cast<int>(x_all.size());
  MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

  int chunk = N / size;
  int remainder = N % size;

  int local_N = chunk + (rank < remainder ? 1 : 0);
  x_local.resize(local_N);
  y_local.resize(local_N);

  std::vector<int> counts(size), displs(size);
  if (rank == 0) {
    int offset = 0;
    for (int i = 0; i < size; ++i) {
      counts[i] = chunk + (i < remainder ? 1 : 0);
      displs[i] = offset;
      offset += counts[i];
    }
  }

  MPI_Scatterv(x_all.data(), counts.data(), displs.data(),
               MPI_DOUBLE, x_local.data(), local_N,
               MPI_DOUBLE, 0, MPI_COMM_WORLD);

  MPI_Scatterv(y_all.data(), counts.data(), displs.data(),
               MPI_DOUBLE, y_local.data(), local_N,
               MPI_DOUBLE, 0, MPI_COMM_WORLD);

  double a, b;
  double step_size = 0.01;
  double tol = 1e-6;
  int max_iterations = 10000;

  auto start = std::chrono::high_resolution_clock::now();
  my_GD(x_local, y_local, step_size, tol, max_iterations, a, b);
  MPI_Barrier(MPI_COMM_WORLD);
  auto stop = std::chrono::high_resolution_clock::now();

  if (rank == 0) {
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);

    std::cout << "Training time: " << duration.count() << " ms" << std::endl;
    std::cout << "a (slope): " << a << std::endl;
    std::cout << "b (intercept): " << b << std::endl;

    std::cout << "Prediction (x=10): " << predict(10, a, b) << std::endl;
  }

  MPI_Finalize();
  return 0;
}
