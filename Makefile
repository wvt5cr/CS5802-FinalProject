# Compiler settings
CXX = g++
MPICXX = mpicxx
CXXFLAGS = -std=c++17 -O3 -march=native -I fast-cpp-csv-parser

# Source files
SEQ_SRC = linear_regression_sequential.cpp predict.cpp
PTH_SRC = linear_regression_pthreads.cpp predict.cpp
MPI_SRC = linear_regression_mpi.cpp predict.cpp

# Targets
SEQ_TARGET = linear_regression_sequential
PTH_TARGET = linear_regression_pthreads
MPI_TARGET = linear_regression_mpi

# Default target
all: $(SEQ_TARGET) $(MPI_TARGET) $(PTH_TARGET)

sequential: $(SEQ_TARGET)

mpi: $(MPI_TARGET)

pthreads: $(PTH_TARGET)

$(SEQ_TARGET): $(SEQ_SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(MPI_TARGET): $(MPI_SRC)
	$(MPICXX) $(CXXFLAGS) -o $@ $^

$(PTH_TARGET): $(PTH_SRC)
	$(MPICXX) $(CXXFLAGS) -o $@ $^

# Clean
clean:
	rm -f $(SEQ_TARGET) $(MPI_TARGET)
