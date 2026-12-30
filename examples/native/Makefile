ifeq ($(origin FC),default)
FC = gfortran
endif
PYTHON = python
SRC := $(shell $(PYTHON) -c "import matrixmc.native as n; print(n.source())")
CFLAGS = -std=c99 -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp -I$(SRC)

all: bfss_c bfss_f
matrixmc.o: $(SRC)/matrixmc.c $(SRC)/matrixmc.h $(SRC)/fermion.inc
	$(CC) $(CFLAGS) -c $< -o $@
bfss_c: bfss.c matrixmc.o
	$(CC) $(CFLAGS) $^ -o $@ -lm
bfss_f: $(SRC)/matrixmc.f90 bfss.f90 matrixmc.o
	$(FC) -O2 -fopenmp $^ -o $@ -lm
clean:
	rm -f *.o *.mod bfss_c bfss_f
.PHONY: all clean
