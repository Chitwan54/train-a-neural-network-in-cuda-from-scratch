NVCC ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17
TARGET := mlp

.PHONY: all run clean

all: $(TARGET)

$(TARGET): src/main.cu src/mlp.cuh src/kernels.cuh src/cuda_utils.cuh
	$(NVCC) $(NVCCFLAGS) src/main.cu -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
