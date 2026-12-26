NVCC = nvcc
NVFLAGS = -Iinstantgs --expt-relaxed-constexpr -std=c++17 -arch=sm_86 -O3 --ptxas-options=-v --ftz=true -lineinfo -Xcompiler -fPIC
SRC = common/radix_sort.cu training/loss.cu online.cu
OBJ = $(addprefix build/,$(SRC:=.o))
all: build/libdisc.so
build/libdisc.so: $(OBJ)
	$(NVCC) -shared -Xlinker -z -Xlinker defs $^ -o $@.tmp
	mv $@.tmp $@
build/%.o: instantgs/%
	@mkdir -p $(@D)
	$(NVCC) $(NVFLAGS) -MMD -MF $@.d -c $< -o $@
-include $(OBJ:=.d)
