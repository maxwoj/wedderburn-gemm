# wedderburn-gemm — Zero-Dependency C++20 Build & Verification Makefile
CXX      := clang++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -pedantic
OBJCXX   := clang++
OBJFLAGS := -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Wno-deprecated-declarations
FRAMEWORKS := -framework Metal -framework Foundation -framework MetalPerformanceShaders -framework Accelerate

BUILD_DIR   := build
EXPORT_V01  := exports/cirnomars_v0.1
EXPORT_V02  := exports/cirnomars_v0.2
EXPORT_V03  := exports/cirnomars_v0.3
EXPORT_V04  := exports/cirnomars_v0.4
EXPORT_V05      := exports/cirnomars_v0.5
EXPORT_V05_CUDA := exports/cirnomars_v0.5_cuda
EXPORT_V06      := exports/cirnomars_v0.6
EXPORT_V07      := exports/cirnomars_v0.7
EXPORT_V08      := exports/cirnomars_v0.8
EXPORT_V09      := exports/cirnomars_v0.9
EXPORT_V011     := exports/cirnomars_v0.11
EXPORT_V012     := exports/cirnomars_v0.12
TEST_P0     := $(BUILD_DIR)/test_phase0_wedderburn
WB_COMPILE  := $(BUILD_DIR)/wb_compile
WB_AUTOTUNE := $(BUILD_DIR)/wb_autotune
ROOFLINE    := $(BUILD_DIR)/roofline_metal
TEST_P2     := $(BUILD_DIR)/test_phase2_metal_neon
BENCH_ALL   := $(BUILD_DIR)/bench_all_algebras
TEST_SCRAM  := $(BUILD_DIR)/test_scrambled_gpu
TEST_P3     := $(BUILD_DIR)/test_phase3_v03
TEST_P4     := $(BUILD_DIR)/test_phase4_spinor_v04
TEST_P4B    := $(BUILD_DIR)/test_phase4b_radical
TEST_P5A    := $(BUILD_DIR)/test_phase5a_v05
TEST_P5C    := $(BUILD_DIR)/test_phase5c_cli_radical
TEST_P5B    := $(BUILD_DIR)/test_phase5b_cuda_codegen
TEST_TORT   := $(BUILD_DIR)/test_torture_suite
TEST_TORT_M := $(BUILD_DIR)/test_torture_metal
TEST_P6B    := $(BUILD_DIR)/test_phase6b_opt
TEST_P7     := $(BUILD_DIR)/test_phase7_fused_octonion_mps
TEST_P8     := $(BUILD_DIR)/test_phase8_v08_herk_polar
TEST_P8_CU  := $(BUILD_DIR)/test_phase8_cuda_mock
TEST_P9     := $(BUILD_DIR)/test_phase9_v09_subbyte_metal
TEST_P9_CU  := $(BUILD_DIR)/test_phase9_cuda_nvfp4
TEST_P9_C   := $(BUILD_DIR)/test_phase9_c11_abi
TEST_P9_AT  := $(BUILD_DIR)/test_phase9_autotune
TEST_P10    := $(BUILD_DIR)/test_phase10_abelian_lean
TEST_P10_M  := $(BUILD_DIR)/test_phase10_abelian_metal
TEST_P11_M  := $(BUILD_DIR)/test_phase11_v011_metal_neon
TEST_P11_CU := $(BUILD_DIR)/test_phase11_v011_cuda_bf16
TEST_P11_C  := $(BUILD_DIR)/test_phase11_c11_abi
TEST_P12_M  := $(BUILD_DIR)/test_phase12_v012_gram_ns_metal
TEST_P12_CU := $(BUILD_DIR)/test_phase12_v012_gram_ns_cuda

SRC_HEADERS := src/linalg_fp64.hpp src/algebra_spec.hpp src/maehara_murota.hpp \
               src/bilinear_plan.hpp src/polar_ns5.hpp
CODEGEN_HDR := $(SRC_HEADERS) src/abelian_butterfly.hpp src/polar_v08_codegen.hpp src/gram_ns_v012_codegen.hpp src/subbyte_v09_codegen.hpp src/v011_ext_codegen.hpp src/wb_autotune.hpp src/codegen.hpp src/radical_decomp.hpp src/spec_parser.hpp src/cuda_codegen.hpp src/octonion_plan.hpp src/fused1d_codegen.hpp
P7_HDR      := $(CODEGEN_HDR) src/wedderburn_mps.h

.PHONY: all test test-phase0 generate generate-v02 generate-v03 generate-v04 generate-v05 generate-v05-cuda generate-v06 generate-v07 generate-v08 generate-v09 generate-v011 generate-v012 test-phase2 bench-all test-scrambled-gpu test-phase3 test-phase4 test-phase4b test-phase5a test-phase5b test-phase5c test-torture test-sanitizers test-phase6b test-phase7 test-phase8 test-phase8-cuda test-phase9 test-phase9-cuda test-phase9-c-abi test-phase9-autotune test-phase10 test-phase11 test-phase11-cuda test-phase11-c-abi test-phase12 test-phase12-cuda verify-lean check-clean-release test-cuda roofline clean

all: test-phase0 generate-v02 bench-all

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_P0): tests/test_phase0_wedderburn.cpp $(SRC_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(WB_COMPILE): src/wb_compile.cpp $(CODEGEN_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(WB_AUTOTUNE): src/wb_autotune_cli.cpp src/wb_autotune.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -fno-exceptions -fno-rtti -o $@ $<

generate: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V01) --mvp

generate-v02: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V02) --all

generate-v03: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V03) --all

generate-v04: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V04) --all

generate-v05: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V05) --all

generate-v05-cuda: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V05_CUDA) --all --with-radical --cuda

generate-v06: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V06) --all --with-radical --cuda

generate-v07: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V07) --all --with-radical --cuda --phase7

generate-v08: $(WB_COMPILE)
	./$(WB_COMPILE) $(EXPORT_V08) --all --with-radical --cuda --phase7

generate-v09: $(WB_COMPILE) $(WB_AUTOTUNE) | $(BUILD_DIR)
	./$(WB_AUTOTUNE) --default-sweep --out $(BUILD_DIR)/wb_schedule_lock_v09.json
	./$(WB_COMPILE) $(EXPORT_V09) --all --with-radical --cuda --phase7 --phase9 --autotune-lock $(BUILD_DIR)/wb_schedule_lock_v09.json
	cp $(BUILD_DIR)/wb_schedule_lock_v09.json $(EXPORT_V09)/wb_schedule_lock.json

generate-v011: $(WB_COMPILE) $(WB_AUTOTUNE) | $(BUILD_DIR)
	./$(WB_AUTOTUNE) --default-sweep --out $(BUILD_DIR)/wb_schedule_lock_v011.json
	./$(WB_COMPILE) $(EXPORT_V011) --all --with-radical --cuda --phase7 --phase9 --autotune-lock $(BUILD_DIR)/wb_schedule_lock_v011.json
	cp $(BUILD_DIR)/wb_schedule_lock_v011.json $(EXPORT_V011)/wb_schedule_lock.json

generate-v012: $(WB_COMPILE) $(WB_AUTOTUNE) | $(BUILD_DIR)
	./$(WB_AUTOTUNE) --default-sweep --out $(BUILD_DIR)/wb_schedule_lock_v012.json
	./$(WB_COMPILE) $(EXPORT_V012) --all --with-radical --cuda --phase7 --phase9 --autotune-lock $(BUILD_DIR)/wb_schedule_lock_v012.json
	cp $(BUILD_DIR)/wb_schedule_lock_v012.json $(EXPORT_V012)/wb_schedule_lock.json

$(ROOFLINE): benchmarks/roofline_metal.mm | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P2): tests/test_phase2_metal_neon.mm $(EXPORT_V01)/wedderburn_abi.h $(EXPORT_V01)/wedderburn_cpu.h $(EXPORT_V01)/wedderburn_kernels.metal | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(BENCH_ALL): benchmarks/bench_all_algebras.mm $(EXPORT_V02)/wedderburn_abi.h $(EXPORT_V02)/wedderburn_cpu.h $(EXPORT_V02)/wedderburn_kernels.metal | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_SCRAM): tests/test_scrambled_gpu.mm $(CODEGEN_HDR) | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P3): tests/test_phase3_v03.mm $(EXPORT_V03)/wedderburn_abi.h $(EXPORT_V03)/wedderburn_cpu.h $(EXPORT_V03)/wedderburn_kernels.metal $(SRC_HEADERS) | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P4): tests/test_phase4_spinor_v04.mm $(EXPORT_V04)/wedderburn_abi.h $(EXPORT_V04)/wedderburn_cpu.h $(EXPORT_V04)/wedderburn_kernels.metal $(CODEGEN_HDR) | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P4B): tests/test_phase4b_radical.mm $(CODEGEN_HDR) | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P5A): tests/test_phase5a_v05.mm $(EXPORT_V05)/wedderburn_abi.h $(EXPORT_V05)/wedderburn_cpu.h $(EXPORT_V05)/wedderburn_kernels.metal $(CODEGEN_HDR) | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(BUILD_DIR)/gen_custom/wedderburn_abi.h: $(WB_COMPILE) examples/split_complex.wb examples/cl20.wb examples/pga2d.wb examples/cyclic_c3.wb
	./$(WB_COMPILE) $(BUILD_DIR)/gen_custom --with-radical --spec examples/split_complex.wb --spec examples/cl20.wb --spec examples/pga2d.wb --spec examples/cyclic_c3.wb

$(TEST_P5C): tests/test_phase5c_cli_radical.mm $(BUILD_DIR)/gen_custom/wedderburn_abi.h $(CODEGEN_HDR) | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(BUILD_DIR)/gen_cuda/wedderburn_cuda.cuh: $(WB_COMPILE)
	./$(WB_COMPILE) $(BUILD_DIR)/gen_cuda --all --with-radical --cuda

$(TEST_P5B): tests/test_phase5b_cuda_codegen.cpp $(BUILD_DIR)/gen_cuda/wedderburn_cuda.cuh $(CODEGEN_HDR) | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -o $@ $<

$(TEST_TORT): tests/test_torture_suite.cpp $(BUILD_DIR)/gen_cuda/wedderburn_cuda.cuh $(CODEGEN_HDR) | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -o $@ $<

$(TEST_TORT_M): tests/test_torture_metal.mm $(EXPORT_V05)/wedderburn_abi.h $(EXPORT_V05)/wedderburn_cpu.h $(EXPORT_V05)/wedderburn_kernels.metal $(SRC_HEADERS) | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P6B): tests/test_phase6b_opt.mm $(EXPORT_V06)/wedderburn_abi.h $(EXPORT_V06)/wedderburn_cpu.h $(EXPORT_V06)/wedderburn_kernels.metal $(CODEGEN_HDR) | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P7): tests/test_phase7_fused_octonion_mps.mm $(P7_HDR) examples/cl31.wb | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P8): tests/test_phase8_v08_herk_polar.mm $(EXPORT_V08)/wedderburn_abi.h $(EXPORT_V08)/wedderburn_cpu.h $(EXPORT_V08)/wedderburn_kernels.metal | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P8_CU): tests/test_phase8_cuda_mock.cpp $(EXPORT_V08)/wedderburn_cuda.cuh $(EXPORT_V08)/wedderburn_abi.h $(EXPORT_V08)/wedderburn_cpu.h | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -o $@ $<

$(TEST_P9): tests/test_phase9_v09_subbyte_metal.mm $(EXPORT_V09)/wedderburn_abi.h $(EXPORT_V09)/wedderburn_cpu.h $(EXPORT_V09)/wedderburn_kernels.metal | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P9_CU): tests/test_phase9_cuda_nvfp4.cpp $(EXPORT_V09)/wedderburn_cuda.cuh $(EXPORT_V09)/wedderburn_abi.h $(EXPORT_V09)/wedderburn_cpu.h | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -o $@ $<

$(TEST_P9_C): tests/test_phase9_c11_caller.c tests/test_phase9_c_api_impl.cpp $(EXPORT_V09)/wedderburn_c_api.h $(EXPORT_V09)/wedderburn_abi.h $(EXPORT_V09)/wedderburn_cpu.h $(EXPORT_V09)/wedderburn_octonion.h | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -fno-exceptions -fno-rtti -Wall -Wextra -Werror -c tests/test_phase9_c_api_impl.cpp -o $(BUILD_DIR)/test_phase9_c_api_impl.o
	clang -std=c11 -O2 -Wall -Wextra -Werror -c tests/test_phase9_c11_caller.c -o $(BUILD_DIR)/test_phase9_c11_caller.o
	$(CXX) -std=c++20 -O2 -fno-exceptions -fno-rtti $(BUILD_DIR)/test_phase9_c_api_impl.o $(BUILD_DIR)/test_phase9_c11_caller.o -o $@

$(TEST_P9_AT): tests/test_phase9_autotune.cpp src/wb_autotune.hpp $(WB_AUTOTUNE) $(WB_COMPILE) | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -fno-exceptions -fno-rtti -Wall -Wextra -Werror -pedantic -o $@ $<

$(TEST_P10): tests/test_phase10_abelian_lean.cpp src/abelian_butterfly.hpp src/spec_parser.hpp src/bilinear_plan.hpp src/octonion_plan.hpp formal/lean4/WedderburnCerts.lean examples/boolean32.wb examples/cyclic32.wb | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(TEST_P10_M): tests/test_phase10_abelian_metal.mm src/abelian_butterfly.hpp src/spec_parser.hpp examples/boolean32.wb examples/cyclic32.wb | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P11_M): tests/test_phase11_v011_metal_neon.mm $(EXPORT_V011)/wedderburn_abi.h $(EXPORT_V011)/wedderburn_cpu.h $(EXPORT_V011)/wedderburn_kernels.metal | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P11_CU): tests/test_phase11_v011_cuda_bf16.cpp $(EXPORT_V011)/wedderburn_cuda.cuh $(EXPORT_V011)/wedderburn_abi.h $(EXPORT_V011)/wedderburn_cpu.h | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -o $@ $<

$(TEST_P11_C): tests/test_phase11_c11_caller.c tests/test_phase11_c_api_impl.cpp $(EXPORT_V011)/wedderburn_c_api.h $(EXPORT_V011)/wedderburn_abi.h $(EXPORT_V011)/wedderburn_cpu.h | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -fno-exceptions -fno-rtti -Wall -Wextra -Werror -c tests/test_phase11_c_api_impl.cpp -o $(BUILD_DIR)/test_phase11_c_api_impl.o
	clang -std=c11 -O2 -Wall -Wextra -Werror -c tests/test_phase11_c11_caller.c -o $(BUILD_DIR)/test_phase11_c11_caller.o
	$(CXX) -std=c++20 -O2 -fno-exceptions -fno-rtti $(BUILD_DIR)/test_phase11_c_api_impl.o $(BUILD_DIR)/test_phase11_c11_caller.o -o $@

$(TEST_P12_M): tests/test_phase12_v012_gram_ns_metal.mm $(EXPORT_V012)/wedderburn_abi.h $(EXPORT_V012)/wedderburn_cpu.h $(EXPORT_V012)/wedderburn_kernels.metal | $(BUILD_DIR)
	$(OBJCXX) $(OBJFLAGS) $(FRAMEWORKS) -o $@ $<

$(TEST_P12_CU): tests/test_phase12_v012_gram_ns_cuda.cpp $(EXPORT_V012)/wedderburn_cuda.cuh $(EXPORT_V012)/wedderburn_abi.h $(EXPORT_V012)/wedderburn_cpu.h | $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -o $@ $<

test-phase0: $(TEST_P0)
	./$(TEST_P0)

test-phase2: generate $(TEST_P2)
	./$(TEST_P2)

bench-all: generate-v02 $(BENCH_ALL)
	./$(BENCH_ALL)

test-scrambled-gpu: $(TEST_SCRAM)
	./$(TEST_SCRAM)

test-phase3: generate-v03 $(TEST_P3)
	./$(TEST_P3)

test-phase4: generate-v04 $(TEST_P4)
	./$(TEST_P4)

test-phase4b: $(TEST_P4B)
	./$(TEST_P4B)

test-phase5a: $(TEST_P5A)
	./$(TEST_P5A)

test-phase5c: $(TEST_P5C)
	./$(TEST_P5C)

test-phase5b: $(TEST_P5B)
	./$(TEST_P5B)

test-torture: $(TEST_TORT) $(TEST_TORT_M)
	./$(TEST_TORT)
	./$(TEST_TORT_M)

test-phase6b: $(TEST_P6B)
	./$(TEST_P6B)

test-phase7: $(TEST_P7)
	./$(TEST_P7)

test-phase8-cuda: $(TEST_P8_CU)
	./$(TEST_P8_CU)

test-phase8: $(TEST_P8) $(TEST_P8_CU)
	./$(TEST_P8)
	./$(TEST_P8_CU)

test-phase9-cuda: $(TEST_P9_CU)
	./$(TEST_P9_CU)

test-phase9-c-abi: $(TEST_P9_C)
	./$(TEST_P9_C)

test-phase9-autotune: $(TEST_P9_AT)
	./$(TEST_P9_AT)

test-phase9: $(TEST_P9) $(TEST_P9_CU) $(TEST_P9_C) $(TEST_P9_AT)
	./$(TEST_P9)
	./$(TEST_P9_CU)
	./$(TEST_P9_C)
	./$(TEST_P9_AT)

verify-lean:
	./tools/verify_lean_certs.sh

test-phase10: $(TEST_P10) $(TEST_P10_M) verify-lean
	./$(TEST_P10)
	./$(TEST_P10_M)

test-phase11-cuda: $(TEST_P11_CU)
	./$(TEST_P11_CU)

test-phase11-c-abi: $(TEST_P11_C)
	./$(TEST_P11_C)

test-phase11: $(TEST_P11_M) $(TEST_P11_CU) $(TEST_P11_C)
	./$(TEST_P11_M)
	./$(TEST_P11_CU)
	./$(TEST_P11_C)

test-phase12-cuda: $(TEST_P12_CU)
	./$(TEST_P12_CU)

test-phase12: $(TEST_P12_M) $(TEST_P12_CU)
	./$(TEST_P12_M)
	./$(TEST_P12_CU)

check-clean-release:
	./tools/check_clean_release.sh

SAN_FLAGS := -std=c++20 -O1 -g -fsanitize=undefined,bounds -fno-sanitize-recover=all -fno-omit-frame-pointer -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG -Wall -Wextra -Werror
test-sanitizers: $(BUILD_DIR)/gen_cuda/wedderburn_cuda.cuh | $(BUILD_DIR)
	$(CXX) $(SAN_FLAGS) -o $(BUILD_DIR)/wb_compile_san src/wb_compile.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/wb_compile_san $(BUILD_DIR)/gen_san --all --with-radical --cuda --spec examples/split_complex.wb --spec examples/cl20.wb --spec examples/pga2d.wb --spec examples/cyclic_c3.wb --spec examples/cl31.wb
	$(CXX) $(SAN_FLAGS) -o $(BUILD_DIR)/test_phase0_san tests/test_phase0_wedderburn.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase0_san
	$(CXX) $(SAN_FLAGS) -pthread -o $(BUILD_DIR)/test_torture_san tests/test_torture_suite.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_torture_san
	$(CXX) $(SAN_FLAGS) -pthread -o $(BUILD_DIR)/test_phase5b_san tests/test_phase5b_cuda_codegen.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase5b_san
	$(CXX) $(SAN_FLAGS) -pthread -o $(BUILD_DIR)/test_phase8_cu_san tests/test_phase8_cuda_mock.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase8_cu_san
	$(CXX) $(SAN_FLAGS) -pthread -o $(BUILD_DIR)/test_phase9_cu_san tests/test_phase9_cuda_nvfp4.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase9_cu_san
	$(CXX) $(SAN_FLAGS) -fno-exceptions -fno-rtti -o $(BUILD_DIR)/test_phase9_at_san tests/test_phase9_autotune.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase9_at_san
	$(CXX) $(SAN_FLAGS) -fno-exceptions -fno-rtti -c tests/test_phase9_c_api_impl.cpp -o $(BUILD_DIR)/test_phase9_c_impl_san.o
	clang -std=c11 -O1 -g -fsanitize=undefined,bounds -fno-sanitize-recover=all -Wall -Wextra -Werror -c tests/test_phase9_c11_caller.c -o $(BUILD_DIR)/test_phase9_c_call_san.o
	$(CXX) $(SAN_FLAGS) -fno-exceptions -fno-rtti $(BUILD_DIR)/test_phase9_c_impl_san.o $(BUILD_DIR)/test_phase9_c_call_san.o -o $(BUILD_DIR)/test_phase9_c_san
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase9_c_san
	$(CXX) $(SAN_FLAGS) -o $(BUILD_DIR)/test_phase10_san tests/test_phase10_abelian_lean.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase10_san
	$(CXX) $(SAN_FLAGS) -pthread -o $(BUILD_DIR)/test_phase11_cu_san tests/test_phase11_v011_cuda_bf16.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase11_cu_san
	$(CXX) $(SAN_FLAGS) -fno-exceptions -fno-rtti -c tests/test_phase11_c_api_impl.cpp -o $(BUILD_DIR)/test_phase11_c_impl_san.o
	clang -std=c11 -O1 -g -fsanitize=undefined,bounds -fno-sanitize-recover=all -Wall -Wextra -Werror -c tests/test_phase11_c11_caller.c -o $(BUILD_DIR)/test_phase11_c_call_san.o
	$(CXX) $(SAN_FLAGS) -fno-exceptions -fno-rtti $(BUILD_DIR)/test_phase11_c_impl_san.o $(BUILD_DIR)/test_phase11_c_call_san.o -o $(BUILD_DIR)/test_phase11_c_san
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase11_c_san
	$(CXX) $(SAN_FLAGS) -pthread -o $(BUILD_DIR)/test_phase12_cu_san tests/test_phase12_v012_gram_ns_cuda.cpp
	MallocGuardEdges=1 MallocScribble=1 ./$(BUILD_DIR)/test_phase12_cu_san

test-cuda: $(BUILD_DIR)/gen_cuda/wedderburn_cuda.cuh
	nvcc -O3 -std=c++20 -arch=native tests/test_cuda_parity.cu -lcublas -o $(BUILD_DIR)/test_cuda_parity
	./$(BUILD_DIR)/test_cuda_parity

roofline: $(ROOFLINE)
	./$(ROOFLINE)

test: test-phase0 test-phase4b test-phase5a test-phase5b test-phase5c test-scrambled-gpu test-torture test-phase6b test-phase7 test-phase8 test-phase9 test-phase10 test-phase11 test-phase12 check-clean-release

clean:
	rm -rf $(BUILD_DIR)
