package mlx

// #include <stdlib.h>
// #include "generated.h"
import "C"

import (
	"sync"
	"unsafe"
)

var (
	moeExpertMapMetalKernelOnce sync.Once
	moeExpertMapMetalKernel     C.mlx_fast_metal_kernel
	moeExpertMapMetalDisabled   bool

	nvfp4MoEMappedMetalKernelOnce sync.Once
	nvfp4MoEMappedMetalKernel     C.mlx_fast_metal_kernel
	nvfp4MoEMappedMetalDisabled   bool

	mxfp8MoEMappedMetalKernelOnce sync.Once
	mxfp8MoEMappedMetalKernel     C.mlx_fast_metal_kernel
	mxfp8MoEMappedMetalDisabled   bool
)

const nemotronMoEMappedMetalKernelHeader = `
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#define NEMOTRON_FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

inline half nemotron_nvfp4_value(uint nibble) {
  half v = as_type<half>(ushort((nibble & 7) << 9));
  v *= 16384.0h;
  return (nibble & 8) ? -v : v;
}

inline half nemotron_nvfp4_scale(uint8_t sb) {
  half scale = as_type<half>(ushort(uint16_t(sb & 127) << 7));
  scale *= 256.0h;
  return (sb & 128) ? -scale : scale;
}

inline half nemotron_mxfp8_value(uint8_t b) {
  return nemotron_nvfp4_scale(b);
}

inline float nemotron_mxfp8_scale(uint8_t sb) {
  uint32_t out = (sb == 0) ? 0x400000u : (uint32_t(sb) << 23);
  return as_type<float>(out);
}
`

const moeExpertMapMetalKernelSource = `
constexpr int Threads = 256;

auto expert = threadgroup_position_in_grid.x;
if (expert >= E) {
  return;
}
auto tid = thread_index_in_threadgroup;
constexpr int Total = T * TopK;

threadgroup int local_counts[Threads];

uint n = 0;
for (int flat = int(tid); flat < Total; flat += Threads) {
  if (uint(indices[flat]) == expert) {
    n++;
  }
}
local_counts[tid] = int(n);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint offset = 1; offset < Threads; offset <<= 1) {
  int add = 0;
  if (tid >= offset) {
    add = local_counts[tid - offset];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  local_counts[tid] += add;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

int out = local_counts[tid] - int(n);
if (tid == Threads - 1) {
  counts[expert] = local_counts[tid];
}

for (int flat = int(tid); flat < Total; flat += Threads) {
  if (uint(indices[flat]) == expert) {
    ids[size_t(expert) * T + out] = flat;
    out++;
  }
}
`

const nvfp4MoEMappedMetalKernelSource = `
constexpr int NR0 = 64;
constexpr int NR1 = 32;
constexpr int NK = 32;
constexpr int NL0 = NK / 16;
constexpr int NL1 = NK / 8;

const int expert = int(threadgroup_position_in_grid.z);
const int r1 = int(threadgroup_position_in_grid.x) * NR1;
const int r0 = int(threadgroup_position_in_grid.y) * NR0;
if (expert >= E || r0 >= N) {
  return;
}

const int count = int(counts[expert]);
if (r1 >= count) {
  return;
}

const short tiitg = short(thread_index_in_threadgroup);
const short tiisg = short(thread_index_in_simdgroup);
const short sgitg = short(simdgroup_index_in_threadgroup);

const short nr0 = short((N - r0 < NR0) ? (N - r0) : NR0);
const short nr1 = short((count - r1 < NR1) ? (count - r1) : NR1);

const short lr0 = short(((tiitg / NL0) < nr0) ? (tiitg / NL0) : (nr0 - 1));
const short lr1 = short(((tiitg / NL1) < nr1) ? (tiitg / NL1) : (nr1 - 1));
const short il0 = short(tiitg % NL0);
const short iy = short(8 * (tiitg % NL1));

threadgroup half sa[NR0 * NK];
threadgroup half sb[NR1 * NK];
threadgroup float temp[NR1 * NR0];

const device uint8_t* wb = reinterpret_cast<const device uint8_t*>(w);
const size_t k_bytes = K / 2;
const size_t k_groups = K / 16;

	auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
	auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));

	mpp::tensor_ops::matmul2d<
	  mpp::tensor_ops::matmul2d_descriptor(
	    NR1, NR0, NK, false, true, false,
	    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
	  execution_simdgroups<4>> mm;

	auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

for (int loop_k = 0; loop_k < K; loop_k += NK) {
  const int col = r0 + lr0;
  const int k0 = loop_k + 16 * il0;
  const size_t w_base = (size_t(expert) * N + col) * k_bytes + size_t(k0 / 2);
  const size_t s_base = (size_t(expert) * N + col) * k_groups + size_t(k0 / 16);
  const half scale = nemotron_nvfp4_scale(scales[s_base]);

  threadgroup_barrier(mem_flags::mem_threadgroup);

  NEMOTRON_FOR_UNROLL (short i = 0; i < 16; i++) {
    const short sx = short(2 * il0 + i / 8);
    const short sy = short((tiitg / NL0) / 8);
	    const short lx = short(i % 8);
	    const short ly = short((tiitg / NL0) % 8);

	    const uint8_t packed = wb[w_base + size_t(i / 2)];
	    const uint nibble = ((i & 1) == 0) ? uint(packed & 0x0f) : uint((packed >> 4) & 0x0f);
	    *(sa + NK * (8 * sy + ly) + 8 * sx + lx) = scale * nemotron_nvfp4_value(nibble);
  }

  const int id = ids[size_t(expert) * T + size_t(r1 + lr1)];
  const int token = id / TopK;
  const int slot = id - token * TopK;
	  const int inputSlot = InputSlots == 1 ? 0 : slot;
	  const short sx = short(tiitg % NL1);
	  const short sy = short((tiitg / NL1) / 8);
	  const short ly = short((tiitg / NL1) % 8);
	  const size_t x_base = (size_t(token) * InputSlots + size_t(inputSlot)) * K + size_t(loop_k + iy);

  NEMOTRON_FOR_UNROLL (short i = 0; i < 8; i++) {
    float xv = float(x[x_base + i]);
    if (ApplyReluSquared != 0) {
      xv = (xv > 0.0f) ? (xv * xv) : 0.0f;
    }
	    *(sb + NK * (8 * sy + ly) + 8 * sx + i) = half(xv);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

	  auto sA = tA.slice(0, 0);
	  auto sB = tB.slice(0, 0);
	  mm.run(sB, sA, cT);
	}

threadgroup_barrier(mem_flags::mem_threadgroup);

	auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(temp, dextents<int32_t, 2>(NR0, NR1));
	cT.store(tC);

threadgroup_barrier(mem_flags::mem_threadgroup);

for (short j = sgitg; j < nr1; j += 4) {
  const int id = ids[size_t(expert) * T + size_t(r1 + j)];
  const int token = id / TopK;
  const int slot = id - token * TopK;
  device OutT* dst = y + (size_t(token) * TopK + size_t(slot)) * N + size_t(r0);
  threadgroup float* src = temp + int(j) * NR0;
  int i = tiisg;
  for (; i < nr0; i += 32) {
    dst[i] = static_cast<OutT>(src[i]);
  }
}
`

const mxfp8MoEMappedMetalKernelSource = `
constexpr int NR0 = 64;
constexpr int NR1 = 32;
constexpr int NK = 32;
constexpr int NL0 = NK / 16;
constexpr int NL1 = NK / 8;

const int expert = int(threadgroup_position_in_grid.z);
const int r1 = int(threadgroup_position_in_grid.x) * NR1;
const int r0 = int(threadgroup_position_in_grid.y) * NR0;
if (expert >= E || r0 >= N) {
  return;
}

const int count = int(counts[expert]);
if (r1 >= count) {
  return;
}

const short tiitg = short(thread_index_in_threadgroup);
const short tiisg = short(thread_index_in_simdgroup);
const short sgitg = short(simdgroup_index_in_threadgroup);

const short nr0 = short((N - r0 < NR0) ? (N - r0) : NR0);
const short nr1 = short((count - r1 < NR1) ? (count - r1) : NR1);

const short lr0 = short(((tiitg / NL0) < nr0) ? (tiitg / NL0) : (nr0 - 1));
const short lr1 = short(((tiitg / NL1) < nr1) ? (tiitg / NL1) : (nr1 - 1));
const short il0 = short(tiitg % NL0);
const short iy = short(8 * (tiitg % NL1));

threadgroup half sa[NR0 * NK];
threadgroup half sb[NR1 * NK];
threadgroup float temp[NR1 * NR0];

const device uint8_t* wb = reinterpret_cast<const device uint8_t*>(w);
const size_t k_bytes = K;
const size_t k_groups = K / 32;

	auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
	auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NR1, NK));

	mpp::tensor_ops::matmul2d<
	  mpp::tensor_ops::matmul2d_descriptor(
	    NR1, NR0, NK, false, true, false,
	    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
	  execution_simdgroups<4>> mm;

	auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

for (int loop_k = 0; loop_k < K; loop_k += NK) {
  const int col = r0 + lr0;
  const int k0 = loop_k + 16 * il0;
  const size_t w_base = (size_t(expert) * N + col) * k_bytes + size_t(k0);
  const size_t s_base = (size_t(expert) * N + col) * k_groups + size_t(loop_k / 32);
  const float scale = nemotron_mxfp8_scale(scales[s_base]);

  threadgroup_barrier(mem_flags::mem_threadgroup);

  NEMOTRON_FOR_UNROLL (short i = 0; i < 16; i++) {
    const short sx = short(2 * il0 + i / 8);
    const short sy = short((tiitg / NL0) / 8);
	    const short lx = short(i % 8);
	    const short ly = short((tiitg / NL0) % 8);

	    const uint8_t packed = wb[w_base + size_t(i)];
	    *(sa + NK * (8 * sy + ly) + 8 * sx + lx) = half(scale * float(nemotron_mxfp8_value(packed)));
	  }

  const int id = ids[size_t(expert) * T + size_t(r1 + lr1)];
  const int token = id / TopK;
  const int slot = id - token * TopK;
	  const int inputSlot = InputSlots == 1 ? 0 : slot;
	  const short sx = short(tiitg % NL1);
	  const short sy = short((tiitg / NL1) / 8);
	  const short ly = short((tiitg / NL1) % 8);
	  const size_t x_base = (size_t(token) * InputSlots + size_t(inputSlot)) * K + size_t(loop_k + iy);

  NEMOTRON_FOR_UNROLL (short i = 0; i < 8; i++) {
    float xv = float(x[x_base + i]);
    if (ApplyReluSquared != 0) {
      xv = (xv > 0.0f) ? (xv * xv) : 0.0f;
    }
	    *(sb + NK * (8 * sy + ly) + 8 * sx + i) = half(xv);
	  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

	  auto sA = tA.slice(0, 0);
	  auto sB = tB.slice(0, 0);
	  mm.run(sB, sA, cT);
	}

threadgroup_barrier(mem_flags::mem_threadgroup);

	auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(temp, dextents<int32_t, 2>(NR0, NR1));
	cT.store(tC);

threadgroup_barrier(mem_flags::mem_threadgroup);

for (short j = sgitg; j < nr1; j += 4) {
  const int id = ids[size_t(expert) * T + size_t(r1 + j)];
  const int token = id / TopK;
  const int slot = id - token * TopK;
  device OutT* dst = y + (size_t(token) * TopK + size_t(slot)) * N + size_t(r0);
  threadgroup float* src = temp + int(j) * NR0;
  int i = tiisg;
  for (; i < nr0; i += 32) {
    dst[i] = static_cast<OutT>(src[i]);
  }
}
`

func initMoEExpertMapMetalKernel() {
	inputs, freeInputs, ok := cStringVector([]string{"indices"})
	if !ok {
		moeExpertMapMetalDisabled = true
		freeInputs()
		return
	}
	defer freeInputs()

	outputs, freeOutputs, ok := cStringVector([]string{"counts", "ids"})
	if !ok {
		moeExpertMapMetalDisabled = true
		freeOutputs()
		return
	}
	defer freeOutputs()

	cName := C.CString("nemotron_moe_expert_map")
	defer C.free(unsafe.Pointer(cName))
	cSource := C.CString(moeExpertMapMetalKernelSource)
	defer C.free(unsafe.Pointer(cSource))
	cHeader := C.CString("")
	defer C.free(unsafe.Pointer(cHeader))

	moeExpertMapMetalKernel = C.mlx_fast_metal_kernel_new(
		cName,
		inputs,
		outputs,
		cSource,
		cHeader,
		C.bool(true),
		C.bool(false),
	)
}

func initNVFP4MoEMappedMetalKernel() {
	inputs, freeInputs, ok := cStringVector([]string{"x", "w", "scales", "counts", "ids"})
	if !ok {
		nvfp4MoEMappedMetalDisabled = true
		freeInputs()
		return
	}
	defer freeInputs()

	outputs, freeOutputs, ok := cStringVector([]string{"y"})
	if !ok {
		nvfp4MoEMappedMetalDisabled = true
		freeOutputs()
		return
	}
	defer freeOutputs()

	cName := C.CString("nemotron_nvfp4_moe_mapped")
	defer C.free(unsafe.Pointer(cName))
	cSource := C.CString(nvfp4MoEMappedMetalKernelSource)
	defer C.free(unsafe.Pointer(cSource))
	cHeader := C.CString(nemotronMoEMappedMetalKernelHeader)
	defer C.free(unsafe.Pointer(cHeader))

	nvfp4MoEMappedMetalKernel = C.mlx_fast_metal_kernel_new(
		cName,
		inputs,
		outputs,
		cSource,
		cHeader,
		C.bool(true),
		C.bool(false),
	)
}

func initMXFP8MoEMappedMetalKernel() {
	inputs, freeInputs, ok := cStringVector([]string{"x", "w", "scales", "counts", "ids"})
	if !ok {
		mxfp8MoEMappedMetalDisabled = true
		freeInputs()
		return
	}
	defer freeInputs()

	outputs, freeOutputs, ok := cStringVector([]string{"y"})
	if !ok {
		mxfp8MoEMappedMetalDisabled = true
		freeOutputs()
		return
	}
	defer freeOutputs()

	cName := C.CString("nemotron_mxfp8_moe_mapped")
	defer C.free(unsafe.Pointer(cName))
	cSource := C.CString(mxfp8MoEMappedMetalKernelSource)
	defer C.free(unsafe.Pointer(cSource))
	cHeader := C.CString(nemotronMoEMappedMetalKernelHeader)
	defer C.free(unsafe.Pointer(cHeader))

	mxfp8MoEMappedMetalKernel = C.mlx_fast_metal_kernel_new(
		cName,
		inputs,
		outputs,
		cSource,
		cHeader,
		C.bool(true),
		C.bool(false),
	)
}

func addMoEExpertMapTemplateArgs(cfg C.mlx_fast_metal_kernel_config, tokens, topK, experts int) bool {
	for _, tpl := range []struct {
		name  string
		value int
	}{
		{name: "T", value: tokens},
		{name: "TopK", value: topK},
		{name: "E", value: experts},
	} {
		cn := C.CString(tpl.name)
		rc := C.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, cn, C.int(tpl.value))
		C.free(unsafe.Pointer(cn))
		if rc != 0 {
			return false
		}
	}
	return true
}

func addMoEMappedTemplateArgs(cfg C.mlx_fast_metal_kernel_config, tokens, topK, inputSlots, experts, N, K int, outDType DType, applyReluSquared bool) bool {
	for _, tpl := range []struct {
		name  string
		value int
	}{
		{name: "T", value: tokens},
		{name: "TopK", value: topK},
		{name: "InputSlots", value: inputSlots},
		{name: "E", value: experts},
		{name: "N", value: N},
		{name: "K", value: K},
		{name: "ApplyReluSquared", value: boolToInt(applyReluSquared)},
	} {
		cn := C.CString(tpl.name)
		rc := C.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, cn, C.int(tpl.value))
		C.free(unsafe.Pointer(cn))
		if rc != 0 {
			return false
		}
	}

	cn := C.CString("OutT")
	rc := C.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, cn, C.mlx_dtype(outDType))
	C.free(unsafe.Pointer(cn))
	return rc == 0
}

func boolToInt(v bool) int {
	if v {
		return 1
	}
	return 0
}

func moeExpertMapValidate(indices *Array, experts int) (tokens, topK int, ok bool) {
	if indices == nil || experts <= 0 {
		return 0, 0, false
	}
	if indices.DType() != DTypeInt32 && indices.DType() != DTypeUint32 {
		return 0, 0, false
	}
	dims := indices.Dims()
	if len(dims) != 2 || dims[0] <= 0 || dims[1] <= 0 {
		return 0, 0, false
	}
	return dims[0], dims[1], true
}

// FastMoEExpertMap builds llama.cpp-style per-expert token maps from
// unsorted top-k expert indices. The ids output is shaped [experts, tokens]
// and stores token*topK+slot for the first counts[expert] entries. It returns
// ok=false for unsupported backends or shapes so callers can use built-in MLX
// gather matmul fallbacks.
func FastMoEExpertMap(indices *Array, experts int) (counts, ids *Array, ok bool) {
	if !MetalIsAvailable() {
		return nil, nil, false
	}
	if moeExpertMapMetalDisabled {
		return nil, nil, false
	}
	tokens, topK, ok := moeExpertMapValidate(indices, experts)
	if !ok {
		return nil, nil, false
	}

	moeExpertMapMetalKernelOnce.Do(initMoEExpertMapMetalKernel)
	if moeExpertMapMetalDisabled {
		return nil, nil, false
	}

	cfg := C.mlx_fast_metal_kernel_config_new()
	defer C.mlx_fast_metal_kernel_config_free(cfg)
	if !addMoEExpertMapTemplateArgs(cfg, tokens, topK, experts) {
		return nil, nil, false
	}

	countShape := []C.int{C.int(experts)}
	if C.mlx_fast_metal_kernel_config_add_output_arg(cfg, unsafe.SliceData(countShape), C.size_t(len(countShape)), C.mlx_dtype(DTypeInt32)) != 0 {
		return nil, nil, false
	}
	idsShape := []C.int{C.int(experts), C.int(tokens)}
	if C.mlx_fast_metal_kernel_config_add_output_arg(cfg, unsafe.SliceData(idsShape), C.size_t(len(idsShape)), C.mlx_dtype(DTypeInt32)) != 0 {
		return nil, nil, false
	}
	if C.mlx_fast_metal_kernel_config_set_grid(cfg, C.int(experts*256), 1, 1) != 0 {
		return nil, nil, false
	}
	if C.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1) != 0 {
		return nil, nil, false
	}

	inputs := []C.mlx_array{indices.ctx}
	inVec := C.mlx_vector_array_new_data(unsafe.SliceData(inputs), C.size_t(len(inputs)))
	defer C.mlx_vector_array_free(inVec)

	outVec := C.mlx_vector_array_new()
	defer C.mlx_vector_array_free(outVec)
	if C.mlx_fast_metal_kernel_apply(&outVec, moeExpertMapMetalKernel, inVec, cfg, DefaultStream().ctx) != 0 {
		return nil, nil, false
	}
	if int(C.mlx_vector_array_size(outVec)) < 2 {
		return nil, nil, false
	}

	counts = New("NEMOTRON_MOE_EXPERT_COUNTS")
	C.mlx_vector_array_get(&counts.ctx, outVec, 0)
	ids = New("NEMOTRON_MOE_EXPERT_IDS")
	C.mlx_vector_array_get(&ids.ctx, outVec, 1)
	return counts, ids, true
}

func nvfp4MoEMappedValidate(x, w, scales, counts, ids *Array, topK int) (tokens, inputSlots, experts, N, K int, ok bool) {
	if x == nil || w == nil || scales == nil || counts == nil || ids == nil || topK <= 0 {
		return 0, 0, 0, 0, 0, false
	}
	if x.DType() != DTypeFloat32 && x.DType() != DTypeFloat16 && x.DType() != DTypeBFloat16 {
		return 0, 0, 0, 0, 0, false
	}
	if w.DType() != DTypeUint32 || scales.DType() != DTypeUint8 || counts.DType() != DTypeInt32 || ids.DType() != DTypeInt32 {
		return 0, 0, 0, 0, 0, false
	}
	xd := x.Dims()
	wd := w.Dims()
	sd := scales.Dims()
	cd := counts.Dims()
	id := ids.Dims()
	if len(xd) != 3 || len(wd) != 3 || len(sd) != 3 || len(cd) != 1 || len(id) != 2 {
		return 0, 0, 0, 0, 0, false
	}
	tokens, inputSlots, K = xd[0], xd[1], xd[2]
	experts, N = wd[0], wd[1]
	if tokens <= 0 || inputSlots <= 0 || topK <= 0 || N <= 0 || K <= 0 || K%32 != 0 {
		return 0, 0, 0, 0, 0, false
	}
	if inputSlots != 1 && inputSlots != topK {
		return 0, 0, 0, 0, 0, false
	}
	if wd[2] != K/8 || sd[0] != experts || sd[1] != N || sd[2] != K/16 || cd[0] != experts || id[0] != experts || id[1] != tokens {
		return 0, 0, 0, 0, 0, false
	}
	return tokens, inputSlots, experts, N, K, true
}

func mxfp8MoEMappedValidate(x, w, scales, counts, ids *Array, topK int) (tokens, inputSlots, experts, N, K int, ok bool) {
	if x == nil || w == nil || scales == nil || counts == nil || ids == nil || topK <= 0 {
		return 0, 0, 0, 0, 0, false
	}
	if x.DType() != DTypeFloat32 && x.DType() != DTypeFloat16 && x.DType() != DTypeBFloat16 {
		return 0, 0, 0, 0, 0, false
	}
	if w.DType() != DTypeUint32 || scales.DType() != DTypeUint8 || counts.DType() != DTypeInt32 || ids.DType() != DTypeInt32 {
		return 0, 0, 0, 0, 0, false
	}
	xd := x.Dims()
	wd := w.Dims()
	sd := scales.Dims()
	cd := counts.Dims()
	id := ids.Dims()
	if len(xd) != 3 || len(wd) != 3 || len(sd) != 3 || len(cd) != 1 || len(id) != 2 {
		return 0, 0, 0, 0, 0, false
	}
	tokens, inputSlots, K = xd[0], xd[1], xd[2]
	experts, N = wd[0], wd[1]
	if tokens <= 0 || inputSlots <= 0 || topK <= 0 || N <= 0 || K <= 0 || K%32 != 0 {
		return 0, 0, 0, 0, 0, false
	}
	if inputSlots != 1 && inputSlots != topK {
		return 0, 0, 0, 0, 0, false
	}
	if wd[2] != K/4 || sd[0] != experts || sd[1] != N || sd[2] != K/32 || cd[0] != experts || id[0] != experts || id[1] != tokens {
		return 0, 0, 0, 0, 0, false
	}
	return tokens, inputSlots, experts, N, K, true
}

// FastNVFP4MoEGatherQMMMapped computes x @ W[expert].T for ids produced by
// FastMoEExpertMap. It returns [tokens, topK, N] in original token/slot order,
// or ok=false when the backend or shapes are unsupported.
func FastNVFP4MoEGatherQMMMapped(x, w, scales, counts, ids *Array, topK int) (y *Array, ok bool) {
	return fastNVFP4MoEGatherQMMMapped(x, w, scales, counts, ids, topK, false)
}

// FastNVFP4MoEGatherQMMMappedReLUSquared computes relu(x)^2 @ W[expert].T for
// ids produced by FastMoEExpertMap, or ok=false when unsupported.
func FastNVFP4MoEGatherQMMMappedReLUSquared(x, w, scales, counts, ids *Array, topK int) (y *Array, ok bool) {
	return fastNVFP4MoEGatherQMMMapped(x, w, scales, counts, ids, topK, true)
}

func fastNVFP4MoEGatherQMMMapped(x, w, scales, counts, ids *Array, topK int, applyReluSquared bool) (y *Array, ok bool) {
	if !MetalIsAvailable() {
		return nil, false
	}
	if nvfp4MoEMappedMetalDisabled {
		return nil, false
	}
	tokens, inputSlots, experts, N, K, ok := nvfp4MoEMappedValidate(x, w, scales, counts, ids, topK)
	if !ok {
		return nil, false
	}

	nvfp4MoEMappedMetalKernelOnce.Do(initNVFP4MoEMappedMetalKernel)
	if nvfp4MoEMappedMetalDisabled {
		return nil, false
	}

	cfg := C.mlx_fast_metal_kernel_config_new()
	defer C.mlx_fast_metal_kernel_config_free(cfg)
	if !addMoEMappedTemplateArgs(cfg, tokens, topK, inputSlots, experts, N, K, x.DType(), applyReluSquared) {
		return nil, false
	}

	yShape := []C.int{C.int(tokens), C.int(topK), C.int(N)}
	if C.mlx_fast_metal_kernel_config_add_output_arg(cfg, unsafe.SliceData(yShape), C.size_t(len(yShape)), C.mlx_dtype(x.DType())) != 0 {
		return nil, false
	}
	gridX := ((tokens + 31) / 32) * 128
	gridY := (N + 63) / 64
	if C.mlx_fast_metal_kernel_config_set_grid(cfg, C.int(gridX), C.int(gridY), C.int(experts)) != 0 {
		return nil, false
	}
	if C.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1) != 0 {
		return nil, false
	}

	inputs := []C.mlx_array{x.ctx, w.ctx, scales.ctx, counts.ctx, ids.ctx}
	inVec := C.mlx_vector_array_new_data(unsafe.SliceData(inputs), C.size_t(len(inputs)))
	defer C.mlx_vector_array_free(inVec)

	outVec := C.mlx_vector_array_new()
	defer C.mlx_vector_array_free(outVec)
	if C.mlx_fast_metal_kernel_apply(&outVec, nvfp4MoEMappedMetalKernel, inVec, cfg, DefaultStream().ctx) != 0 {
		return nil, false
	}
	if int(C.mlx_vector_array_size(outVec)) < 1 {
		return nil, false
	}

	y = New("NEMOTRON_NVFP4_MOE_MAPPED")
	C.mlx_vector_array_get(&y.ctx, outVec, 0)
	return y, true
}

// FastMXFP8MoEGatherQMMMapped computes x @ W[expert].T for ids produced by
// FastMoEExpertMap. It returns [tokens, topK, N] in original token/slot order,
// or ok=false when the backend or shapes are unsupported.
func FastMXFP8MoEGatherQMMMapped(x, w, scales, counts, ids *Array, topK int) (y *Array, ok bool) {
	return fastMXFP8MoEGatherQMMMapped(x, w, scales, counts, ids, topK, false)
}

// FastMXFP8MoEGatherQMMMappedReLUSquared computes relu(x)^2 @ W[expert].T for
// ids produced by FastMoEExpertMap, or ok=false when unsupported.
func FastMXFP8MoEGatherQMMMappedReLUSquared(x, w, scales, counts, ids *Array, topK int) (y *Array, ok bool) {
	return fastMXFP8MoEGatherQMMMapped(x, w, scales, counts, ids, topK, true)
}

func fastMXFP8MoEGatherQMMMapped(x, w, scales, counts, ids *Array, topK int, applyReluSquared bool) (y *Array, ok bool) {
	if !MetalIsAvailable() {
		return nil, false
	}
	if mxfp8MoEMappedMetalDisabled {
		return nil, false
	}
	tokens, inputSlots, experts, N, K, ok := mxfp8MoEMappedValidate(x, w, scales, counts, ids, topK)
	if !ok {
		return nil, false
	}

	mxfp8MoEMappedMetalKernelOnce.Do(initMXFP8MoEMappedMetalKernel)
	if mxfp8MoEMappedMetalDisabled {
		return nil, false
	}

	cfg := C.mlx_fast_metal_kernel_config_new()
	defer C.mlx_fast_metal_kernel_config_free(cfg)
	if !addMoEMappedTemplateArgs(cfg, tokens, topK, inputSlots, experts, N, K, x.DType(), applyReluSquared) {
		return nil, false
	}

	yShape := []C.int{C.int(tokens), C.int(topK), C.int(N)}
	if C.mlx_fast_metal_kernel_config_add_output_arg(cfg, unsafe.SliceData(yShape), C.size_t(len(yShape)), C.mlx_dtype(x.DType())) != 0 {
		return nil, false
	}
	gridX := ((tokens + 31) / 32) * 128
	gridY := (N + 63) / 64
	if C.mlx_fast_metal_kernel_config_set_grid(cfg, C.int(gridX), C.int(gridY), C.int(experts)) != 0 {
		return nil, false
	}
	if C.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1) != 0 {
		return nil, false
	}

	inputs := []C.mlx_array{x.ctx, w.ctx, scales.ctx, counts.ctx, ids.ctx}
	inVec := C.mlx_vector_array_new_data(unsafe.SliceData(inputs), C.size_t(len(inputs)))
	defer C.mlx_vector_array_free(inVec)

	outVec := C.mlx_vector_array_new()
	defer C.mlx_vector_array_free(outVec)
	if C.mlx_fast_metal_kernel_apply(&outVec, mxfp8MoEMappedMetalKernel, inVec, cfg, DefaultStream().ctx) != 0 {
		return nil, false
	}
	if int(C.mlx_vector_array_size(outVec)) < 1 {
		return nil, false
	}

	y = New("NEMOTRON_MXFP8_MOE_MAPPED")
	C.mlx_vector_array_get(&y.ctx, outVec, 0)
	return y, true
}
