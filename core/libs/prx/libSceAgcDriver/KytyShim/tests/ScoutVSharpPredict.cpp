#include "graphics/guest_gpu/scout.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

using namespace Libs::Graphics;

constexpr const char* g_name     = "kyty_shim_scout_vsharp_predict";
int                   g_failures = 0;

void Check(bool ok, const char* label) {
	if (!ok) {
		std::fprintf(stderr, "%s: FAILED: %s\n", g_name, label);
		++g_failures;
	}
}

constexpr uint32_t DstSel(uint32_t x, uint32_t y, uint32_t z, uint32_t w) noexcept {
	return x | (y << 3u) | (z << 6u) | (w << 9u);
}

std::array<uint32_t, 4> MakeVSharp(uint32_t stride, bool swizzle, uint32_t oob, uint32_t records,
                                   Prospero::BufferFormat format, uint32_t swz,
                                   uint32_t type = 0u) noexcept {
	std::array<uint32_t, 4> words {};
	words[0] = 0x1000u;
	words[1] = (stride & 0x3fffu) << 16u;
	if (swizzle) words[1] |= 1u << 31u;
	words[2] = records;
	words[3] = (swz & 0xfffu) | ((static_cast<uint32_t>(format) & 0x7fu) << 12u) |
	           ((oob & 0x3u) << 28u) | ((type & 0x3u) << 30u);
	return words;
}

void CheckBufferMatcher() {
	Scout::BufferCheck exact;
	exact.packed_stride      = 16u | ShaderRecompiler::IR::StructuredBufferBounds;
	exact.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	exact.descriptor_swizzle = DstSel(4, 5, 6, 7);
	exact.flags              = Scout::BufferCheck::VectorAccess;
	Check(Scout::MatchesBufferCheck(
	          exact, MakeVSharp(16u, false, 0u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: exact stride match");
	Check(!Scout::MatchesBufferCheck(
	          exact, MakeVSharp(32u, false, 0u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: stride mismatch rejected");

	Scout::BufferCheck any_stride = exact;
	any_stride.flags |= Scout::BufferCheck::AllowAnyStride;
	Check(Scout::MatchesBufferCheck(
	          any_stride, MakeVSharp(32u, false, 0u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: AllowAnyStride accepts different unswizzled stride");
	Check(!Scout::MatchesBufferCheck(
	          any_stride, MakeVSharp(32u, false, 2u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: AllowAnyStride still rejects different OutOfBounds");

	Scout::BufferCheck fmt_check;
	fmt_check.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::k32Float);
	fmt_check.descriptor_swizzle = DstSel(4, 5, 6, 7);
	fmt_check.flags              = Scout::BufferCheck::VectorAccess | Scout::BufferCheck::Formatted |
	                               Scout::BufferCheck::ZeroStrideOob;
	Check(Scout::MatchesBufferCheck(
	          fmt_check, MakeVSharp(0u, false, 0u, 64u, Prospero::BufferFormat::k32Float, DstSel(4, 5, 6, 7))),
	      "matcher: formatted buffer exact match");
	Check(!Scout::MatchesBufferCheck(
	          fmt_check, MakeVSharp(0u, false, 0u, 64u, Prospero::BufferFormat::k32UInt, DstSel(4, 5, 6, 7))),
	      "matcher: formatted buffer format mismatch rejected");
	Check(!Scout::MatchesBufferCheck(
	          fmt_check, MakeVSharp(0u, false, 0u, 64u, Prospero::BufferFormat::k32Float, DstSel(5, 4, 6, 7))),
	      "matcher: formatted buffer swizzle mismatch rejected");

	Scout::BufferCheck rt_fmt = fmt_check;
	rt_fmt.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	rt_fmt.flags |= Scout::BufferCheck::RuntimeFormat;
	Check(Scout::MatchesBufferCheck(
	          rt_fmt, MakeVSharp(0u, false, 0u, 64u, Prospero::BufferFormat::k32UInt, DstSel(5, 4, 6, 7))),
	      "matcher: RuntimeFormat ignores descriptor format and swizzle");

	Check(!Scout::MatchesBufferCheck(
	          fmt_check, MakeVSharp(0u, false, 1u, 64u, Prospero::BufferFormat::k32Float, DstSel(4, 5, 6, 7))),
	      "matcher: ZeroStrideOob mismatch rejected");

	Scout::BufferCheck scalar_check;
	scalar_check.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	scalar_check.descriptor_swizzle = DstSel(4, 5, 6, 7);
	scalar_check.flags              = Scout::BufferCheck::Scalar | Scout::BufferCheck::ScalarEmpty;
	Check(Scout::MatchesBufferCheck(
	          scalar_check, MakeVSharp(0u, false, 0u, 0u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: scalar empty matches");
	Check(!Scout::MatchesBufferCheck(
	          scalar_check, MakeVSharp(0u, false, 0u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: scalar non-empty rejected against scalar empty");

	Scout::BufferCheck zero_check;
	zero_check.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	zero_check.descriptor_swizzle = DstSel(4, 5, 6, 7);
	zero_check.flags              = Scout::BufferCheck::VectorAccess | Scout::BufferCheck::ZeroStrideOob;
	Check(Scout::MatchesBufferCheck(
	          zero_check, MakeVSharp(16u, false, 1u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7), 1u)),
	      "matcher: non-zero Type() normalizes to empty descriptor");

	Scout::BufferCheck no_vec;
	no_vec.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	no_vec.descriptor_swizzle = DstSel(4, 5, 6, 7);
	Check(Scout::MatchesBufferCheck(
	          no_vec, MakeVSharp(32u, true, 0u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: VectorAccess=false ignores packed_stride and ZeroStrideOob");

	Scout::BufferCheck zero_stride_swz;
	zero_stride_swz.packed_stride      = 0u;
	zero_stride_swz.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	zero_stride_swz.descriptor_swizzle = DstSel(4, 5, 6, 7);
	zero_stride_swz.flags              = Scout::BufferCheck::VectorAccess;
	Check(Scout::MatchesBufferCheck(
	          zero_stride_swz, MakeVSharp(0u, true, 1u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: stride==0 with swizzle clears swizzle bits");

	auto with_index_stride = MakeVSharp(16u, true, 1u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7));
	with_index_stride[3] |= (2u << 21u);
	Scout::BufferCheck idx_check;
	idx_check.packed_stride      = 16u | (1u << 14u) | (2u << 16u);
	idx_check.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	idx_check.descriptor_swizzle = DstSel(4, 5, 6, 7);
	idx_check.flags              = Scout::BufferCheck::VectorAccess;
	Check(Scout::MatchesBufferCheck(idx_check, with_index_stride),
	      "matcher: swizzle with IndexStride bit matches");

	auto with_add_tid = MakeVSharp(16u, false, 1u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7));
	with_add_tid[3] |= (1u << 23u);
	Scout::BufferCheck tid_check;
	tid_check.packed_stride      = 16u | (1u << 20u);
	tid_check.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	tid_check.descriptor_swizzle = DstSel(4, 5, 6, 7);
	tid_check.flags              = Scout::BufferCheck::VectorAccess;
	Check(Scout::MatchesBufferCheck(tid_check, with_add_tid),
	      "matcher: AddTid bit matches when encoded in packed_stride");

	Scout::BufferCheck scalar_non_empty;
	scalar_non_empty.descriptor_format  = static_cast<uint32_t>(Prospero::BufferFormat::kInvalid);
	scalar_non_empty.descriptor_swizzle = DstSel(4, 5, 6, 7);
	scalar_non_empty.flags              = Scout::BufferCheck::Scalar;
	Check(Scout::MatchesBufferCheck(
	          scalar_non_empty, MakeVSharp(0u, false, 0u, 64u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: scalar non-empty matches when ScalarEmpty is clear");
	Check(!Scout::MatchesBufferCheck(
	          scalar_non_empty, MakeVSharp(0u, false, 0u, 0u, Prospero::BufferFormat::kInvalid, DstSel(4, 5, 6, 7))),
	      "matcher: scalar empty rejected when ScalarEmpty is clear");
}

}

extern "C" int RunKytyScoutVSharpPredictTest(int, char**) {
	CheckBufferMatcher();
	if (g_failures != 0) return 1;
	std::printf("%s: ok\n", g_name);
	return 0;
}
