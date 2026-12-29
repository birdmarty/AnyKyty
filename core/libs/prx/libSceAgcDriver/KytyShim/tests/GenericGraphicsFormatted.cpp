#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;

constexpr std::array<uint32_t, 19> VertexWords {
    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u, 0x4c140a82u,
    0xe00c2000u, 0x8002060au, 0xbf8c3f70u, 0xe01c2000u, 0x80030605u, 0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u,
    0xbf810000u,
};

constexpr std::array<uint32_t, 10> PixelWords {
    0x7e020281u, 0xe00c2000u, 0x80000201u, 0xbf8c3f70u, 0x7e0c0280u,
    0xe01c2000u, 0x80010206u, 0xf800180fu, 0x05040302u, 0xbf810000u,
};

constexpr std::array<uint32_t, 23> DualRuntimeVertexWords {
    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u, 0x4c140a82u,
    0xe00c2000u, 0x8002060au, 0xe00c2010u, 0x80020a0au, 0xbf8c3f70u, 0xe01c2000u, 0x80030605u, 0xe01c2010u, 0x80030a05u,
    0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u,
};

constexpr std::array<uint32_t, 13> DualLiveStorePixelWords {
    0x7e020281u, 0xe00c2000u, 0x80000201u, 0xbf8c3f70u, 0x7e0c0280u, 0xe01c2000u, 0x80010206u,
    0x7e0e0281u, 0xe01c2000u, 0x80010207u, 0xf800180fu, 0x05040302u, 0xbf810000u,
};

const char* g_name     = "kyty_shim_generic_graphics_formatted";
int         g_failures = 0;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
	g_failures++;
}

struct Stage {
	IR::ResourcePlan           plan;
	IR::ResourceSpecialization shape;
	std::vector<uint32_t>      spirv;
	std::string                refusal;
	bool                       accepted = false;
};

Stage Compile(ShaderType stage, std::span<const uint32_t> code) {
	ShaderVertexInputInfo vertex {};
	ShaderPixelInputInfo  pixel {};
	pixel.target_output_mode[0] = 1;
	const std::vector<uint32_t> user(16, 0u);
	Recompiler::CompileOptions  options;
	options.stage            = stage;
	options.dump_ir          = false;
	options.user_data        = user;
	options.shader_hash      = stage == ShaderType::Vertex ? 0xf0a1u : 0xf0a2u;
	options.generic_graphics = true;
	if (stage == ShaderType::Vertex) {
		options.wave_size          = vertex.wave_size;
		options.user_data_base     = 8;
		options.input_info.vertex = &vertex;
	} else {
		options.input_info.pixel = &pixel;
	}
	Stage       result;
	const auto  source     = Recompiler::PrepareShaderSource(code, options);
	auto        translated = Recompiler::TranslateProgram(source.decoded, options);
	result.plan            = IR::ExtractResourcePlan(translated.program);
	const char* reason     = nullptr;
	result.accepted        = IR::GenericGraphicsShape(result.plan, result.shape, &reason);
	result.refusal         = reason != nullptr ? reason : "";
	if (result.accepted) result.spirv = Recompiler::CompileProgram(std::move(translated), options, result.shape, 0).spirv;
	return result;
}

std::string Validate(const std::vector<uint32_t>& spirv, bool& valid) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	spvtools::ValidatorOptions options;
	options.SetUniformBufferStandardLayout(true);
	options.SetScalarBlockLayout(true);
	valid = tools.Validate(spirv.data(), spirv.size(), options);
	return messages;
}

bool HasCapability(const std::vector<uint32_t>& spirv, uint32_t capability) {
	for (size_t at = 5; at < spirv.size();) {
		const auto count = spirv[at] >> 16u;
		if (count == 0u || at + count > spirv.size()) break;
		if ((spirv[at] & 0xffffu) == spv::OpCapability && count == 2u && spirv[at + 1u] == capability) return true;
		at += count;
	}
	return false;
}

void CheckStage(ShaderType type, std::span<const uint32_t> code, const char* name) {
	const auto        stage = Compile(type, code);
	const std::string label = name;
	Check(stage.accepted, label + ": the generic form of a stage reading and writing formatted buffers is accepted: " +
	                          stage.refusal);
	if (!stage.accepted) return;
	const auto& buffers = stage.plan.info.buffers;
	Check(buffers.size() == 2u && buffers[0].formatted && buffers[0].read && buffers[1].formatted && buffers[1].written,
	      label + ": the program reads one formatted buffer and writes another");
	constexpr auto live = IR::RuntimeBufferAddressing | IR::RuntimeBufferFormat;
	Check(stage.shape.buffers.size() == 2u &&
	          std::ranges::all_of(stage.shape.buffers, [](const auto& buffer) { return (buffer.packed_stride & live) == live; }),
	      label + ": both buffers read their address and their format from the V# at each draw");
	Check(!stage.spirv.empty(), label + ": the generic module compiles");
	if (stage.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = Validate(stage.spirv, valid);
	Check(valid, label + ": the module validates with the uniform buffer standard and scalar block layouts: " + messages);
	Check(HasCapability(stage.spirv, spv::CapabilityStorageBuffer8BitAccess) &&
	          HasCapability(stage.spirv, spv::CapabilityStorageBuffer16BitAccess),
	      label + ": the live format reads and writes narrow components through 8 and 16 bit views");
	if (type == ShaderType::Vertex) {
		uint32_t u32_id = 0u;
		uint32_t v4u32_id = 0u;
		uint32_t decoder_fn_type = 0u;
		uint32_t decoder_id = 0u;
		for (size_t at = 5; at < stage.spirv.size();) {
			const auto count = stage.spirv[at] >> 16u;
			const auto op = stage.spirv[at] & 0xffffu;
			if (count == 0u || at + count > stage.spirv.size()) break;
			if (op == spv::OpTypeInt && count == 4u && stage.spirv[at + 2u] == 32u && stage.spirv[at + 3u] == 0u) {
				u32_id = stage.spirv[at + 1u];
			} else if (op == spv::OpTypeVector && count == 4u && stage.spirv[at + 2u] == u32_id &&
			           stage.spirv[at + 3u] == 4u) {
				v4u32_id = stage.spirv[at + 1u];
			} else if (op == spv::OpTypeFunction && count == 9u && stage.spirv[at + 2u] == v4u32_id &&
			           stage.spirv[at + 3u] == v4u32_id && stage.spirv[at + 4u] == v4u32_id &&
			           stage.spirv[at + 5u] == v4u32_id && stage.spirv[at + 6u] == u32_id &&
			           stage.spirv[at + 7u] == u32_id && stage.spirv[at + 8u] == v4u32_id) {
				decoder_fn_type = stage.spirv[at + 1u];
			} else if (op == spv::OpFunction && count >= 5u && decoder_fn_type != 0u &&
			           stage.spirv[at + 4u] == decoder_fn_type) {
				decoder_id = stage.spirv[at + 2u];
			} else if (op == spv::OpName && count >= 3u) {
				std::string name;
				for (size_t w = 2; w < count; ++w) {
					for (uint32_t byte = 0; byte < 4u; ++byte) {
						const char ch = static_cast<char>((stage.spirv[at + w] >> (byte * 8u)) & 0xffu);
						if (ch == '\0') break;
						name.push_back(ch);
					}
				}
				if (name == "decode_formatted_element") decoder_id = stage.spirv[at + 1u];
			}
			at += count;
		}
		Check(decoder_id != 0u, label + ": decode_formatted_element exists");
		if (decoder_id != 0u) {
			size_t labels = 0u, switches = 0u, branches = 0u, convert_u_to_f = 0u, loads = 0u;
			bool inside = false;
			for (size_t at = 5; at < stage.spirv.size();) {
				const auto count = stage.spirv[at] >> 16u;
				const auto op = stage.spirv[at] & 0xffffu;
				if (count == 0u || at + count > stage.spirv.size()) break;
				if (op == spv::OpFunction && count >= 3u && stage.spirv[at + 2u] == decoder_id) inside = true;
				if (inside) {
					labels += op == spv::OpLabel ? 1u : 0u;
					switches += op == spv::OpSwitch ? 1u : 0u;
					branches += op == spv::OpBranchConditional ? 1u : 0u;
					convert_u_to_f += op == spv::OpConvertUToF ? 1u : 0u;
					loads += op == spv::OpLoad ? 1u : 0u;
					if (op == spv::OpFunctionEnd) break;
				}
				at += count;
			}
			Check(labels == 1u && switches == 0u && branches == 0u,
			      label + ": decode_formatted_element is single-block and branchless");
			Check(loads == 0u,
			      label + ": decode_formatted_element performs zero Private LUT loads (loads=" +
			          std::to_string(loads) + ")");
			Check(convert_u_to_f == 1u,
			      label + ": decode_formatted_element folds ufloat10/11 into half unpack (ConvertUToF=" +
			          std::to_string(convert_u_to_f) + ")");
		}
	}
	if (type == ShaderType::Pixel) {
		size_t switches = 0;
		uint32_t u32_id = 0u;
		uint32_t v4u32_id = 0u;
		uint32_t encode_fn_type = 0u;
		uint32_t encode_id = 0u;
		for (size_t at = 5; at < stage.spirv.size();) {
			const auto count = stage.spirv[at] >> 16u;
			const auto op = stage.spirv[at] & 0xffffu;
			if (count == 0u || at + count > stage.spirv.size()) break;
			if (op == spv::OpSwitch) ++switches;
			if (op == spv::OpTypeInt && count == 4u && stage.spirv[at + 2u] == 32u && stage.spirv[at + 3u] == 0u) {
				u32_id = stage.spirv[at + 1u];
			} else if (op == spv::OpTypeVector && count == 4u && stage.spirv[at + 2u] == u32_id &&
			           stage.spirv[at + 3u] == 4u) {
				v4u32_id = stage.spirv[at + 1u];
			} else if (op == spv::OpTypeFunction && count == 5u && stage.spirv[at + 2u] == u32_id &&
			           stage.spirv[at + 3u] == v4u32_id && stage.spirv[at + 4u] == u32_id) {
				encode_fn_type = stage.spirv[at + 1u];
			} else if (op == spv::OpFunction && count == 5u && encode_fn_type != 0u &&
			           stage.spirv[at + 4u] == encode_fn_type) {
				encode_id = stage.spirv[at + 2u];
			}
			at += count;
		}
		Check(switches == 0u, label + ": live formatted pixel module emits zero switches");
		Check(encode_id != 0u, label + ": encode_formatted_buffer helper accepts preloaded v4uint entry");
		if (encode_id != 0u) {
			size_t loads = 0u;
			bool inside = false;
			for (size_t at = 5; at < stage.spirv.size();) {
				const auto count = stage.spirv[at] >> 16u;
				const auto op = stage.spirv[at] & 0xffffu;
				if (count == 0u || at + count > stage.spirv.size()) break;
				if (op == spv::OpFunction && count >= 3u && stage.spirv[at + 2u] == encode_id) inside = true;
				if (inside) {
					loads += op == spv::OpLoad ? 1u : 0u;
					if (op == spv::OpFunctionEnd) break;
				}
				at += count;
			}
			Check(loads == 0u,
			      label + ": encode_formatted_buffer helper performs zero Private LUT loads (loads=" +
			          std::to_string(loads) + ")");
		}
	}
	size_t umods = 0u;
	for (size_t at = 5; at < stage.spirv.size();) {
		const auto count = stage.spirv[at] >> 16u;
		if (count == 0u || at + count > stage.spirv.size()) break;
		if ((stage.spirv[at] & 0xffffu) == spv::OpUMod) ++umods;
		at += count;
	}
	Check(umods == 0u, label + ": live formatted module avoids integer modulo for component swizzles");
	if (const char* directory = std::getenv("KYTY_FORMATTED_SPIRV_DIR")) {
		std::filesystem::create_directories(directory);
		std::ofstream out(std::filesystem::path(directory) / (label + ".spv"), std::ios::binary | std::ios::trunc);
		out.write(reinterpret_cast<const char*>(stage.spirv.data()), static_cast<std::streamsize>(stage.spirv.size() * 4u));
	}
	std::printf("%s: %s: generic module of %zu words with live formatted reads and writes\n", g_name, name,
	            stage.spirv.size());
}

void CheckDualRuntimeLoadHoistsGeometry() {
	ShaderVertexInputInfo vertex {};
	const std::vector<uint32_t> user(16, 0u);
	Recompiler::CompileOptions  options;
	options.stage             = ShaderType::Vertex;
	options.dump_ir           = false;
	options.user_data         = user;
	options.shader_hash       = 0xf0a3u;
	options.wave_size         = vertex.wave_size;
	options.user_data_base    = 8;
	options.input_info.vertex = &vertex;
	const auto source         = Recompiler::PrepareShaderSource(DualRuntimeVertexWords, options);
	auto       translated     = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan           = IR::ExtractResourcePlan(translated.program);
	IR::ResourceSpecialization shape;
	shape.buffers.resize(plan.info.buffers.size());
	for (auto& buffer: shape.buffers) buffer.packed_stride = IR::RuntimeBufferFormat;
	const auto spirv = Recompiler::CompileProgram(std::move(translated), options, shape, 0).spirv;
	Check(!spirv.empty(), "dual_runtime_vertex: module compiles");
	if (spirv.empty()) return;
	bool       valid    = false;
	const auto messages = Validate(spirv, valid);
	Check(valid, "dual_runtime_vertex: module validates: " + messages);
	uint32_t u32_id = 0u;
	uint32_t v4u32_id = 0u;
	uint32_t geom_fn_type = 0u;
	uint32_t geom_id = 0u;
	for (size_t at = 5; at < spirv.size();) {
		const auto count = spirv[at] >> 16u;
		const auto op    = spirv[at] & 0xffffu;
		if (count == 0u || at + count > spirv.size()) break;
		if (op == spv::OpTypeInt && count == 4u && spirv[at + 2u] == 32u && spirv[at + 3u] == 0u) {
			u32_id = spirv[at + 1u];
		} else if (op == spv::OpTypeVector && count == 4u && spirv[at + 2u] == u32_id && spirv[at + 3u] == 4u) {
			v4u32_id = spirv[at + 1u];
		} else if (op == spv::OpTypeFunction && count == 4u && spirv[at + 2u] == v4u32_id && spirv[at + 3u] == u32_id) {
			geom_fn_type = spirv[at + 1u];
		} else if (op == spv::OpFunction && count == 5u && geom_fn_type != 0u && spirv[at + 4u] == geom_fn_type) {
			geom_id = spirv[at + 2u];
		} else if (op == spv::OpName && count >= 3u) {
			std::string name;
			for (size_t w = 2; w < count; ++w) {
				for (uint32_t byte = 0; byte < 4u; ++byte) {
					const char ch = static_cast<char>((spirv[at + w] >> (byte * 8u)) & 0xffu);
					if (ch == '\0') break;
					name.push_back(ch);
				}
			}
			if (name == "indirect_buffer_format_geometry") geom_id = spirv[at + 1u];
		}
		at += count;
	}
	Check(geom_id != 0u, "dual_runtime_vertex: indirect_buffer_format_geometry exists");
	if (geom_id == 0u) return;
	size_t geom_calls = 0u;
	for (size_t at = 5; at < spirv.size();) {
		const auto count = spirv[at] >> 16u;
		const auto op    = spirv[at] & 0xffffu;
		if (count == 0u || at + count > spirv.size()) break;
		if (op == spv::OpFunctionCall && count >= 4u && spirv[at + 3u] == geom_id) ++geom_calls;
		at += count;
	}
	Check(geom_calls == 1u,
	      "dual_runtime_vertex: repeated runtime-formatted loads hoist geometry lookup (calls=" +
	          std::to_string(geom_calls) + ")");
	std::printf("%s: dual_runtime_vertex: %zu words, geom_calls=%zu\n", g_name, spirv.size(), geom_calls);
}

void CheckDualLiveStore() {
	const auto        stage = Compile(ShaderType::Pixel, DualLiveStorePixelWords);
	const std::string label = "pixel_dual_store";
	Check(stage.accepted && !stage.spirv.empty(), label + ": compiled: " + stage.refusal);
	if (!stage.accepted || stage.spirv.empty()) return;
	bool       valid    = false;
	const auto messages = Validate(stage.spirv, valid);
	Check(valid, label + ": valid SPIR-V: " + messages);
	uint32_t                     void_id  = 0u;
	uint32_t                     entry_id = 0u;
	std::unordered_set<uint32_t> store_helper_types;
	std::unordered_set<uint32_t> private_ptr_types;
	std::unordered_set<uint32_t> private_ptrs;
	for (size_t at = 5; at < stage.spirv.size();) {
		const auto count = stage.spirv[at] >> 16u;
		const auto op    = stage.spirv[at] & 0xffffu;
		if (count == 0u || at + count > stage.spirv.size()) break;
		if (op == spv::OpEntryPoint && count >= 3u) {
			entry_id = stage.spirv[at + 2u];
		} else if (op == spv::OpTypeVoid && count == 2u) {
			void_id = stage.spirv[at + 1u];
		} else if (op == spv::OpTypePointer && count == 4u &&
		           stage.spirv[at + 2u] == static_cast<uint32_t>(spv::StorageClassPrivate)) {
			private_ptr_types.insert(stage.spirv[at + 1u]);
		} else if (op == spv::OpTypeFunction && (count == 7u || count == 10u) && void_id != 0u && stage.spirv[at + 2u] == void_id) {
			store_helper_types.insert(stage.spirv[at + 1u]);
		} else if (op == spv::OpVariable && count >= 4u &&
		           stage.spirv[at + 3u] == static_cast<uint32_t>(spv::StorageClassPrivate)) {
			private_ptrs.insert(stage.spirv[at + 2u]);
		}
		at += count;
	}
	size_t outlined_helpers = 0u;
	size_t private_loads    = 0u;
	bool   in_store_helper  = false;
	for (size_t at = 5; at < stage.spirv.size();) {
		const auto count = stage.spirv[at] >> 16u;
		const auto op    = stage.spirv[at] & 0xffffu;
		if (count == 0u || at + count > stage.spirv.size()) break;
		if (op == spv::OpFunction && count == 5u) {
			const auto fn_id   = stage.spirv[at + 2u];
			const auto fn_type = stage.spirv[at + 4u];
			in_store_helper = fn_id != entry_id && store_helper_types.contains(fn_type);
			if (in_store_helper) ++outlined_helpers;
		} else if (op == spv::OpFunctionEnd) {
			in_store_helper = false;
		} else if (in_store_helper) {
			if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain || op == spv::OpCopyObject) &&
			    count >= 4u && private_ptr_types.contains(stage.spirv[at + 1u])) {
				private_ptrs.insert(stage.spirv[at + 2u]);
			} else if (op == spv::OpLoad && count >= 4u && private_ptrs.contains(stage.spirv[at + 3u])) {
				++private_loads;
			}
		}
		at += count;
	}
	Check(outlined_helpers >= 1u,
	      label + ": outlined store_live_formatted helper emitted (count=" + std::to_string(outlined_helpers) + ")");
	Check(private_loads == 0u,
	      label + ": outlined store_live_formatted helper performs zero Private LUT loads (loads=" +
	          std::to_string(private_loads) + ")");
}

}

int main() {
	try {
		ShaderInit();
		CheckStage(ShaderType::Vertex, VertexWords, "vertex");
		CheckStage(ShaderType::Pixel, PixelWords, "pixel");
		CheckDualRuntimeLoadHoistsGeometry();
		CheckDualLiveStore();
	} catch (const std::exception& error) {
		Check(false, std::string("stopped: ") + error.what());
	}
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %d failure(s)\n", g_name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", g_name);
	return 0;
}
