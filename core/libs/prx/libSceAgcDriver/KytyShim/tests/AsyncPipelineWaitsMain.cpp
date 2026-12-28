#include <cstring>

extern "C" int RunKytyAsyncPipelineWaitsTest();
extern "C" int RunKytyAsyncPipelineSigtermTest();
extern "C" int RunKytyGenericGraphicsUnlockTest();
extern "C" int RunKytyRuntimeDescriptorRoutingTest();
extern "C" int RunKytyMirroredComputeManifestTest();

int main(int argc, char** argv) {
	if (argc > 1 && std::strcmp(argv[1], "sigterm") == 0) return RunKytyAsyncPipelineSigtermTest();
	if (argc > 1 && std::strcmp(argv[1], "graphics-unlock") == 0) return RunKytyGenericGraphicsUnlockTest();
	if (argc > 1 && std::strcmp(argv[1], "runtime-routing") == 0) return RunKytyRuntimeDescriptorRoutingTest();
	if (argc > 1 && std::strcmp(argv[1], "mirrored-compute-manifest") == 0) return RunKytyMirroredComputeManifestTest();
	return RunKytyAsyncPipelineWaitsTest();
}
