#include "mim/plug/pcuda/pcuda.h"

#include <format>
#include <iostream>
#include <iterator>
#include <ostream>
#include <print>
#include <string_view>

#include <mim/phase.h>
#include <mim/plugin.h>
#include <mim/world.h>

#include <mim/plug/gpu/gpu.h>

namespace mim::plug::pcuda {

namespace {
constexpr std::string_view Markers[] = {"hipsycl_sscp_kernel", "hipsycl_sscp_outlining", "acpp_free_kernel"};
constexpr auto Annotation            = "{ ptr, ptr, ptr, i32, ptr }";

void emit_metadata_string(std::ostream& os, std::string_view name, std::string_view str) {
    std::println(os, "{} = private unnamed_addr constant [{} x i8] c\"{}\\00\", section\"llvm.metadata\"", name,
                 str.size() + 1, str);
}
} // namespace

class Emit : public Phase {
public:
    using Phase::Phase;

    void start() override {
        for (auto mut : world().externals().muts())
            find_kernels(mut);

        emit_annotations(std::cout);
    }

private:
    void emit_annotations(std::ostream& os) {
        if (kernels_.empty()) return;

        for (size_t i = 0; i != std::size(Markers); ++i)
            emit_metadata_string(os, std::format("@.pcuda.marker.{}", i), Markers[i]);
        emit_metadata_string(os, "@.pcuda.src", world().name() ? world().name().str() : "a");

        std::print(os, "@llvm.global.annotations = appending global [{} x {}] [", kernels_.size() * std::size(Markers),
                   Annotation);
        auto sep = "\n";
        for (auto kernel : kernels_)
            for (size_t i = 0; i != std::size(Markers); ++i) {
                std::print(os, "{}    {} {{ ptr @{}, ptr @.pcuda.marker.{}, ptr @.pcuda.src, i32 0, ptr null }}", sep,
                           Annotation, kernel->unique_name(), i);
                sep = ",\n";
            }
        std::println(os, "\n], section \"llvm.metadata\"");
    }

    void find_kernels(const Def* def) {
        if (auto [_, ins] = analyzed_.emplace(def); !ins) return;

        for (auto d : def->deps())
            find_kernels(d);

        if (auto launch = Axm::isa<gpu::launch>(def)) {
            auto kernel = launch->decurry()->decurry()->arg();
            kernels_.emplace(kernel->expect_mut<Lam>("the kernel passed to `gpu.launch` to be a mutable lambda"));
        }
    }

    DefSet analyzed_;
    LamSet kernels_;
};

} // namespace mim::plug::pcuda

using namespace mim;

static void reg_phases(Flags2Phases& phases) { Phase::hook<plug::pcuda::emit, plug::pcuda::Emit>(phases); }

MIM_PLUGIN_ENTRY(pcuda) { plugin.register_phases = reg_phases; }
