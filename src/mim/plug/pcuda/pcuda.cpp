#include "mim/plug/pcuda/pcuda.h"

#include <iostream>
#include <print>

#include <mim/phase.h>
#include <mim/plugin.h>

#include <mim/plug/gpu/gpu.h>

namespace mim::plug::pcuda {

class Emit : public Phase {
public:
    using Phase::Phase;

    void start() override {
        for (auto mut : world().externals().muts())
            find_kernels(mut);

        for (auto kernel : kernels_)
            std::println(std::cout, "pcuda.emit: kernel {}: {}", kernel->unique_name(), kernel->type());
    }

private:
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
