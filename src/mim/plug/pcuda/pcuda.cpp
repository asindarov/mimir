#include "mim/plug/pcuda/pcuda.h"

#include <iostream>
#include <print>

#include <mim/phase.h>
#include <mim/plugin.h>

namespace mim::plug::pcuda {

class Emit : public Phase {
public:
    using Phase::Phase;

    void start() override {
        auto name = world().name() ? world().name().str() : "a";
        std::println(std::cout, "pcuda.emit: nothing to emit yet for world '{}'", name);
    }
};

} // namespace mim::plug::pcuda

using namespace mim;

static void reg_phases(Flags2Phases& phases) { Phase::hook<plug::pcuda::emit, plug::pcuda::Emit>(phases); }

MIM_PLUGIN_ENTRY(pcuda) { plugin.register_phases = reg_phases; }
