#include "mim/plug/pcuda/pcuda.h"

#include <format>
#include <iterator>
#include <optional>
#include <ostream>
#include <print>
#include <string>
#include <string_view>

#include <mim/phase.h>
#include <mim/plugin.h>
#include <mim/world.h>

#include <mim/plug/core/core.h>
#include <mim/plug/gpu/gpu.h>
#include <mim/plug/ll/ll.h>
#include <mim/plug/mem/mem.h>

namespace mim::plug::pcuda {

namespace {

constexpr std::string_view Markers[] = {"hipsycl_sscp_kernel", "hipsycl_sscp_outlining", "acpp_free_kernel"};
constexpr auto Annotation            = "{ ptr, ptr, ptr, i32, ptr }";

constexpr auto Pcuda_Allocate_Device    = "pcudaAllocateDevice";
constexpr auto Pcuda_Free               = "pcudaFree";
constexpr auto Pcuda_Memcpy             = "pcudaMemcpy";
constexpr auto Pcuda_Device_Synchronize = "pcudaDeviceSynchronize";
constexpr auto Mim_Pcuda_Launch_Config  = "mim_pcuda_launch_config";
constexpr auto Pcuda_Rt_Module          = "pcuda_rt.ll";
constexpr auto Mim_Pcuda_Group_Id       = "mim_pcuda_group_id";
constexpr auto Mim_Pcuda_Item_Id        = "mim_pcuda_item_id";
constexpr auto Pcuda_Memcpy_Async       = "pcudaMemcpyAsync";
constexpr auto Pcuda_Stream_Create      = "pcudaStreamCreate";
constexpr auto Pcuda_Stream_Destroy     = "pcudaStreamDestroy";
constexpr auto Pcuda_Stream_Synchronize = "pcudaStreamSynchronize";

constexpr int Memcpy_Host_To_Device = 1;
constexpr int Memcpy_Device_To_Host = 2;

void emit_metadata_string(std::ostream& os, std::string_view name, std::string_view str) {
    std::println(os, "{} = private unnamed_addr constant [{} x i8] c\"{}\\00\", section\"llvm.metadata\"", name,
                 str.size() + 1, str);
}

// AdaptiveCpp cannot load a kernel that takes a struct or array by value, so a tuple becomes one parameter per element.
DefVec kernel_args(const Def* arg) { return DefVec(arg->projs()); }
} // namespace

class Emitter : public ll::Emitter {
    using Super = ll::Emitter;

public:
    Emitter(World& world, std::ostream& os)
        : ll::Emitter(world, "llvm_pcuda_emitter", os) {}

    void start() override {
        for (auto def : world().externals().muts())
            find_kernels(def);

        emit_annotations();

        Super::start();
    }

    std::string prepare() override {
        if (!kernels_.contains(root())) return Super::prepare();

        auto kernel                                              = root();
        auto [m1, m3, m4, m5, group_id, item_id, smem, arg, ret] = kernel->vars<9>();
        auto params                                              = kernel_args(arg);

        std::print(func_impls_, "define void {}(", id(kernel));
        auto sep = "";
        for (size_t i = 0; i != params.size(); ++i) {
            auto name          = std::format("{}.{}", id(arg), i);
            locals_[params[i]] = name;
            std::print(func_impls_, "{}{} {}", sep, convert(params[i]->type()), name);
            sep = ", ";
        }
        std::println(func_impls_, ") {{");

        auto& entry = lam2bb_[kernel];
        bind_work_item_id(entry, group_id, Mim_Pcuda_Group_Id);
        bind_work_item_id(entry, item_id, Mim_Pcuda_Item_Id);

        return kernel->unique_name();
    }

    std::string convert(const Def* type, bool simd = true) override {
        // The pCUDA runtime takes device pointers as plain `ptr`.
        if (auto ptr = Axm::isa<mem::Ptr>(type))
            if (auto addr_space = Lit::isa(ptr->arg(2, 1)); addr_space && *addr_space != 0) return "ptr";

        return Super::convert(type, simd);
    }

    std::optional<std::string> isa_targetspecific_intrinsic(ll::BB& bb, const Def* def) override {
        if (Axm::isa<gpu::default_stream>(def)) return "null";
        if (auto app = Axm::isa<gpu::init>(def)) return emit_init(app);
        if (auto app = Axm::isa<gpu::deinit>(def)) return emit_deinit(bb, app);
        if (auto app = Axm::isa(gpu::alloc::block, def)) return emit_alloc(bb, app);
        if (auto app = Axm::isa(gpu::free::block, def)) return emit_free(bb, app);
        if (auto app = Axm::isa(gpu::copy_to_device::block, def)) return emit_copy_to_device(bb, app);
        if (auto app = Axm::isa(gpu::copy_to_host::block, def)) return emit_copy_to_host(bb, app);
        if (auto app = Axm::isa<gpu::launch>(def)) return emit_launch(bb, app);

        if (auto app = Axm::isa<gpu::stream_init>(def)) return emit_stream_init(bb, app);
        if (auto app = Axm::isa<gpu::stream_sync>(def)) return emit_stream_sync(bb, app);
        if (auto app = Axm::isa<gpu::stream_deinit>(def)) return emit_stream_deinit(bb, app);
        if (auto app = Axm::isa(gpu::alloc::asyn, def)) return emit_alloc_asyn(bb, app);
        if (auto app = Axm::isa(gpu::free::asyn, def)) return emit_free_asyn(bb, app);
        if (auto app = Axm::isa(gpu::copy_to_device::asyn, def)) return emit_copy_to_device_asyn(bb, app);
        if (auto app = Axm::isa(gpu::copy_to_host::asyn, def)) return emit_copy_to_host_asyn(bb, app);

        return std::nullopt;
    }

private:
    void bind_work_item_id(ll::BB& entry, const Def* var, std::string_view wrapper) {
        declare_rt("i64 @{}()", wrapper);

        auto name = id(var);
        auto type = convert(var->type());
        auto wide = entry.assign(name + "i64", "call i64 @{}()", wrapper);

        // LLVM rejects a `trunc` to the same width.
        if (type == "i64")
            locals_[var] = wide;
        else
            locals_[var] = entry.assign(name, "trunc i64 {} to {}", wide, type);
    }

    // pCUDA has no explicit setup; the runtime starts on its first call.
    std::string emit_init(const App* init) { return emit_unsafe(init->arg()); }

    // pCUDA has no teardown either; this only waits for work still queued on any stream.
    std::string emit_deinit(ll::BB& bb, const App* deinit) {
        for (auto mem : deinit->args())
            emit_unsafe(mem);
        emit_synchronize(bb, id(deinit));
        return {};
    }

    std::string emit_alloc(ll::BB& bb, const App* alloc) {
        auto mem = alloc->arg();
        emit_unsafe(mem);
        return emit_allocate_device(bb, id(alloc), alloc->decurry()->arg());
    }

    // pCUDA allocates immediately, so the stream plays no role.
    std::string emit_alloc_asyn(ll::BB& bb, const App* alloc) {
        auto [mem, stream] = alloc->args<2>();
        emit_unsafe(mem);
        return emit_allocate_device(bb, id(alloc), alloc->decurry()->arg());
    }

    std::string emit_allocate_device(ll::BB& bb, const std::string& name, const Def* type) {
        declare("i32 @{}(ptr, i64)", Pcuda_Allocate_Device);

        auto size = emit_size_of(type);

        // The runtime returns the new pointer through an out-parameter.
        auto slot = bb.assign(name + "slot", "alloca ptr");
        bb.assign(name + "res", "call i32 @{}(ptr {}, i64 {})", Pcuda_Allocate_Device, slot, size);
        return bb.assign(name, "load ptr, ptr {}", slot);
    }

    std::string emit_free_asyn(ll::BB& bb, const App* free) {
        declare("i32 @{}(ptr)", Pcuda_Free);

        auto name               = id(free);
        auto [mem, ptr, stream] = free->args<3>();
        emit_unsafe(mem);
        auto v_ptr    = emit(ptr);
        auto v_stream = emit(stream);

        // pCUDA cannot queue a free on a stream, so the work already queued there has to finish first.
        emit_stream_synchronize(bb, name, v_stream);
        bb.assign(name + "res", "call i32 @{}(ptr {})", Pcuda_Free, v_ptr);
        return {};
    }

    std::string emit_copy_to_device_asyn(ll::BB& bb, const App* copy) {
        auto [m0, m1, host, device, stream] = copy->args<5>();
        emit_unsafe(m0);
        emit_unsafe(m1);
        emit_memcpy_async(bb, id(copy), copy->decurry()->arg(), device, host, Memcpy_Host_To_Device, stream);
        return {};
    }

    std::string emit_copy_to_host_asyn(ll::BB& bb, const App* copy) {
        auto [m0, m1, device, host, stream] = copy->args<5>();
        emit_unsafe(m0);
        emit_unsafe(m1);
        emit_memcpy_async(bb, id(copy), copy->decurry()->arg(), host, device, Memcpy_Device_To_Host, stream);
        return {};
    }

    std::string emit_stream_init(ll::BB& bb, const App* init) {
        declare("i32 @{}(ptr)", Pcuda_Stream_Create);

        auto [m0, m1, slot] = init->args<3>();
        emit_unsafe(m0);
        emit_unsafe(m1);
        bb.assign(id(init) + "res", "call i32 @{}(ptr {})", Pcuda_Stream_Create, emit(slot));
        return {};
    }

    std::string emit_stream_sync(ll::BB& bb, const App* sync) {
        auto [m0, m1, stream] = sync->args<3>();
        emit_unsafe(m0);
        emit_unsafe(m1);
        emit_stream_synchronize(bb, id(sync), emit(stream));
        return {};
    }

    std::string emit_stream_deinit(ll::BB& bb, const App* deinit) {
        declare("i32 @{}(ptr)", Pcuda_Stream_Destroy);

        auto name             = id(deinit);
        auto [m0, m1, stream] = deinit->args<3>();
        emit_unsafe(m0);
        emit_unsafe(m1);
        auto v_stream = emit(stream);

        // `pcudaStreamDestroy` does not wait for work still queued on the stream.
        emit_stream_synchronize(bb, name, v_stream);
        bb.assign(name + "res", "call i32 @{}(ptr {})", Pcuda_Stream_Destroy, v_stream);
        return {};
    }

    void emit_memcpy_async(ll::BB& bb,
                           const std::string& name,
                           const Def* type,
                           const Def* dst,
                           const Def* src,
                           int kind,
                           const Def* stream) {
        declare("i32 @{}(ptr, ptr, i64, i32, ptr)", Pcuda_Memcpy_Async);

        auto v_dst    = emit(dst);
        auto v_src    = emit(src);
        auto v_stream = emit(stream);
        auto size     = emit_size_of(type);
        bb.assign(name + "res", "call i32 @{}(ptr {}, ptr {}, i64 {}, i32 {}, ptr {})", Pcuda_Memcpy_Async, v_dst,
                  v_src, size, kind, v_stream);
    }

    void emit_stream_synchronize(ll::BB& bb, const std::string& name, const std::string& stream) {
        declare("i32 @{}(ptr)", Pcuda_Stream_Synchronize);
        bb.assign(name + "sync", "call i32 @{}(ptr {})", Pcuda_Stream_Synchronize, stream);
    }

    std::string emit_free(ll::BB& bb, const App* free) {
        declare("i32 @{}(ptr)", Pcuda_Free);

        auto name       = id(free);
        auto [mem, ptr] = free->args<2>();
        emit_unsafe(mem);
        auto v_ptr = emit(ptr);

        // `pcudaFree` does not wait for kernels that still use the buffer.
        emit_synchronize(bb, name);
        bb.assign(name + "res", "call i32 @{}(ptr {})", Pcuda_Free, v_ptr);
        return {};
    }

    std::string emit_copy_to_device(ll::BB& bb, const App* copy) {
        auto [m0, m1, host, device] = copy->args<4>();
        emit_unsafe(m0);
        emit_unsafe(m1);
        emit_memcpy(bb, id(copy), copy->decurry()->arg(), device, host, Memcpy_Host_To_Device);
        return {};
    }

    std::string emit_copy_to_host(ll::BB& bb, const App* copy) {
        auto [m0, m1, device, host] = copy->args<4>();
        emit_unsafe(m0);
        emit_unsafe(m1);
        emit_memcpy(bb, id(copy), copy->decurry()->arg(), host, device, Memcpy_Device_To_Host);
        return {};
    }

    /// Yields the label of the continuation to branch to once the kernel is submitted.
    std::string emit_launch(ll::BB& bb, const App* launch) {
        declare_rt("void @{}(i64, i64, i64, ptr)", Mim_Pcuda_Launch_Config);

        auto [implicits, config, kernel, arg, fn_args] = launch->uncurry_args<5>();
        auto [n_groups, n_items, stream]               = config->projs<3>();
        auto [mem, ret]                                = fn_args->projs<2>();

        if (Lit::expect(implicits->proj(3, 0), "a shared-memory allocation count") != 0)
            launch->blame("pcuda backend: shared memory is not supported yet").bail();

        emit_unsafe(mem);
        auto v_groups = emit(n_groups);
        auto v_items  = emit(n_items);
        auto v_stream = emit(stream);
        auto v_args   = emit_kernel_args(arg);

        // AdaptiveCpp pairs the configuration with the next kernel call on this thread.
        bb.tail("call void @{}(i64 {}, i64 {}, i64 0, ptr {})", Mim_Pcuda_Launch_Config, v_groups, v_items, v_stream);
        bb.tail("call void {}({})", emit(kernel), v_args);
        return emit(ret);
    }

    void emit_memcpy(ll::BB& bb, const std::string& name, const Def* type, const Def* dst, const Def* src, int kind) {
        declare("i32 @{}(ptr, ptr, i64, i32)", Pcuda_Memcpy);

        auto v_dst = emit(dst);
        auto v_src = emit(src);
        auto size  = emit_size_of(type);
        bb.assign(name + "res", "call i32 @{}(ptr {}, ptr {}, i64 {}, i32 {})", Pcuda_Memcpy, v_dst, v_src, size, kind);
    }

    void emit_synchronize(ll::BB& bb, const std::string& name) {
        declare("i32 @{}()", Pcuda_Device_Synchronize);
        bb.assign(name + "sync", "call i32 @{}()", Pcuda_Device_Synchronize);
    }

    std::string emit_size_of(const Def* type) { return emit(world().call(core::trait::size, type)); }

    std::string emit_kernel_args(const Def* arg) {
        std::string res;
        auto sep = "";
        for (auto elem : kernel_args(arg)) {
            res += std::format("{}{} {}", sep, convert(elem->type()), emit(elem));
            sep = ", ";
        }
        return res;
    }

    void emit_annotations() {
        if (kernels_.empty()) return;

        for (size_t i = 0; i != std::size(Markers); ++i)
            emit_metadata_string(vars_decls_, std::format("@.pcuda.marker.{}", i), Markers[i]);
        emit_metadata_string(vars_decls_, "@.pcuda.src", world().name() ? world().name().str() : "a");

        std::print(vars_decls_, "@llvm.global.annotations = appending global [{} x {}] [",
                   kernels_.size() * std::size(Markers), Annotation);
        auto sep = "\n";
        for (auto kernel : kernels_)
            for (size_t i = 0; i != std::size(Markers); ++i) {
                std::print(vars_decls_,
                           "{}    {} {{ ptr {}, ptr @.pcuda.marker.{}, ptr @.pcuda.src, i32 0, ptr null }}", sep,
                           Annotation, id(kernel), i);
                sep = ",\n";
            }
        std::println(vars_decls_, "\n], section \"llvm.metadata\"");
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

class Emit : public Phase {
public:
    using Phase::Phase;

    void start() override {
        auto path = (world().name() ? world().name().str() : "a") + ".ll";
        if (auto o = arg_value(args(), "o", "output")) path = *o;

        // Without a world split, nothing else turns device `mem.malloc` / `mem.free` into `gpu.alloc` / `gpu.free`.
        auto to_gpu_alloc = Phase::create(world().driver().phases(), world().annex<gpu::host_malloc2gpualloc_repl>());
        to_gpu_alloc->run();

        auto out     = Out(path);
        auto emitter = Emitter(world(), *out.os());
        emitter.load_rt_module(Pcuda_Rt_Module);
        emitter.run();
    }
};

} // namespace mim::plug::pcuda

using namespace mim;

// clang-format off
static constexpr PluginArg known_args[] = {
    {"o=<file>, output=<file>", "Writes the LLVM IR to `<file>` instead of the default `<world>.ll`/`a.ll`; `<file>` may be `-` for stdout."},
};
// clang-format on

static void reg_phases(Flags2Phases& phases) { Phase::hook<plug::pcuda::emit, plug::pcuda::Emit>(phases); }

MIM_PLUGIN_ENTRY(pcuda) {
    plugin.register_phases = reg_phases;
    plugin.args            = known_args;
    plugin.num_args        = std::size(known_args);
}
