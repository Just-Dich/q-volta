#include "qv/engine.h"

#include "../backends/cuda/kernels/elementwise.h"
#include "../backends/cuda/qwen4/gated_residual.h"
#include "../backends/cuda/qwen4/linear_attention.h"
#include "../backends/cuda/qwen4/moe.h"
#include "../backends/cuda/qwen4/ple.h"
#include "../backends/cuda/qwen4/sparse_attention.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>
#include <utility>

namespace qv {
namespace {

using namespace cuda;
constexpr auto lm = "model.language_model.";

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen4 CUDA: ") + cudaGetErrorString(result));
    }
}

class CudaStorage {
public:
    ~CudaStorage() {
        for (auto* p : allocations_) cudaFree(p);
    }

    template<class T>
    T* alloc(size_t count) {
        if (count == 0) return nullptr;
        T* p = nullptr;
        check(cudaMalloc(&p, count * sizeof(T)));
        try {
            allocations_.push_back(p);
        } catch (...) {
            cudaFree(p);
            throw;
        }
        bytes_ += count * sizeof(T);
        return p;
    }

    size_t bytes() const { return bytes_; }

private:
    size_t bytes_ = 0;
    std::vector<void*> allocations_;
};

class MappedHostStorage {
public:
    ~MappedHostStorage() {
        for (auto* p : allocations_) cudaFreeHost(p);
    }

    template<class T>
    T* alloc(size_t count, T** host_address = nullptr) {
        if (!count) return nullptr;
        T* host = nullptr;
        check(cudaHostAlloc(&host, count * sizeof(T), cudaHostAllocMapped));
        try {
            T* device = nullptr;
            check(cudaHostGetDevicePointer(&device, host, 0));
            allocations_.push_back(host);
            if (host_address) *host_address = host;
            return device;
        } catch (...) {
            cudaFreeHost(host);
            throw;
        }
    }

private:
    std::vector<void*> allocations_;
};

struct CudaStream {
    CudaStream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~CudaStream() { cudaStreamDestroy(value); }
    cudaStream_t value = nullptr;
};

__global__ void transform_weights(float* x, int n, bool log_decay) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = log_decay ? -expf(x[i]) : 1.0f + x[i];
}

__global__ void add_embedding(float* residual, const float* embedding, int features, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < features) residual[i] += embedding[i % hidden];
}

struct Layer {
    bool sparse = false;
    bool ple = false;
    Qwen4GatedResidualWeights attn_mix{}, mlp_mix{};
    Qwen4MoeWeights mlp{};
    Qwen4LinearAttentionWeights linear{};
    Qwen4SparseWeights qsa{};
    Qwen4PleWeights ple_weights{};
};

struct LayerState {
    float *conv = nullptr, *recurrent = nullptr, *ple_history = nullptr;
    Qwen4SparseState qsa{};
};

struct Sequence {
    explicit Sequence(const Qwen4NgramTable* table) {
        if (table) index = std::make_unique<Qwen4NgramIndex>(table->make_index());
    }

    int position = 0;
    std::unique_ptr<Qwen4NgramIndex> index;
    float* logits = nullptr;
    float* last_hidden = nullptr;
    Qwen4SparseState mtp_cache{};
    std::vector<LayerState> layers;
};

class CudaQwen4Engine final : public Engine {
public:
    CudaQwen4Engine(const ModelFile& model, const EngineOptions& options)
        : opt_(options) {
        cfg_ = model.cfg;
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        if (options.mtp && options.mtp_depth != 1) throw std::runtime_error("Qwen4 MTP supports depth 1");
        if (opt_.max_ctx <= 0 || opt_.n_seq <= 0 || c.hidden <= 0 || c.vocab <= 0 ||
            q.streams <= 0 || q.mix_rank <= 0 || q.experts <= 0 || q.topk <= 0 || q.topk > q.experts ||
            c.inter <= 0 || q.shared_width <= 0 || q.ple_layers.size() > 1 ||
            q.index_group <= 0 || q.index_budget < q.index_group || q.index_heads <= 0 ||
            q.index_dim <= 0 || q.index_kv_heads != 1 || c.n_kv_heads <= 0 || c.n_heads <= 0 ||
            c.head_dim <= 0 || c.conv_k != 4 || c.lin_k_dim != 128 || c.lin_v_dim != 128 ||
            c.lin_k_heads <= 0 || c.lin_v_heads <= 0 || c.lin_v_heads % c.lin_k_heads != 0) {
            throw std::runtime_error("unsupported Qwen4 model dimensions");
        }

        if (!q.ple_layers.empty()) {
            auto path = std::filesystem::path(model.bin_path);
            path.replace_extension();
            ngrams_ = std::make_unique<Qwen4NgramTable>(path.string() + "-ngram.qv");
            rows_.resize(ngrams_->make_index().head_count());
            if (rows_.size() * ngrams_->row_width() != size_t(q.ple_width)) {
                throw std::runtime_error("Qwen4 model and n-gram sidecar widths differ");
            }
        }

        sparse_ = {c.n_heads, c.n_kv_heads, c.head_dim, q.index_heads, q.index_dim,
                   q.index_group, q.index_budget, c.rope_dim, float(c.rope_theta), c.eps};
        upload_weights(model, weight_vram_limit());
        bind(model);
        if (options.mtp) bind_mtp(model);
        allocate_workspaces();

        if (opt_.max_ctx >= 32768) {
            const size_t sparse_layers = std::count_if(layers_.begin(), layers_.end(),
                [](const Layer& layer) { return layer.sparse; }) + size_t(opt_.mtp);
            size_t free_bytes = 0, total_bytes = 0;
            check(cudaMemGetInfo(&free_bytes, &total_bytes));
            const size_t index_bytes = size_t(opt_.max_ctx / q.index_group) * q.index_dim * sizeof(float);
            const size_t index_copies = sparse_layers * opt_.n_seq;
            // Keep the frequently scanned index on GPU when there is room
            // for all layers plus recurrent state and CUDA allocations.
            constexpr size_t reserve = 128u << 20;
            const size_t recurrent_bytes = size_t(layers_.size() - (sparse_layers - size_t(opt_.mtp))) *
                opt_.n_seq * (size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim + size_t(linear_width()) * 3) * sizeof(float);
            if (free_bytes > reserve + recurrent_bytes && index_copies != 0) {
                keep_index_on_device_ = index_bytes <= (free_bytes - reserve - recurrent_bytes) / index_copies;
            }
        }

        for (int i = 0; i < opt_.n_seq; ++i) {
            sequences_.emplace_back(ngrams_.get());
            allocate_sequence(sequences_.back());
            active_ = i;
            reset();
        }
        active_ = 0;
        sync();
    }

    ~CudaQwen4Engine() override { cudaStreamSynchronize(stream_.value); }

    int n_seq() const override { return opt_.n_seq; }

    void select_seq(int i) override {
        if (i < 0 || i >= n_seq()) throw std::out_of_range("Qwen4 sequence index");
        active_ = i;
    }

    void step(int token, int pos) override { forward(token, pos, true); }

    void prefill(const int* tokens, int count, int pos) override {
        if (count < 0 || pos < 0 || pos > opt_.max_ctx || count > opt_.max_ctx - pos) {
            throw std::out_of_range("Qwen4 prefill exceeds context");
        }
        host_prefill_logits_.clear();
        for (int i = 0; i < count; ++i) {
            const bool dump = opt_.dump_hidden || bool(opt_.row_logits);
            forward(tokens[i], pos + i, dump || i + 1 == count);
            if (dump) {
                logits(host_logits_);
                if (opt_.row_logits) opt_.row_logits(pos + i, host_logits_.data());
                if (opt_.dump_hidden) {
                    host_prefill_logits_.insert(host_prefill_logits_.end(), host_logits_.begin(), host_logits_.end());
                }
            }
        }
    }

    void decode_greedy(int first, int pos, int count, std::vector<int>& out, bool) override {
        if (count < 0 || pos < 0 || pos > opt_.max_ctx || count > opt_.max_ctx - pos) {
            throw std::out_of_range("Qwen4 decode exceeds context");
        }
        out.clear();
        out.reserve(count);
        int token = first;
        for (int i = 0; i < count; ++i) {
            const bool proposed = forward(token, pos + i, true, true);
            int verified;
            if (proposed) {
                const auto stream = stream_.value;
                int winners[2];
                cuda::argmax(sequence().logits, cfg_.vocab, arg_, stream);
                cuda::argmax(mtp_logits_, cfg_.vocab, arg_ + 1, stream);
                check(cudaMemcpyAsync(winners, arg_, sizeof(winners), cudaMemcpyDeviceToHost, stream));
                sync();
                verified = winners[0];
                ++mtp_stats_.cycles;
                ++mtp_stats_.drafted;
                if (winners[1] == verified) ++mtp_stats_.accepted;
            } else {
                verified = argmax();
                ++mtp_stats_.plain_steps;
            }
            token = verified;
            out.push_back(token);
        }
    }

    void mtp_stats(MtpStats& out) const override { out = mtp_stats_; }

    int argmax() override {
        int result = 0;
        cuda::argmax(sequence().logits, cfg_.vocab, arg_, stream_.value);
        check(cudaMemcpyAsync(&result, arg_, sizeof(int), cudaMemcpyDeviceToHost, stream_.value));
        sync();
        return result;
    }

    void logits(std::vector<float>& out) override {
        out.resize(cfg_.vocab);
        check(cudaMemcpyAsync(out.data(), sequence().logits, out.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream_.value));
        sync();
    }

    void reset() override {
        auto& state = sequence();
        state.position = 0;
        if (state.index) state.index->reset();
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        for (auto& layer : state.layers) {
            if (layer.conv) clear(layer.conv, size_t(linear_width()) * 3);
            if (layer.recurrent) clear(layer.recurrent, size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim);
            if (layer.ple_history) clear(layer.ple_history, size_t(q.ple_taps - 1) * q.ple_dilation * features());
            // QSA appends each cache row before it can be read. The first token
            // of each group also replaces the old index accumulator.
        }
        clear(state.logits, c.vocab);
        host_hidden_.clear();
        host_prefill_logits_.clear();
    }

    const std::vector<float>& hidden_dump() const override { return host_hidden_; }
    const std::vector<float>& logits_dump() const override { return host_prefill_logits_; }
    void sync() override { check(cudaStreamSynchronize(stream_.value)); }
    size_t device_bytes_weights() const override { return weights_.bytes(); }
    size_t device_bytes_state() const override { return state_.bytes(); }

private:
    const EngineOptions opt_;
    CudaStorage weights_, state_;
    MappedHostStorage host_cache_;
    CudaStream stream_;
    struct WeightFile {
        uint8_t* device = nullptr;
        uint8_t* mapped = nullptr;
        size_t host_begin = 0, host_end = 0;

        uint8_t* at(size_t offset) const {
            if (offset < host_begin) return device + offset;
            if (offset < host_end) return mapped + (offset - host_begin);
            return device + host_begin + (offset - host_end);
        }
    };
    WeightFile file_;
    std::unique_ptr<Qwen4NgramTable> ngrams_;
    std::vector<int64_t> rows_;
    std::vector<Layer> layers_;
    std::vector<Sequence> sequences_;
    int active_ = 0;
    bool keep_index_on_device_ = false;

    QMat embeddings_{}, lm_head_{};
    Qwen4GatedResidualWeights final_mix_{};
    Layer mtp_layer_{};
    Qwen4GatedResidualWeights mtp_mix_{};
    QMat mtp_embed_{}, mtp_hidden_{};
    float *mtp_embed_norm_ = nullptr, *mtp_hidden_norm_ = nullptr;
    Qwen4SparseConfig sparse_{}, mtp_sparse_{};
    MtpStats mtp_stats_{};
    float *mtp_embedding_ = nullptr, *mtp_logits_ = nullptr;
    float *mtp_head_input_ = nullptr, *mtp_head_sums_ = nullptr;
    Qwen4GatedResidualScratch mix_tmp_{};
    Qwen4MoeScratch moe_tmp_{};
    Qwen4LinearAttentionScratch linear_tmp_{};
    Qwen4SparseScratch sparse_tmp_{};
    Qwen4PleScratch ple_tmp_{};
    float *residual_ = nullptr, *mixed_ = nullptr, *branch_ = nullptr, *injection_ = nullptr;
    int *token_ = nullptr, *arg_ = nullptr;
    std::vector<float> router_logits_, host_hidden_, host_logits_, host_prefill_logits_;
    std::vector<Qwen4ExpertRoute> routes_;

    Sequence& sequence() { return sequences_[active_]; }
    int features() const { return cfg_.hidden * cfg_.qwen4.streams; }
    int linear_width() const { return 2 * cfg_.lin_k_heads * cfg_.lin_k_dim + cfg_.lin_v_heads * cfg_.lin_v_dim; }

    template<class T> void clear(T* p, size_t count) {
        if (count) check(cudaMemsetAsync(p, 0, count * sizeof(T), stream_.value));
    }

    static size_t weight_vram_limit() {
        const char* setting = std::getenv("QV_QWEN4_WEIGHT_VRAM_MIB");
        if (!setting) return std::numeric_limits<size_t>::max();
        const std::string_view value(setting);
        size_t mib = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), mib);
        if (error != std::errc{} || end != value.data() + value.size() ||
            mib > (std::numeric_limits<size_t>::max() >> 20)) {
            throw std::runtime_error("QV_QWEN4_WEIGHT_VRAM_MIB must be a nonnegative MiB count");
        }
        return mib << 20;
    }

    void upload_weights(const ModelFile& model, size_t limit = std::numeric_limits<size_t>::max()) {
        std::ifstream input(model.bin_path, std::ios::binary);
        if (!input) throw std::runtime_error("cannot open Qwen4 weights: " + model.bin_path);
        size_t host_end = 0;
        for (const auto& [name, t] : model.tensors) {
            if (name.find(".experts.") == std::string::npos) continue;
            host_end = std::max<size_t>(host_end, std::max(t.off_q + t.nbytes_q, t.off_sm + t.nbytes_sm));
        }
        // Keep the dense tail resident if the expert region alone can cover
        // the offload. Some files interleave small dense tensors with experts.
        const size_t needed = model.bin_size - std::min<size_t>(model.bin_size, limit);
        if (!needed || host_end < needed) host_end = model.bin_size;
        size_t host_begin = host_end - needed;
        auto move_to_boundary = [&](size_t& boundary, bool right) {
            size_t previous;
            do {
                previous = boundary;
                for (const auto& [name, t] : model.tensors) {
                    for (auto [off, size] : {std::pair{t.off, t.nbytes}, std::pair{t.off_q, t.nbytes_q},
                                            std::pair{t.off_sm, t.nbytes_sm}}) {
                        if (off < boundary && size > boundary - off) boundary = right ? off + size : off;
                    }
                }
            } while (boundary != previous);
        };
        if (needed) {
            move_to_boundary(host_begin, false);
            move_to_boundary(host_end, true);
        }
        const size_t host_bytes = host_end - host_begin;
        const size_t device_bytes = model.bin_size - host_bytes;
        file_ = {};
        file_.host_begin = host_begin;
        file_.host_end = host_end;
        file_.device = weights_.alloc<uint8_t>(device_bytes);
        uint8_t* host = nullptr;
        if (host_bytes) file_.mapped = host_cache_.alloc<uint8_t>(host_bytes, &host);
        std::vector<char> chunk(std::min<size_t>(device_bytes, 32u << 20));
        auto upload = [&](size_t bytes, uint8_t* destination) {
            while (bytes) {
                const size_t count = std::min(chunk.size(), bytes);
                if (!input.read(chunk.data(), count)) throw std::runtime_error("short read on Qwen4 weights");
                check(cudaMemcpy(destination, chunk.data(), count, cudaMemcpyHostToDevice));
                destination += count;
                bytes -= count;
            }
        };
        upload(host_begin, file_.device);
        if (host_bytes) {
            if (!input.read(reinterpret_cast<char*>(host), host_bytes))
                throw std::runtime_error("short read on Qwen4 host weights");
            std::fprintf(stderr, "Qwen4 weights: %zu MiB VRAM, %zu MiB mapped RAM\n",
                         device_bytes >> 20, host_bytes >> 20);
        }
        if (host_end < model.bin_size) upload(model.bin_size - host_end, file_.device + host_begin);
    }

    QMat quant(const ModelFile& model, const std::string& name, int n, int k, int experts = 0) {
        const auto& t = model.at(name);
        const auto shape = experts ? std::vector<int64_t>{experts, n, k} : std::vector<int64_t>{n, k};
        if (t.kind != Kind::Quant || t.shape != shape || t.meta8 ||
            (t.group != 64 && t.group != 128) || k % t.group ||
            (t.bits != 2 && t.bits != 3 && t.bits != 4 && t.bits != 5 && t.bits != 6 && t.bits != 8)) {
            throw std::runtime_error("unexpected Qwen4 quant tensor: " + name);
        }
        const size_t rows = size_t(n) * std::max(1, experts);
        if (t.nbytes_q != rows * (k / 32) * t.bits * sizeof(uint32_t) ||
            t.nbytes_sm != rows * (k / t.group) * sizeof(__half2)) {
            throw std::runtime_error("invalid Qwen4 quant tensor size: " + name);
        }
        return {reinterpret_cast<uint32_t*>(file_.at(t.off_q)), reinterpret_cast<__half2*>(file_.at(t.off_sm)),
                n, k, t.bits, t.group == 128 ? 7 : 6};
    }

    float* dense(const ModelFile& model, const std::string& name, size_t count) {
        const auto& t = model.at(name);
        if (t.kind != Kind::F32 || t.nbytes != count * sizeof(float)) {
            throw std::runtime_error("unexpected Qwen4 f32 tensor: " + name);
        }
        return reinterpret_cast<float*>(file_.at(t.off));
    }

    DMat16 dense16(const ModelFile& model, const std::string& name, int n, int k) {
        const auto& t = model.at(name);
        if (t.kind != Kind::F16 || t.shape != std::vector<int64_t>{n, k} ||
            t.nbytes != size_t(n) * k * sizeof(__half)) {
            throw std::runtime_error("unexpected Qwen4 f16 matrix: " + name);
        }
        return {reinterpret_cast<__half*>(file_.at(t.off)), n, k};
    }

    float* transform(const ModelFile& model, const std::string& name, int n, bool log_decay = false) {
        auto* p = dense(model, name, n);
        transform_weights<<<(n + 255) / 256, 256, 0, stream_.value>>>(p, n, log_decay);
        return p;
    }

    Qwen4GatedResidualWeights mixer(const ModelFile& model, const std::string& prefix, bool inject) {
        const int f = features(), r = cfg_.qwen4.mix_rank;
        return {transform(model, prefix + "hc_norm.weight", f),
                quant(model, prefix + "input_mix_weight_down.weight", r, f),
                quant(model, prefix + "input_mix_weight_up.weight", f, r),
                inject ? dense(model, prefix + "block_inject_weight.weight", size_t(cfg_.qwen4.streams) * f) : nullptr};
    }

    void bind_branches(const ModelFile& model, const std::string& base, Layer& layer) {
        const int h = cfg_.hidden;
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        layer.attn_mix = mixer(model, base + "attn_hyper_connection.", true);
        layer.mlp_mix = mixer(model, base + "mlp_hyper_connection.", true);
        const auto m = base + "mlp.";
        layer.mlp = {dense(model, m + "gate.weight", size_t(q.experts) * h),
                     dense(model, m + "shared_expert_gate.weight", h),
                     quant(model, m + "experts.gate_up_proj", 2 * c.inter, h, q.experts),
                     quant(model, m + "experts.down_proj", h, c.inter, q.experts),
                     quant(model, m + "shared_expert.gate_proj.weight", q.shared_width, h),
                     quant(model, m + "shared_expert.up_proj.weight", q.shared_width, h),
                     quant(model, m + "shared_expert.down_proj.weight", h, q.shared_width)};
    }

    Qwen4SparseWeights bind_sparse(const ModelFile& model, const std::string& base) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden;
        const auto a = base + "self_attn.";
        const int hd = c.head_dim, qwidth = c.n_heads * hd, kv = c.n_kv_heads * hd;
        return {quant(model, a + "q_proj.weight", 2 * qwidth, h),
                     quant(model, a + "k_proj.weight", kv, h),
                     quant(model, a + "v_proj.weight", kv, h),
                     quant(model, a + "indexer.index_qk_proj.weight", (q.index_heads + 1) * q.index_dim, h),
                     quant(model, a + "o_proj.weight", h, qwidth),
                     transform(model, a + "q_norm.weight", hd),
                     transform(model, a + "k_norm.weight", hd),
                     transform(model, a + "indexer.q_layernorm.weight", q.index_dim),
                     transform(model, a + "indexer.k_layernorm.weight", q.index_dim)};
    }

    void bind(const ModelFile& model) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden, f = features();
        const std::string prefix = lm;
        embeddings_ = quant(model, prefix + "embed_tokens.weight", c.vocab, h);
        lm_head_ = quant(model, "lm_head.weight", c.vocab, h);
        final_mix_ = mixer(model, prefix + "hyper_connection_mixer.", false);
        for (int i = 0; i < c.n_layers; ++i) {
            const std::string base = prefix + "layers." + std::to_string(i) + ".";
            Layer layer;
            bind_branches(model, base, layer);
            layer.sparse = c.is_attn.at(i);
            if (layer.sparse) {
                layer.qsa = bind_sparse(model, base);
            } else {
                const auto a = base + "linear_attn.";
                const int v = c.lin_v_heads * c.lin_v_dim;
                layer.linear = {quant(model, a + "in_proj_qkv.weight", linear_width(), h),
                                quant(model, a + "in_proj_z.weight", v, h),
                                quant(model, a + "out_proj.weight", h, v),
                                dense16(model, a + "in_proj_a.weight", c.lin_v_heads, h),
                                dense16(model, a + "in_proj_b.weight", c.lin_v_heads, h),
                                dense(model, a + "conv1d.weight", size_t(c.conv_k) * linear_width()),
                                transform(model, a + "A_log", c.lin_v_heads, true),
                                dense(model, a + "dt_bias", c.lin_v_heads),
                                dense(model, a + "norm.weight", c.lin_v_dim)};
            }
            layer.ple = !q.ple_layers.empty() && q.ple_layers.front() == i;
            if (layer.ple) {
                const auto p = base + "ple.";
                layer.ple_weights = {quant(model, p + "key_proj.weight", f, q.ple_width),
                                     quant(model, p + "value_proj.weight", h, q.ple_width),
                                     transform(model, p + "norm_key.weight", f),
                                     transform(model, p + "norm_query.weight", f),
                                     transform(model, p + "norm_conv.weight", f),
                                     dense(model, p + "conv1d.weight", size_t(f) * q.ple_taps),
                                     q.ple_taps, q.ple_dilation};
            }
            layers_.push_back(layer);
        }
    }

    void bind_mtp(const ModelFile& main) {
        auto path = std::filesystem::path(main.bin_path);
        path.replace_extension();
        auto sidecar = ModelFile::open(opt_.mtp_file.empty() ? path.string() + "-mtp.qv" : opt_.mtp_file);
        if (sidecar.cfg.arch != "qwen4_mtp" || sidecar.cfg.hidden != cfg_.hidden ||
            sidecar.cfg.qwen4.streams != cfg_.qwen4.streams ||
            sidecar.cfg.qwen4.experts != cfg_.qwen4.experts) {
            throw std::runtime_error("incompatible Qwen4 MTP sidecar");
        }
        const auto main_weights = file_;
        upload_weights(sidecar);
        mtp_layer_.sparse = true;
        bind_branches(sidecar, "mtp.layers.0.", mtp_layer_);
        mtp_layer_.qsa = bind_sparse(sidecar, "mtp.layers.0.");
        mtp_sparse_ = sparse_;
        mtp_mix_ = mixer(sidecar, "mtp.hyper_connection_mixer.", false);
        const int h = cfg_.hidden;
        mtp_embed_ = quant(sidecar, "mtp.fc_embedding.weight", h, h);
        mtp_hidden_ = quant(sidecar, "mtp.fc_hidden.weight", h, h);
        mtp_embed_norm_ = transform(sidecar, "mtp.pre_fc_norm_embedding.weight", h);
        mtp_hidden_norm_ = transform(sidecar, "mtp.pre_fc_norm_hidden.weight", features());
        file_ = main_weights;
    }

    void allocate_workspaces() {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int h = c.hidden, f = features(), v = c.lin_v_heads * c.lin_v_dim;
        const int k = c.n_kv_heads * c.head_dim, a = c.n_heads * c.head_dim;
        const int expert_width = std::max(c.inter, q.shared_width);
        const int groups = opt_.max_ctx / q.index_group;
        const int selected = int(std::min<int64_t>(opt_.max_ctx, int64_t(q.index_budget) + q.index_group - 1));
        auto ff = [&](size_t n) { return state_.alloc<float>(n); };
        residual_ = ff(f);
        mixed_ = ff(h);
        branch_ = ff(h);
        injection_ = ff(q.streams);
        token_ = state_.alloc<int>(1);
        arg_ = state_.alloc<int>(opt_.mtp ? 2 : 1);
        mix_tmp_ = {ff(f), ff(q.mix_rank), ff(f), ff(std::max(f, q.mix_rank) / 32)};
        moe_tmp_ = {ff(q.experts + 1), ff(2 * expert_width), ff(expert_width), ff(h),
                    ff(h / 32), ff(expert_width / 32)};
        router_logits_.resize(q.experts + 1);
        routes_.resize(q.topk);
        linear_tmp_ = {ff(linear_width()), ff(linear_width()), ff(v), ff(c.lin_v_heads),
                       ff(c.lin_v_heads), ff(v), ff(std::max(h, v) / 32)};
        sparse_tmp_ = {ff(2 * a), ff(k), ff(k), ff((q.index_heads + 1) * q.index_dim),
                       ff(a), ff(q.index_heads * q.index_dim), state_.alloc<int>(selected),
                       ff(size_t(c.n_heads) * selected), ff(a), ff(std::max(h, a) / 32)};
        if (opt_.max_ctx >= 32768) {
            sparse_tmp_.gathered_k = state_.alloc<__half>(size_t(selected) * k);
            sparse_tmp_.gathered_v = state_.alloc<__half>(size_t(selected) * k);
        }
        if (groups > q.index_budget / q.index_group) {
            sparse_tmp_.group_ranks = state_.alloc<uint64_t>(groups);
            sparse_tmp_.sorted_group_ranks = state_.alloc<uint64_t>(groups);
            sparse_tmp_.sort_workspace_bytes = qwen4_sparse_sort_workspace_size(groups);
            sparse_tmp_.sort_workspace = state_.alloc<unsigned char>(sparse_tmp_.sort_workspace_bytes);
        }
        if (opt_.mtp) {
            mtp_embedding_ = ff(h);
            mtp_logits_ = ff(c.vocab);
            mtp_head_input_ = ff(h);
            mtp_head_sums_ = ff(h / 32);
        }

        if (ngrams_) {
            const int row = ngrams_->row_width();
            auto* zero = state_.alloc<int>(1);
            clear(zero, 1);
            ple_tmp_ = {state_.alloc<uint32_t>(row / 4), state_.alloc<__half2>(row / 64), zero,
                        ff(q.ple_width), ff(q.ple_width / 32), ff(f), ff(f), ff(f), ff(h), ff(f), ff(f)};
        }
    }

    Qwen4SparseState allocate_sparse(int cap) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const size_t count = size_t(cap) * c.n_kv_heads * c.head_dim;
        const bool host = cap >= 32768;
        auto kv = [&] { return host ? host_cache_.alloc<__half>(count) : state_.alloc<__half>(count); };
        const size_t index_count = size_t(cap / q.index_group) * q.index_dim;
        auto* index = host && !keep_index_on_device_
            ? host_cache_.alloc<float>(index_count) : state_.alloc<float>(index_count);
        return {kv(), kv(), index, state_.alloc<float>(q.index_dim), cap};
    }

    void allocate_sequence(Sequence& sequence) {
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const int cap = opt_.max_ctx;
        auto ff = [&](size_t n) { return state_.alloc<float>(n); };
        sequence.logits = ff(c.vocab);
        if (opt_.mtp) {
            sequence.last_hidden = ff(features());
            sequence.mtp_cache = allocate_sparse(cap);
        }
        for (const auto& layer : layers_) {
            LayerState state;
            if (layer.sparse) {
                state.qsa = allocate_sparse(cap);
            } else {
                state.conv = ff(size_t(linear_width()) * 3);
                state.recurrent = ff(size_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim);
            }
            if (layer.ple) state.ple_history = ff(size_t(q.ple_taps - 1) * q.ple_dilation * features());
            sequence.layers.push_back(state);
        }
    }

    void dump(const float* ptr, int width) {
        if (!opt_.dump_hidden) return;
        const size_t begin = host_hidden_.size();
        host_hidden_.resize(begin + width);
        check(cudaMemcpyAsync(host_hidden_.data() + begin, ptr, width * sizeof(float),
                              cudaMemcpyDeviceToHost, stream_.value));
        sync();
    }

    bool draft(Sequence& seq, int pos, bool propose) {
        if (!opt_.mtp || pos == 0) return false;
        const int h = cfg_.hidden, streams = cfg_.qwen4.streams;
        const float eps = cfg_.eps;
        const auto stream = stream_.value;
        const auto& layer = mtp_layer_;
        embed(embeddings_, token_, branch_, stream);
        rmsnorm(branch_, mtp_embed_norm_, mixed_, mix_tmp_.sums, h, eps, stream);
        gemv_q(mtp_embed_, mixed_, mix_tmp_.sums, mtp_embedding_, nullptr, stream);
        for (int j = 0; j < streams; ++j) {
            const int offset = j * h;
            rmsnorm(seq.last_hidden + offset, mtp_hidden_norm_ + offset,
                    mixed_, mix_tmp_.sums, h, eps, stream);
            gemv_q(mtp_hidden_, mixed_, mix_tmp_.sums, residual_ + offset, nullptr, stream);
        }
        add_embedding<<<(features() + 255) / 256, 256, 0, stream>>>(
            residual_, mtp_embedding_, features(), h);
        qwen4_mix_residual(layer.attn_mix, mix_tmp_, residual_, mixed_, injection_, streams, h, eps, stream);
        // Position zero of the draft sequence pairs main hidden[0] with token[1].
        qwen4_sparse_attention(mtp_sparse_, layer.qsa, seq.mtp_cache, sparse_tmp_, mixed_, branch_, pos - 1,
                               stream, !propose, 1);
        if (!propose) return false;
        qwen4_inject_residual(residual_, branch_, injection_, streams, h, stream);
        qwen4_mix_residual(layer.mlp_mix, mix_tmp_, residual_, mixed_, injection_, streams, h, eps, stream);
        qwen4_moe(layer.mlp, moe_tmp_, mixed_, branch_, router_logits_, routes_, cfg_.qwen4.normalize_topk, stream);
        qwen4_inject_residual(residual_, branch_, injection_, streams, h, stream);
        qwen4_mix_residual(mtp_mix_, mix_tmp_, residual_, mtp_head_input_, nullptr, streams, h, eps, stream);
        xsum32(mtp_head_input_, mtp_head_sums_, h, stream);
        return true;
    }

    bool forward(int token, int pos, bool need_logits, bool propose = false) {
        auto& seq = sequence();
        if (pos != seq.position || pos < 0 || pos >= opt_.max_ctx || token < 0 || token >= cfg_.vocab) {
            throw std::out_of_range("Qwen4 token or non-contiguous position");
        }
        const auto& c = cfg_;
        const auto& q = c.qwen4;
        const auto stream = stream_.value;
        const int h = c.hidden;
        host_hidden_.clear();
        check(cudaMemcpyAsync(token_, &token, sizeof(int), cudaMemcpyHostToDevice, stream));
        const bool proposed = draft(seq, pos, propose);
        embed(embeddings_, token_, residual_, stream);
        for (int i = 1; i < q.streams; ++i) {
            check(cudaMemcpyAsync(residual_ + i * h, residual_, h * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        dump(residual_, features());
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            auto& cache = seq.layers[i];
            if (layer.ple) {
                seq.index->append(token, rows_);
                qwen4_ple(layer.ple_weights, ple_tmp_, *ngrams_, rows_, residual_, cache.ple_history,
                          q.streams, h, pos, c.eps, stream);
            }
            qwen4_mix_residual(layer.attn_mix, mix_tmp_, residual_, mixed_, injection_, q.streams, h, c.eps, stream);
            if (layer.sparse) {
                qwen4_sparse_attention(sparse_, layer.qsa, cache.qsa, sparse_tmp_, mixed_, branch_, pos, stream);
            } else {
                qwen4_linear_attention(layer.linear, linear_tmp_, mixed_, branch_, cache.conv, cache.recurrent,
                                       c.lin_k_heads, c.lin_v_heads, c.eps, stream);
            }
            qwen4_inject_residual(residual_, branch_, injection_, q.streams, h, stream);

            qwen4_mix_residual(layer.mlp_mix, mix_tmp_, residual_, mixed_, injection_, q.streams, h, c.eps, stream);
            qwen4_moe(layer.mlp, moe_tmp_, mixed_, branch_, router_logits_, routes_, q.normalize_topk, stream);
            qwen4_inject_residual(residual_, branch_, injection_, q.streams, h, stream);
            dump(residual_, features());
        }
        if (opt_.mtp) {
            check(cudaMemcpyAsync(seq.last_hidden, residual_, size_t(features()) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
        }
        if (need_logits) {
            qwen4_mix_residual(final_mix_, mix_tmp_, residual_, mixed_, nullptr, q.streams, h, c.eps, stream);
            dump(mixed_, h);
            xsum32(mixed_, mix_tmp_.sums, h, stream);
            if (proposed) {
                gemv_q_pair(lm_head_, mixed_, mix_tmp_.sums, seq.logits,
                            mtp_head_input_, mtp_head_sums_, mtp_logits_, stream);
            } else {
                gemv_q(lm_head_, mixed_, mix_tmp_.sums, seq.logits, nullptr, stream);
            }
        }
        ++seq.position;
        return proposed;
    }
};

} // namespace

std::unique_ptr<Engine> make_cuda_qwen4_engine(const ModelFile& model, const EngineOptions& opt) {
    return std::make_unique<CudaQwen4Engine>(model, opt);
}

} // namespace qv
