#include "qv/qwen4_ngram.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace qv {

Qwen4NgramIndex::Qwen4NgramIndex(int32_t eos, std::span<const int64_t> multipliers,
                               std::span<const Qwen4NgramHead> heads)
    : eos_(eos), multipliers_(multipliers.begin(), multipliers.end()),
      heads_(heads.begin(), heads.end()), heads_per_order_(0) {
    if (eos < 0 || multipliers.size() < 2 || heads.empty() ||
        heads.size() % (multipliers.size() - 1) != 0) {
        throw std::invalid_argument("invalid Qwen4 n-gram dimensions");
    }
    for (const auto& head : heads_) {
        if (head.vocab_size <= 0 || head.offset < 0 ||
            head.offset > std::numeric_limits<int64_t>::max() - (head.vocab_size - 1)) {
            throw std::invalid_argument("invalid Qwen4 n-gram head range");
        }
    }
    heads_per_order_ = heads_.size() / (multipliers_.size() - 1);
    previous_.assign(multipliers_.size() - 1, eos_);
}

void Qwen4NgramIndex::reset() {
    std::fill(previous_.begin(), previous_.end(), eos_);
}

void Qwen4NgramIndex::restore(std::span<const int32_t> previous) {
    if (previous.size() != previous_.size()) {
        throw std::invalid_argument("invalid Qwen4 n-gram state size");
    }
    std::copy(previous.begin(), previous.end(), previous_.begin());
}

void Qwen4NgramIndex::append(int32_t token, std::span<int64_t> rows) {
    if (token < 0 || rows.size() != heads_.size()) {
        throw std::invalid_argument("invalid Qwen4 token or n-gram output size");
    }

    // Torch int64 multiplication wraps. The remainder uses the signed result
    // of the XOR and is always nonnegative for a positive vocabulary size.
    uint64_t mixed = uint64_t(token) * multipliers_[0];
    size_t head_id = 0;
    for (size_t i = 0; i < previous_.size(); ++i) {
        mixed ^= uint64_t(previous_[i]) * multipliers_[i + 1];
        const auto signed_id = std::bit_cast<int64_t>(mixed);
        for (size_t j = 0; j < heads_per_order_; ++j, ++head_id) {
            const auto& head = heads_[head_id];
            int64_t remainder = signed_id % head.vocab_size;
            if (remainder < 0) {
                remainder += head.vocab_size;
            }
            rows[head_id] = head.offset + remainder;
        }
    }

    // EOS itself uses the preceding context. The next token starts fresh.
    if (token == eos_) {
        reset();
    } else {
        std::move_backward(previous_.begin(), previous_.end() - 1, previous_.end());
        previous_[0] = token;
    }
}

Qwen4NgramTable::Qwen4NgramTable(const std::string& path) : file_(ModelFile::open(path)) {
    if (file_.cfg.arch != "qwen4_ngram") {
        throw std::runtime_error("expected a Qwen4 n-gram sidecar");
    }
    const auto& cfg = file_.cfg.ngram;
    if (cfg.row_starts.empty() || cfg.row_starts.front() != 0 ||
        cfg.total_rows <= 0 || cfg.row_width <= 0 ||
        cfg.head_sizes.size() != cfg.head_offsets.size()) {
        throw std::runtime_error("invalid Qwen4 n-gram table metadata");
    }
    for (size_t i = 0; i < cfg.head_sizes.size(); ++i) {
        const auto offset = cfg.head_offsets[i];
        if (offset < 0 || offset >= cfg.total_rows ||
            cfg.head_sizes[i] <= 0 || cfg.head_sizes[i] > cfg.total_rows - offset) {
            throw std::runtime_error("Qwen4 n-gram head extends past the table");
        }
    }

    for (size_t i = 0; i < cfg.row_starts.size(); ++i) {
        const auto& tensor = file_.at("ngram." + std::to_string(i));
        const int64_t start = cfg.row_starts[i];
        const int64_t end = i + 1 < cfg.row_starts.size() ? cfg.row_starts[i + 1] : cfg.total_rows;
        if (start < 0 || end <= start || end > cfg.total_rows ||
            tensor.shape.size() != 2 || tensor.shape[0] != end - start || tensor.shape[1] != cfg.row_width ||
            tensor.kind != Kind::Quant || tensor.meta8 ||
            (tensor.group != 64 && tensor.group != 128) || cfg.row_width % tensor.group != 0 ||
            (tensor.bits != 2 && tensor.bits != 3 && tensor.bits != 4 &&
             tensor.bits != 5 && tensor.bits != 6 && tensor.bits != 8)) {
            throw std::runtime_error("invalid Qwen4 n-gram chunk: " + tensor.name);
        }
        const size_t codes_stride = size_t(cfg.row_width) / 8 * tensor.bits;
        const size_t metadata_stride = size_t(cfg.row_width) / tensor.group * 4;
        const uint64_t count = end - start;
        if (tensor.nbytes_q % codes_stride || tensor.nbytes_q / codes_stride != count ||
            tensor.nbytes_sm % metadata_stride || tensor.nbytes_sm / metadata_stride != count ||
            tensor.off_q > file_.bin_size || tensor.nbytes_q > file_.bin_size - tensor.off_q ||
            tensor.off_sm > file_.bin_size || tensor.nbytes_sm > file_.bin_size - tensor.off_sm) {
            throw std::runtime_error("invalid Qwen4 n-gram chunk offsets: " + tensor.name);
        }
        chunks_.push_back({tensor.off_q, tensor.off_sm, codes_stride, metadata_stride, tensor.bits, tensor.group});
    }
    // Reuse ModelFile's read-only mapping and lifetime management.
    constexpr auto mapping = "qwen4_ngram_file";
    file_.blobs.insert_or_assign(mapping, BlobInfo{0, file_.bin_size});
    bytes_ = file_.blob(mapping);
}

Qwen4NgramIndex Qwen4NgramTable::make_index() const {
    const auto& cfg = file_.cfg.ngram;
    std::vector<Qwen4NgramHead> heads;
    heads.reserve(cfg.head_sizes.size());
    for (size_t i = 0; i < cfg.head_sizes.size(); ++i) {
        heads.push_back({cfg.head_sizes[i], cfg.head_offsets[i]});
    }
    return Qwen4NgramIndex(file_.cfg.eos, cfg.multipliers, heads);
}

Qwen4NgramRow Qwen4NgramTable::row(int64_t id) const {
    const auto& cfg = file_.cfg.ngram;
    if (id < 0 || id >= cfg.total_rows) {
        throw std::out_of_range("Qwen4 n-gram row outside the table");
    }
    const size_t i = std::upper_bound(cfg.row_starts.begin(), cfg.row_starts.end(), id)
                   - cfg.row_starts.begin() - 1;
    const size_t local = id - cfg.row_starts[i];
    const auto& chunk = chunks_[i];
    return {
        bytes_.substr(chunk.codes_offset + local * chunk.codes_stride, chunk.codes_stride),
        bytes_.substr(chunk.metadata_offset + local * chunk.metadata_stride, chunk.metadata_stride),
        chunk.bits, chunk.group,
    };
}

} // namespace qv
