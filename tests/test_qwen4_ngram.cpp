#include "qv/qwen4_ngram.h"

#include <array>
#include <iostream>

int main() {
    constexpr int32_t eos = 248044;
    constexpr std::array<int64_t, 3> multipliers{9223372036854775783LL, 433494437, -3266489917LL};
    constexpr std::array<qv::Qwen4NgramHead, 4> heads{{{7, 0}, {11, 7}, {13, 18}, {17, 31}}};
    constexpr std::array<int32_t, 6> tokens{9, 8, eos, 7, 6, 5};
    // Transformers' signed int64 XOR and remainder, with EOS segment padding.
    constexpr std::array<std::array<int64_t, 4>, 6> expected{{
        {5, 11, 29, 33}, {2, 7, 22, 35}, {5, 10, 27, 36},
        {2, 8, 19, 39}, {3, 13, 21, 41}, {2, 7, 19, 45},
    }};

    qv::Qwen4NgramIndex index(eos, multipliers, heads);
    std::array<int64_t, heads.size()> actual{};
    for (size_t i = 0; i < tokens.size(); ++i) {
        index.append(tokens[i], actual);
        if (actual != expected[i]) {
            std::cerr << "unexpected n-gram rows at token " << i << '\n';
            return 1;
        }
    }

    index.reset();
    index.append(tokens.front(), actual);
    if (actual != expected.front()) {
        std::cerr << "reset did not clear n-gram history\n";
        return 1;
    }
}
