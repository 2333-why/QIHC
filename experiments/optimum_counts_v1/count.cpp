// Direct enumeration of the binary cube, independent of any solver.
// The first program is the reference. Count intersections with its minimizers.
// No threshold, reference value or certificate is passed to this program.
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

using Int = std::int64_t;
using Mask = std::uint32_t;
constexpr int N = 28;

struct Row {
    int op;  // 0: equal, 1: lower bound, -1: upper bound
    Int rhs, sum = 0;
    int violated() const {
        if (op == 0) return sum != rhs;
        return op > 0 ? sum < rhs : sum > rhs;
    }
};

struct Program {
    Int cost = 0;
    int violations = 0;
    std::array<Int, N> linear{};
    std::array<std::vector<std::pair<Mask, Int>>, N> pairs;
    std::array<std::vector<std::pair<int, Int>>, N> incident;
    std::vector<Row> rows;
    Int best = std::numeric_limits<Int>::max();
    Int count = 0;

    void read(int n) {
        for (int i = 0; i < n; ++i) std::cin >> linear[i];
        int nq;
        std::cin >> nq;
        for (int k = 0; k < nq; ++k) {
            int i, j;
            Int w;
            std::cin >> i >> j >> w;
            if (i < 0 || j < 0 || i >= n || j >= n) throw std::runtime_error("index");
            if (i == j) {
                linear[i] += w;
            } else {
                pairs[i].emplace_back(1u << j, w);
                pairs[j].emplace_back(1u << i, w);
            }
        }
        int nr;
        std::cin >> nr;
        for (int r = 0; r < nr; ++r) {
            Row row{};
            std::cin >> row.op >> row.rhs;
            for (int j = 0; j < n; ++j) {
                Int coeff;
                std::cin >> coeff;
                if (coeff) incident[j].emplace_back(r, coeff);
            }
            violations += row.violated();
            rows.push_back(row);
        }
    }

    inline void update(int i, int step, Mask x) {
        Int field = linear[i];
        for (auto [bit, w] : pairs[i]) {
            if (bit & x) field += w;
        }
        cost += step * field;
        for (auto [r, w] : incident[i]) {
            Row& row = rows[r];
            violations -= row.violated();
            row.sum += step * w;
            violations += row.violated();
        }
    }
};

int main() {
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    int n, m;
    std::cin >> n >> m;
    if (n < 1 || n > N || m < 1 || m > 3) return 2;
    std::array<Program, 3> programs;
    std::array<Int, 3> overlap{};
    for (int j = 0; j < m; ++j) programs[j].read(n);

    // Reflected Gray order visits every assignment once, starting at zero.
    Mask x = 0;
    const Mask total = 1u << n;
    for (Mask t = 0; t < total; ++t) {
        if (t) {
            int i = __builtin_ctz(t);
            x ^= 1u << i;
            int step = (x & (1u << i)) ? 1 : -1;
            for (int j = 0; j < m; ++j) programs[j].update(i, step, x);
        }
        bool reference = false;
        for (int j = 0; j < m; ++j) {
            auto& p = programs[j];
            if (p.violations || p.cost > p.best) continue;
            if (p.cost < p.best) {
                p.best = p.cost;
                p.count = 0;
                // A strict improvement discards every previously counted tie.
                if (j == 0) overlap.fill(0);
                else overlap[j] = 0;
            }
            ++p.count;
            if (j == 0) reference = true;
            if (reference) ++overlap[j];
        }
    }
    for (int j = 0; j < m; ++j) {
        auto& p = programs[j];
        std::cout << (p.count ? p.best : 0) << ' ' << p.count << ' ' << overlap[j] << '\n';
    }
}
