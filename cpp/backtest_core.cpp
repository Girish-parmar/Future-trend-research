// backtest_core: the daily execution loop of fbt/backtest.py, in C++17.
//
// Optional component. It reproduces the Python loop exactly so the slow part
// of a research backtest can move to a compiled language without changing
// results (scripts/compare_cpp.py checks they match).
//
// Input CSV (header required): open,close,roll,ideal,avg_pos
//   ideal   = contracts we want to hold, decided at that day's close
//   avg_pos = "average" position size, used for the no-trade buffer
// Usage: backtest_core <input.csv> <output.csv> <multiplier> <cost_per_contract> <buffer>
// Output CSV: position,traded,gross_pnl,costs,pnl

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Bar {
    double open, close, ideal, avg_pos;
    bool roll;
};

struct DayResult {
    double position, traded, gross_pnl, costs, pnl;
};

std::vector<Bar> read_bars(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(in, line);  // header
    std::vector<Bar> bars;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        std::vector<std::string> f;
        while (std::getline(ss, cell, ',')) f.push_back(cell);
        if (f.size() < 5) throw std::runtime_error("bad row: " + line);
        Bar b{std::stod(f[0]), std::stod(f[1]), std::stod(f[3]), std::stod(f[4]),
              f[2] == "1" || f[2] == "True" || f[2] == "true"};
        bars.push_back(b);
    }
    return bars;
}

std::vector<DayResult> run(const std::vector<Bar>& bars, double mult, double cost_per_contract,
                           double buffer) {
    const std::size_t n = bars.size();
    std::vector<DayResult> out(n, DayResult{0, 0, 0, 0, 0});
    for (std::size_t t = 1; t < n; ++t) {
        const double prev = out[t - 1].position;
        const double want = bars[t - 1].ideal;      // decided at yesterday's close
        double now = prev;
        if (std::fabs(want - prev) > buffer * std::max(bars[t - 1].avg_pos, 1e-9)) {
            now = std::nearbyint(want);              // round half to even, like numpy
        }
        const double traded = bars[t].roll ? std::fabs(prev) + std::fabs(now) : std::fabs(now - prev);
        const double gross = (prev * (bars[t].open - bars[t - 1].close)
                              + now * (bars[t].close - bars[t].open)) * mult;
        const double costs = traded * cost_per_contract;
        out[t] = DayResult{now, traded, gross, costs, gross - costs};
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: backtest_core <in.csv> <out.csv> <multiplier> <cost_per_contract> <buffer>\n";
        return 2;
    }
    try {
        const auto bars = read_bars(argv[1]);
        const auto res = run(bars, std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]));
        std::ofstream out(argv[2]);
        out.precision(12);
        out << "position,traded,gross_pnl,costs,pnl\n";
        double total = 0;
        for (const auto& r : res) {
            out << r.position << ',' << r.traded << ',' << r.gross_pnl << ',' << r.costs << ',' << r.pnl << '\n';
            total += r.pnl;
        }
        std::cout << "days=" << res.size() << " total_pnl=" << total << "\n";
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
