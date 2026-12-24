#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {

constexpr int BARS_PER_DAY = 48;
constexpr int NUM_FACTORS = 7;

void compute_range(
    const double* opens,
    const double* closes,
    const double* vols,
    const double* amts,
    double* out,
    py::ssize_t start_day,
    py::ssize_t end_day,
    int idx_0935,
    int idx_1000,
    int idx_1430,
    int idx_1500,
    int tail_start_idx,
    int tail_end_idx
) {
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    double rets[BARS_PER_DAY];
    std::pair<double, int> amt_idx[BARS_PER_DAY];

    for (py::ssize_t d = start_day; d < end_day; ++d) {
        const py::ssize_t base = d * BARS_PER_DAY;
        const double* op = opens + base;
        const double* cl = closes + base;
        const double* vo = vols + base;
        const double* am = amts + base;
        double* dst = out + d * NUM_FACTORS;

        // 1. tail_ret_30m
        const double p1430 = cl[idx_1430];
        const double p1500 = cl[idx_1500];
        if (p1430 > 0.0 && p1500 > 0.0 && std::isfinite(p1430) && std::isfinite(p1500)) {
            dst[0] = p1500 / p1430 - 1.0;
        } else {
            dst[0] = nan_val;
        }

        // 2. tail_amt_ratio_30m & totals
        double tot_amt = 0.0;
        double tail_amt = 0.0;
        double tot_vol = 0.0;
        double sum_c = 0.0;
        double sum_v = 0.0;
        for (int i = 0; i < BARS_PER_DAY; ++i) {
            tot_amt += am[i];
            tot_vol += vo[i];
            sum_c += cl[i];
            sum_v += vo[i];
            if (i >= tail_start_idx && i <= tail_end_idx) {
                tail_amt += am[i];
            }
            amt_idx[i] = {am[i], i};
        }
        if (tot_amt > 0.0 && std::isfinite(tot_amt) && std::isfinite(tail_amt)) {
            dst[1] = tail_amt / tot_amt;
        } else {
            dst[1] = nan_val;
        }

        // 3. open_ret_30m
        const double o0935 = op[idx_0935];
        const double c1000 = cl[idx_1000];
        if (o0935 > 0.0 && c1000 > 0.0 && std::isfinite(o0935) && std::isfinite(c1000)) {
            dst[2] = c1000 / o0935 - 1.0;
        } else {
            dst[2] = nan_val;
        }

        // 4. intraday_pv_corr
        const double mean_c = sum_c / BARS_PER_DAY;
        const double mean_v = sum_v / BARS_PER_DAY;
        double num = 0.0;
        double ss_c = 0.0;
        double ss_v = 0.0;
        for (int i = 0; i < BARS_PER_DAY; ++i) {
            const double dc = cl[i] - mean_c;
            const double dv = vo[i] - mean_v;
            num += dc * dv;
            ss_c += dc * dc;
            ss_v += dv * dv;
        }
        const double denom = std::sqrt(ss_c * ss_v);
        dst[3] = (denom > 1e-12) ? (num / denom) : 0.0;

        // 5. up_down_vol_asym
        rets[0] = cl[0] / op[0] - 1.0;
        for (int i = 1; i < BARS_PER_DAY; ++i) {
            rets[i] = cl[i] / cl[i - 1] - 1.0;
        }
        double up_r2 = 0.0;
        double dn_r2 = 0.0;
        double tot_r2 = 0.0;
        for (int i = 0; i < BARS_PER_DAY; ++i) {
            const double r = rets[i];
            const double r2 = r * r;
            tot_r2 += r2;
            if (r > 0.0) {
                up_r2 += r2;
            } else if (r < 0.0) {
                dn_r2 += r2;
            }
        }
        dst[4] = (up_r2 - dn_r2) / (tot_r2 + 1e-12);

        // 6. close_vwap_dev
        if (tot_vol > 0.0 && p1500 > 0.0 && std::isfinite(tot_amt)) {
            const double vwap = tot_amt / tot_vol;
            dst[5] = (vwap > 0.0 && std::isfinite(vwap)) ? (p1500 / vwap - 1.0) : nan_val;
        } else {
            dst[5] = nan_val;
        }

        // 7. smart_amt_ret (top 10 bars by amount; deterministic tie-break by index)
        std::nth_element(
            amt_idx,
            amt_idx + (BARS_PER_DAY - 10),
            amt_idx + BARS_PER_DAY,
            [](const auto& a, const auto& b) {
                return (a.first < b.first) || (a.first == b.first && a.second < b.second);
            }
        );
        double prod = 1.0;
        for (int k = BARS_PER_DAY - 10; k < BARS_PER_DAY; ++k) {
            prod *= (1.0 + rets[amt_idx[k].second]);
        }
        dst[6] = prod - 1.0;
    }
}

}  // namespace

py::array_t<double> compute_7factors_batch(
    py::array_t<double, py::array::c_style | py::array::forcecast> opens,
    py::array_t<double, py::array::c_style | py::array::forcecast> closes,
    py::array_t<double, py::array::c_style | py::array::forcecast> vols,
    py::array_t<double, py::array::c_style | py::array::forcecast> amts,
    int idx_0935,
    int idx_1000,
    int idx_1430,
    int idx_1500,
    int tail_start_idx,
    int tail_end_idx,
    int num_threads = 1
) {
    if (opens.ndim() != 2 || opens.shape(1) != BARS_PER_DAY) {
        throw std::invalid_argument("opens must have shape (N_days, 48)");
    }
    const py::ssize_t n_days = opens.shape(0);
    for (const auto* arr : {&closes, &vols, &amts}) {
        if (arr->ndim() != 2 || arr->shape(0) != n_days || arr->shape(1) != BARS_PER_DAY) {
            throw std::invalid_argument("all input arrays must have identical shape (N_days, 48)");
        }
    }

    py::array_t<double> result({n_days, static_cast<py::ssize_t>(NUM_FACTORS)});
    const double* op_ptr = opens.data();
    const double* cl_ptr = closes.data();
    const double* vo_ptr = vols.data();
    const double* am_ptr = amts.data();
    double* out_ptr = result.mutable_data();

    const int threads = std::max(1, std::min<int>(num_threads, static_cast<int>(std::max<py::ssize_t>(1, n_days))));
    {
        py::gil_scoped_release release;
        if (threads == 1 || n_days < 1024) {
            compute_range(op_ptr, cl_ptr, vo_ptr, am_ptr, out_ptr, 0, n_days,
                          idx_0935, idx_1000, idx_1430, idx_1500, tail_start_idx, tail_end_idx);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(threads);
            const py::ssize_t chunk = (n_days + threads - 1) / threads;
            for (int t = 0; t < threads; ++t) {
                const py::ssize_t s = t * chunk;
                const py::ssize_t e = std::min(n_days, s + chunk);
                if (s >= e) break;
                pool.emplace_back(
                    compute_range, op_ptr, cl_ptr, vo_ptr, am_ptr, out_ptr, s, e,
                    idx_0935, idx_1000, idx_1430, idx_1500, tail_start_idx, tail_end_idx
                );
            }
            for (auto& th : pool) {
                th.join();
            }
        }
    }
    return result;
}

using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Offsets = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

static double price_return(double end, double start) {
    if (std::isfinite(end) && std::isfinite(start) && end > 0 && start > 0)
        return end / start - 1.0;
    return std::numeric_limits<double>::quiet_NaN();
}

static void state_stock(const double* op, const double* cl, const double* amt,
                        double* output, std::int64_t first, std::int64_t last) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    double amt_ring[20];
    std::fill_n(amt_ring, 20, nan);
    double ewma = nan;
    for (auto d = first; d < last; ++d) {
        const auto base = d * BARS_PER_DAY;
        double* out = output + d * NUM_FACTORS;
        double rets[48];
        double total_amt = 0, tail_amt = 0, total_sq = 0, tail_sq = 0;
        for (int i = 0; i < BARS_PER_DAY; ++i) {
            rets[i] = price_return(cl[base+i], i ? cl[base+i-1] : op[base]);
            const double sq = rets[i] * rets[i];
            const double a = amt[base+i] >= 0 ? amt[base+i] : nan;
            total_amt += a;
            total_sq += sq;
            if (i >= 42) {
                tail_amt += a;
                tail_sq += sq;
            }
        }
        out[0] = price_return(cl[base+47], cl[base+41]);
        out[1] = price_return(cl[base+41], op[base]);
        out[2] = std::isfinite(total_amt) && total_amt > 0 ? tail_amt / total_amt : nan;
        int count = 0;
        double sum = 0;
        for (double prior : amt_ring) {
            if (std::isfinite(prior)) { sum += prior; ++count; }
        }
        out[3] = count >= 5 ? std::log((out[2] + 1e-6) / (sum / count + 1e-6)) : nan;
        amt_ring[(d-first) % 20] = out[2];
        out[5] = out[0] - ewma;
        if (std::isfinite(out[0]))
            ewma = std::isfinite(ewma) ? 0.4 * out[0] + 0.6 * ewma : out[0];
        out[4] = ewma;
        out[6] = tail_sq / (total_sq + 1e-12);
    }
}

py::array_t<double> compute_v2_intraday_state_batch(Matrix opens, Matrix closes, Matrix amts,
                                                     Offsets offsets, int num_threads) {
    if (opens.ndim() != 2 || opens.shape(1) != BARS_PER_DAY)
        throw std::invalid_argument("expected (stock-days, 48) matrices");
    const auto n = opens.shape(0);
    for (auto* a : {&closes, &amts})
        if (a->ndim() != 2 || a->shape(1) != BARS_PER_DAY || a->shape(0) != n)
            throw std::invalid_argument("incompatible matrix shapes");
    if (offsets.ndim() != 1 || offsets.size() < 1 || num_threads < 1)
        throw std::invalid_argument("invalid offsets or thread count");
    const auto* edges = offsets.data();
    const auto stocks = offsets.size() - 1;
    if (edges[0] != 0 || edges[stocks] != n || !std::is_sorted(edges, edges+stocks+1))
        throw std::invalid_argument("invalid stock boundaries");
    py::array_t<double> result({n, static_cast<py::ssize_t>(NUM_FACTORS)});
    const double *op = opens.data(), *cl = closes.data(), *am = amts.data();
    double* out = result.mutable_data();
    const auto workers = std::min<py::ssize_t>(num_threads, stocks);
    {
        py::gil_scoped_release release;
        auto run = [&](py::ssize_t t) {
            for (auto s = t; s < stocks; s += workers)
                state_stock(op, cl, am, out, edges[s], edges[s+1]);
        };
        std::vector<std::thread> pool;
        try {
            for (py::ssize_t t = 1; t < workers; ++t) pool.emplace_back(run, t);
            if (workers) run(0);
        } catch (...) {
            for (auto& thread : pool) thread.join();
            throw;
        }
        for (auto& thread : pool) thread.join();
    }
    return result;
}

PYBIND11_MODULE(_intraday_factors_cpp, m) {
    m.doc() = "C++17 batch 5-minute intraday factor engine";
    m.def("compute_v2_intraday_state_batch", &compute_v2_intraday_state_batch,
          py::arg("opens"), py::arg("closes"), py::arg("amts"), py::arg("stock_offsets"),
          py::arg("num_threads") = 1);
    m.def(
        "compute_7factors_batch",
        &compute_7factors_batch,
        py::arg("opens"),
        py::arg("closes"),
        py::arg("vols"),
        py::arg("amts"),
        py::arg("idx_0935"),
        py::arg("idx_1000"),
        py::arg("idx_1430"),
        py::arg("idx_1500"),
        py::arg("tail_start_idx"),
        py::arg("tail_end_idx"),
        py::arg("num_threads") = 1
    );
}
