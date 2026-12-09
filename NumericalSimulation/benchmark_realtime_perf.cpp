#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <fstream>

struct CircuitParams {
    double Vt = 0.026, Is = 7.049e-15, Bf = 493.2, Br = 2.886;
    double IsD = 21.0e-9, Rd = 1.0, Rin = 10000.0;
    double Rk = 10.0, Rp = 1000.0, C = 100.0e-9, alpha = 0.5;
    bool cap_pos_up = true;
};

struct IterStats {
    uint64_t calls = 0;
    uint64_t total_iters = 0;
    int max_iter = 0;
    std::vector<int> hist = std::vector<int>(51, 0);

    void record(int it) {
        calls++;
        total_iters += it;
        if (it > max_iter) max_iter = it;
        if (it >= 0 && it <= 50) hist[it]++;
    }
    double mean() const { return calls ? double(total_iters) / calls : 0.0; }
    int p99() const {
        uint64_t target = uint64_t(0.99 * calls), acc = 0;
        for (int i = 0; i <= 50; ++i) {
            acc += hist[i];
            if (acc >= target) return i;
        }
        return max_iter;
    }
};

inline bool solve4x4(double A[4][4], const double b[4], double x[4]) {
    double M[4][5];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) M[i][j] = A[i][j];
        M[i][4] = b[i];
    }
    for (int i = 0; i < 4; ++i) {
        int max_r = i;
        double max_val = std::abs(M[i][i]);
        for (int k = i + 1; k < 4; ++k) {
            double v = std::abs(M[k][i]);
            if (v > max_val) { max_val = v; max_r = k; }
        }
        if (max_val < 1.0e-15) return false;
        if (max_r != i)
            for (int j = i; j <= 4; ++j) std::swap(M[i][j], M[max_r][j]);
        for (int k = i + 1; k < 4; ++k) {
            double factor = M[k][i] / M[i][i];
            for (int j = i; j <= 4; ++j) M[k][j] -= factor * M[i][j];
        }
    }
    for (int i = 3; i >= 0; --i) {
        double sum = M[i][4];
        for (int j = i + 1; j < 4; ++j) sum -= M[i][j] * x[j];
        x[i] = sum / M[i][i];
    }
    return true;
}

inline void solve_ebers_moll(const double X_prev[4], double vin, double dt,
                             const CircuitParams& p, double X_out[4], IterStats& stats) {
    const double Rup = p.alpha * 50.0e3 + 1.0e3;
    const double Rlow = (1.0 - p.alpha) * 50.0e3 + 4.7e3;
    const double Rs = p.Rin + p.Rk + p.Rd;

    for (int i = 0; i < 4; ++i) X_out[i] = X_prev[i];
    int it = 0;

    for (it = 1; it <= 50; ++it) {
        const double Vup = X_out[0], Vbe = X_out[1], Vbc = X_out[2], Vd = X_out[3];
        const double evbe = std::exp(std::clamp(Vbe / p.Vt, -100.0, 80.0));
        const double evbc = std::exp(std::clamp(Vbc / p.Vt, -100.0, 80.0));
        const double evd  = std::exp(std::clamp(Vd  / p.Vt, -100.0, 80.0));

        const double devbe = evbe / p.Vt, devbc = evbc / p.Vt, devd = evd / p.Vt;
        const double ic = p.Is * (evbe - evbc) - (p.Is / p.Br) * (evbc - 1.0);
        const double ib = (p.Is / p.Bf) * (evbe - 1.0) + (p.Is / p.Br) * (evbc - 1.0);
        const double iD = p.IsD * (evd - 1.0);

        const double dic_dvbe = p.Is * devbe;
        const double dic_dvbc = -p.Is * devbc - (p.Is / p.Br) * devbc;
        const double dib_dvbe = (p.Is / p.Bf) * devbe;
        const double dib_dvbc = (p.Is / p.Br) * devbc;
        const double diD_dvd  = p.IsD * devd;

        const double f1 = Vbc - p.Rp * ic + Vup;
        double f2, df2_dvup, df2_dvbe, df2_dvbc;
        if (p.C > 0.0) {
            if (p.cap_pos_up) {
                f2 = p.C * (Vup - X_prev[0]) / dt - Vbe / Rlow - ib + Vup / Rup;
                df2_dvup = p.C / dt + 1.0 / Rup;
                df2_dvbe = -1.0 / Rlow - dib_dvbe;
                df2_dvbc = -dib_dvbc;
            } else {
                f2 = p.C * (Vbe - X_prev[1]) / dt + Vbe / Rlow + ib - Vup / Rup;
                df2_dvup = -1.0 / Rup;
                df2_dvbe = p.C / dt + 1.0 / Rlow + dib_dvbe;
                df2_dvbc = dib_dvbc;
            }
        } else {
            f2 = -Vbe / Rlow - ib + Vup / Rup;
            df2_dvup = 1.0 / Rup;
            df2_dvbe = -1.0 / Rlow - dib_dvbe;
            df2_dvbc = -dib_dvbc;
        }

        double f3, df3_dvup, df3_dvbe, df3_dvbc;
        if (p.cap_pos_up) {
            f3 = iD - ic - ib - Vbe / Rlow;
            df3_dvup = 0.0;
            df3_dvbe = -dic_dvbe - dib_dvbe - 1.0 / Rlow;
            df3_dvbc = -dic_dvbc - dib_dvbc;
        } else {
            f3 = iD - ic - Vup / Rup;
            df3_dvup = -1.0 / Rup;
            df3_dvbe = -dic_dvbe;
            df3_dvbc = -dic_dvbc;
        }

        const double f4 = vin - Rs * iD - Vd - Vup - Vbe;
        const double F[4] = { f1, f2, f3, f4 };
        double J[4][4] = {
            { 1.0,      -p.Rp * dic_dvbe, 1.0 - p.Rp * dic_dvbc, 0.0 },
            { df2_dvup, df2_dvbe,         df2_dvbc,              0.0 },
            { df3_dvup, df3_dvbe,         df3_dvbc,              diD_dvd },
            { -1.0,     -1.0,             0.0,                   -Rs * diD_dvd - 1.0 }
        };

        double dX[4];
        if (!solve4x4(J, F, dX))
            for (int i = 0; i < 4; ++i) dX[i] = F[i] * 0.01;

        double max_err = 0.0;
        for (int i = 0; i < 4; ++i) {
            double step = std::clamp(dX[i], -1.0, 1.0);
            X_out[i] -= step;
            max_err = std::max(max_err, std::abs(step));
        }
        X_out[1] = std::min(X_out[1], 0.9);
        X_out[2] = std::min(X_out[2], 0.9);
        X_out[3] = std::min(X_out[3], 0.9);
        if (max_err < 1.0e-6) break;
    }
    stats.record(std::min(it, 50));
}

class HalfBandFilter {
    static constexpr int NUM_COEFFS = 10;
    double c[NUM_COEFFS], hist_up[20], hist_dn[41];
public:
    HalfBandFilter() {
        reset();
        const double pi = 3.14159265358979323846;
        double raw[NUM_COEFFS], sum = 0.0;
        for (int i = 0; i < NUM_COEFFS; ++i) {
            int k = 2 * i + 1, n = 20 - k;
            double theta = 2.0 * pi * n / 40.0;
            double w = 0.35875 - 0.48829 * std::cos(theta) + 0.14128 * std::cos(2.0 * theta) - 0.01168 * std::cos(3.0 * theta);
            raw[i] = (std::sin(0.5 * pi * k) / (pi * k)) * w;
            sum += raw[i];
        }
        for (int i = 0; i < NUM_COEFFS; ++i) c[i] = raw[i] * (0.25 / sum);
    }
    void reset() {
        for (int i = 0; i < 20; ++i) hist_up[i] = 0.0;
        for (int i = 0; i < 41; ++i) hist_dn[i] = 0.0;
    }
    inline void upsample(double in, double& out0, double& out1) {
        for (int j = 19; j > 0; --j) hist_up[j] = hist_up[j - 1];
        hist_up[0] = in;
        out0 = hist_up[10];
        double acc = 0.0;
        for (int i = 0; i < NUM_COEFFS; ++i) acc += c[i] * (hist_up[9 - i] + hist_up[10 + i]);
        out1 = 2.0 * acc;
    }
    inline double downsample(double in0, double in1) {
        for (int j = 40; j >= 2; --j) hist_dn[j] = hist_dn[j - 2];
        hist_dn[1] = in0; hist_dn[0] = in1;
        double acc = 0.0;
        for (int i = 0; i < NUM_COEFFS; ++i) acc += c[i] * (hist_dn[21 - (2 * i + 1)] + hist_dn[21 + (2 * i + 1)]);
        return 0.5 * hist_dn[21] + acc;
    }
};

class RubberZenerProcessor {
public:
    CircuitParams params;
    int ovs_factor;
    double X_up[4] = {0,0,0,0}, X_dn[4] = {0,0,0,0};
    HalfBandFilter hb1, hb2, hb3;
    IterStats stats;

    RubberZenerProcessor(CircuitParams p, int ovs) : params(p), ovs_factor(ovs) {}

    inline double process_core(double vin, double dt) {
        const double Rup = params.alpha * 50.0e3 + 1.0e3;
        const double Rlow = (1.0 - params.alpha) * 50.0e3 + 4.7e3;
        double X_new[4];
        if (vin >= 0.0) {
            solve_ebers_moll(X_up, vin, dt, params, X_new, stats);
            double iD = params.IsD * (std::exp(std::clamp(X_new[3] / params.Vt, -100.0, 80.0)) - 1.0);
            for (int i = 0; i < 4; ++i) X_up[i] = X_new[i];
            if (params.C > 0.0) X_dn[params.cap_pos_up ? 0 : 1] *= std::exp(-dt / ((params.cap_pos_up ? Rup : Rlow) * params.C));
            X_dn[2] = X_dn[3] = 0.0;
            if (params.cap_pos_up) X_dn[1] = 0.0; else X_dn[0] = 0.0;
            return vin - params.Rin * iD;
        } else {
            solve_ebers_moll(X_dn, -vin, dt, params, X_new, stats);
            double iD = params.IsD * (std::exp(std::clamp(X_new[3] / params.Vt, -100.0, 80.0)) - 1.0);
            for (int i = 0; i < 4; ++i) X_dn[i] = X_new[i];
            if (params.C > 0.0) X_up[params.cap_pos_up ? 0 : 1] *= std::exp(-dt / ((params.cap_pos_up ? Rup : Rlow) * params.C));
            X_up[2] = X_up[3] = 0.0;
            if (params.cap_pos_up) X_up[1] = 0.0; else X_up[0] = 0.0;
            return vin + params.Rin * iD;
        }
    }

    void process_block(const double* in, double* out, int N, double Fs) {
        const double dt = 1.0 / (Fs * ovs_factor);
        if (ovs_factor == 1) {
            for (int n = 0; n < N; ++n) out[n] = process_core(in[n], dt);
        } else if (ovs_factor == 2) {
            for (int n = 0; n < N; ++n) {
                double s0, s1; hb1.upsample(in[n], s0, s1);
                out[n] = hb1.downsample(process_core(s0, dt), process_core(s1, dt));
            }
        } else if (ovs_factor == 4) {
            for (int n = 0; n < N; ++n) {
                double s0, s1, s00, s01, s10, s11;
                hb1.upsample(in[n], s0, s1);
                hb2.upsample(s0, s00, s01); hb2.upsample(s1, s10, s11);
                out[n] = hb1.downsample(hb2.downsample(process_core(s00, dt), process_core(s01, dt)),
                                        hb2.downsample(process_core(s10, dt), process_core(s11, dt)));
            }
        } else if (ovs_factor == 8) {
            for (int n = 0; n < N; ++n) {
                double a0, a1, b0, b1, b2, b3, c[8], y[8];
                hb1.upsample(in[n], a0, a1);
                hb2.upsample(a0, b0, b1); hb2.upsample(a1, b2, b3);
                hb3.upsample(b0, c[0], c[1]); hb3.upsample(b1, c[2], c[3]);
                hb3.upsample(b2, c[4], c[5]); hb3.upsample(b3, c[6], c[7]);
                for (int k = 0; k < 8; ++k) y[k] = process_core(c[k], dt);
                out[n] = hb1.downsample(hb2.downsample(hb3.downsample(y[0], y[1]), hb3.downsample(y[2], y[3])),
                                        hb2.downsample(hb3.downsample(y[4], y[5]), hb3.downsample(y[6], y[7])));
            }
        }
    }
};

void run_benchmark(const std::string& label, bool extreme_stress) {
    const double Fs = 48000.0;
    const int BLOCK_SIZE = 128;
    const int NUM_BLOCKS = 10000;
    const double deadline_us = (BLOCK_SIZE / Fs) * 1.0e6; // 2666.67 us
    const double pi = 3.14159265358979323846;

    std::cout << "\n=== " << label << " (Fs=48kHz, B=128, Deadline=" << std::fixed << std::setprecision(1) << deadline_us << " us) ===\n";
    std::cout << "OVS | Latency | Time/Samp | Mean Block | Worst Block | CPU Load (Mean / Max) | Rel.CPU | Newton Iters (mean / P99 / max)\n";

    double base_sample_us = 0.0;
    for (int ovs : {1, 2, 4, 8}) {
        CircuitParams p;
        if (extreme_stress) {
            p.Rin = 100.0; p.Rk = 0.0; p.Rp = 15000.0; p.C = 220.0e-9;
        }
        RubberZenerProcessor proc(p, ovs);
        std::vector<double> in(BLOCK_SIZE), out(BLOCK_SIZE), block_us(NUM_BLOCKS);

        for (int b = 0; b < NUM_BLOCKS; ++b) {
            if (extreme_stress) {
                proc.params.alpha = (b % 2 == 0) ? 0.0 : 1.0;
                proc.params.cap_pos_up = (b % 3 != 0);
            }
            for (int n = 0; n < BLOCK_SIZE; ++n) {
                double t = (b * BLOCK_SIZE + n) / Fs;
                double s = std::sin(2.0 * pi * 2500.0 * t);
                in[n] = extreme_stress ? (15.0 * (s >= 0.0 ? 1.0 : -1.0)) : (10.0 * s);
            }
            auto t0 = std::chrono::steady_clock::now();
            proc.process_block(in.data(), out.data(), BLOCK_SIZE, Fs);
            auto t1 = std::chrono::steady_clock::now();
            block_us[b] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }

        if (extreme_stress && ovs == 2) {
            std::ofstream fh("nr_iter_hist_2x.csv");
            fh << "iters,count\n";
            for (int i = 0; i <= 50; ++i) fh << i << "," << proc.stats.hist[i] << "\n";

            std::ofstream ft("block_times_2x.csv");
            ft << "block_us\n";
            for (double us : block_us) ft << us << "\n";
        }

        double mean_blk = std::accumulate(block_us.begin(), block_us.end(), 0.0) / NUM_BLOCKS;
        double max_blk = *std::max_element(block_us.begin(), block_us.end());
        double per_samp = mean_blk / BLOCK_SIZE;
        if (ovs == 1) base_sample_us = per_samp;
        int lat_samp = (ovs == 1) ? 0 : (ovs == 2 ? 20 : (ovs == 4 ? 30 : 35));

        std::cout << std::setw(2) << ovs << "x  | "
                  << std::setw(4) << lat_samp << " sp | "
                  << std::setw(6) << std::setprecision(3) << per_samp << " us | "
                  << std::setw(7) << std::setprecision(1) << mean_blk << " us | "
                  << std::setw(8) << std::setprecision(1) << max_blk << " us | "
                  << std::setw(5) << std::setprecision(2) << (100.0 * mean_blk / deadline_us) << "% / "
                  << std::setw(5) << (100.0 * max_blk / deadline_us) << "%      | "
                  << std::setw(5) << std::setprecision(2) << (per_samp / base_sample_us) << "x  | "
                  << std::setprecision(2) << proc.stats.mean() << " / " << proc.stats.p99() << " / " << proc.stats.max_iter << "\n";
    }
}

int main() {
    run_benchmark("NOMINAL SINE (10 Vpk, 2.5 kHz)", false);
    run_benchmark("WORST-CASE STRESS (+/-15 V Square, Rs=100, Rp=15k, C=220nF, Block Modulation)", true);
    return 0;
}
