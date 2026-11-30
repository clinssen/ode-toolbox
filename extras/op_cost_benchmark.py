#
# op_cost_benchmark.py
#
# This file is part of the NEST ODE toolbox.
#
# Copyright (C) 2017 The NEST Initiative
#
# The NEST ODE toolbox is free software: you can redistribute it
# and/or modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation, either version 2 of
# the License, or (at your option) any later version.
#
# The NEST ODE toolbox is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty
# of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.
#

r"""
Micro-benchmark of the cost of scalar double-precision arithmetic and libm calls, used to motivate ``OP_WEIGHTS`` in ``odetoolbox/expression_optimisation.py``.

This script writes a small C++ program, compiles it with the given compiler and flags, runs it, and reports the cost of each operation relative to an addition.

Two quantities are measured per operation ``f``:

- **latency**: a dependent chain ``x = f(a[i] + 0.0 * x, b[i])``. Under IEEE semantics (no ``-ffast-math``) the compiler cannot remove ``0.0 * x``, so each evaluation of ``f`` has to wait for the previous one.
- **throughput**: independent evaluations ``out[i] = f(a[i], b[i])``, which the out-of-order core can overlap.

In both cases the time of an identity "operation" (``f(u, v) = u``), measured alongside each operation, is subtracted, which removes the loop, load, and ``a[i] + 0.0 * x`` overhead. The core is warmed up for one second before timing, so that frequency scaling does not distort the first measurements. Auto-vectorisation is disabled by default, as the code that evaluates dynamics is scalar. For additions and multiplications the throughput difference is of the order of the loop overhead itself, so the latency figure is the more reliable one for those.

Arguments are drawn from ranges typical for neuron models (e.g. ``exp`` of a negative argument, as in ``exp(-h/tau)``), since libm timings depend on the argument range (e.g. ``sin`` of a large argument takes a slow range-reduction path).

Usage::

    python3 extras/op_cost_benchmark.py [--cxx g++] [--cxxflags "-O2 ..."] [--cpu 0] [--repeats 7]

The output is an ``OP_WEIGHTS`` dictionary (latency-based, normalised to an addition, rounded to two significant digits) that can be pasted into ``odetoolbox/expression_optimisation.py``.
"""

import argparse
import math
import os
import platform
import statistics
import subprocess
import tempfile


# name -> (C++ expression of u and v, range for u, range for v)
# u carries the dependency for the latency measurement; v is an independent second operand
OPS = {
    "identity": ("u", (0.5, 2.), (0.5, 2.)),
    "add": ("u + v", (0.5, 2.), (0.5, 2.)),
    "mul": ("u * v", (0.5, 2.), (0.5, 2.)),
    "div": ("u / v", (0.5, 2.), (0.5, 2.)),
    "sqrt": ("std::sqrt(u)", (0.01, 100.), (0., 0.)),
    "pow": ("std::pow(u, v)", (0.01, 100.), (-3., 3.)),      # non-integer exponent: libm call
    "exp": ("std::exp(u)", (-20., 0.), (0., 0.)),
    "log": ("std::log(u)", (0.01, 100.), (0., 0.)),
    "sin": ("std::sin(u)", (-math.pi, math.pi), (0., 0.)),
    "cos": ("std::cos(u)", (-math.pi, math.pi), (0., 0.)),
    "tan": ("std::tan(u)", (-1.2, 1.2), (0., 0.)),
    "sinh": ("std::sinh(u)", (-5., 5.), (0., 0.)),
    "cosh": ("std::cosh(u)", (-5., 5.), (0., 0.)),
    "tanh": ("std::tanh(u)", (-5., 5.), (0., 0.)),
    "atan": ("std::atan(u)", (-10., 10.), (0., 0.)),
    "erf": ("std::erf(u)", (-3., 3.), (0., 0.)),
}

N = 2048            # array length: 2 * N doubles fit in L1 data cache
INNER_REPS = 500    # passes over the arrays per timing sample

CPP_HEADER = r"""
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

static const std::size_t N = %(N)d;
static const std::size_t REPS = %(INNER_REPS)d;

static double a[N], b[N], out[N];

static void fill(double lo_a, double hi_a, double lo_b, double hi_b) {
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> da(lo_a, hi_a), db(lo_b, hi_b);
  for (std::size_t i = 0; i < N; ++i) { a[i] = da(rng); b[i] = db(rng); }
}

static double now() {
  return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

volatile double sink;
"""

CPP_OP = r"""
__attribute__((noinline)) static double lat_%(name)s() {
  double x = 0.;
  for (std::size_t r = 0; r < REPS; ++r)
    for (std::size_t i = 0; i < N; ++i) { const double u = a[i] + 0. * x; const double v = b[i]; (void) v; x = %(expr)s; }
  return x;
}

__attribute__((noinline)) static void thr_%(name)s() {
  for (std::size_t r = 0; r < REPS; ++r) {
    for (std::size_t i = 0; i < N; ++i) { const double u = a[i]; const double v = b[i]; (void) v; out[i] = %(expr)s; }
    __asm__ volatile("" : : "r"(out) : "memory");   // keep every pass
  }
}
"""

CPP_MAIN_HEAD = r"""
int main(int argc, char** argv) {
  const int repeats = argc > 1 ? std::atoi(argv[1]) : 21;

  // warm-up: let the core reach a steady clock frequency before timing anything
  fill(0.5, 2., 0.5, 2.);
  for (double t0 = now(); now() - t0 < 1e9;) sink = lat_identity();
"""

CPP_MAIN_OP = r"""
  fill(%(lo_a)r, %(hi_a)r, %(lo_b)r, %(hi_b)r);
  for (int k = 0; k < repeats; ++k) {
    // the operation, the identity baseline and the addition reference are timed back to back in every sample, so that
    // their ratio is insensitive to clock frequency changes between samples
    double t[7];
    t[0] = now(); sink = lat_%(name)s();
    t[1] = now(); thr_%(name)s(); sink = out[N / 2];
    t[2] = now(); sink = lat_identity();
    t[3] = now(); thr_identity(); sink = out[N / 2];
    t[4] = now(); sink = lat_add();
    t[5] = now(); thr_add(); sink = out[N / 2];
    t[6] = now();
    std::printf("%(name)s");
    for (int j = 0; j < 6; ++j) std::printf(" %%.6f", (t[j + 1] - t[j]) / (N * REPS));
    std::printf("\n");
  }
"""

CPP_MAIN_TAIL = r"""
  return 0;
}
"""


def generate_source() -> str:
    src = CPP_HEADER % {"N": N, "INNER_REPS": INNER_REPS}
    for name, (expr, _, _) in OPS.items():
        src += CPP_OP % {"name": name, "expr": expr}
    src += CPP_MAIN_HEAD
    for name, (_, (lo_a, hi_a), (lo_b, hi_b)) in OPS.items():
        if name == "identity":
            continue
        src += CPP_MAIN_OP % {"name": name, "lo_a": lo_a, "hi_a": hi_a, "lo_b": lo_b, "hi_b": hi_b}
    src += CPP_MAIN_TAIL
    return src


def round_sig(x: float, sig: int = 2) -> float:
    if x <= 0.:
        return 0.
    return round(x, sig - 1 - int(math.floor(math.log10(x))))


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def libc_version() -> str:
    name, version = platform.libc_ver()
    return f"{name} {version}".strip() or "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"), help="C++ compiler (default: $CXX or g++)")
    parser.add_argument("--cxxflags", default="-O2 -fno-tree-vectorize -fno-tree-slp-vectorize",
                        help="compiler flags (default: %(default)s)")
    parser.add_argument("--cpu", type=int, default=0,
                        help="pin the benchmark to this CPU core, e.g. to select a performance core on hybrid CPUs; -1 to disable (default: %(default)s)")
    parser.add_argument("--repeats", type=int, default=21, help="timing samples per operation; the median is reported (default: %(default)s)")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmpdir:
        src_fn = os.path.join(tmpdir, "op_cost_benchmark.cpp")
        exe_fn = os.path.join(tmpdir, "op_cost_benchmark")
        with open(src_fn, "w") as f:
            f.write(generate_source())
        subprocess.run([args.cxx, *args.cxxflags.split(), "-o", exe_fn, src_fn, "-lm"], check=True)
        compiler_version = subprocess.run([args.cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]

        preexec = None
        if args.cpu >= 0 and hasattr(os, "sched_setaffinity"):
            def preexec():
                os.sched_setaffinity(0, {args.cpu})

        result = subprocess.run([exe_fn, str(args.repeats)], capture_output=True, text=True, check=True, preexec_fn=preexec)

    samples = {}     # name -> list of (op lat, op thr, identity lat, identity thr, add lat, add thr) [ns per evaluation]
    for line in result.stdout.splitlines():
        name, *t = line.split()
        samples.setdefault(name, []).append([float(x) for x in t])

    # per sample: subtract the identity baseline, and divide by the (baseline-subtracted) addition; report medians
    cost = {}     # name -> (latency [ns], latency rel. to add, throughput [ns], throughput rel. to add)
    for name, rows in samples.items():
        lat = [r[0] - r[2] for r in rows]
        thr = [r[1] - r[3] for r in rows]
        rel_lat = [(r[0] - r[2]) / (r[4] - r[2]) for r in rows]
        rel_thr = [(r[1] - r[3]) / (r[5] - r[3]) for r in rows]
        cost[name] = tuple(max(0., statistics.median(x)) for x in (lat, rel_lat, thr, rel_thr))
    base_lat = statistics.median(r[2] for rows in samples.values() for r in rows)
    base_thr = statistics.median(r[3] for rows in samples.values() for r in rows)

    print(f"CPU:      {cpu_name()}" + (f" (pinned to core {args.cpu})" if args.cpu >= 0 else ""))
    print(f"libc:     {libc_version()}")
    print(f"compiler: {compiler_version}")
    print(f"flags:    {args.cxxflags}")
    print(f"harness overhead per evaluation (subtracted, median): latency {base_lat:.3f} ns, throughput {base_thr:.3f} ns")
    print()
    print(f"{'op':<8}{'latency [ns]':>14}{'rel. to add':>13}{'throughput [ns]':>17}{'rel. to add':>13}")
    for name, (lat, rel_lat, thr, rel_thr) in cost.items():
        print(f"{name:<8}{lat:>14.3f}{rel_lat:>13.1f}{thr:>17.3f}{rel_thr:>13.1f}")

    print()
    print("# latency-based weights, normalised to an addition")
    print("OP_WEIGHTS = {")
    for name, (_, rel_lat, _, _) in cost.items():
        print(f"    \"{name}\": {round_sig(rel_lat)},")
    print("}")


if __name__ == "__main__":
    main()
