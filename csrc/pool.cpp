#include "pool.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#if defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

namespace turbosk {
namespace {

inline void relax() {
#if defined(__SSE2__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
  __asm__ __volatile__("yield");
#endif
}

struct Machine {
  int cores;
  std::size_t cache;  // bytes of all last-level caches together
};

// Intel and AMD describe cores and caches in the same form.
Machine find_machine() {
  const int threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  Machine found{threads, std::size_t{32} << 20};
#if defined(_M_X64) || defined(__x86_64__)
  const auto ask = [](unsigned leaf, unsigned part, unsigned* r) {
#ifdef _MSC_VER
    __cpuidex(reinterpret_cast<int*>(r), static_cast<int>(leaf), static_cast<int>(part));
#else
    __cpuid_count(leaf, part, r[0], r[1], r[2], r[3]);
#endif
  };
  unsigned r[4];
  ask(0, 0, r);
  const bool amd = r[2] == 0x444D4163 || r[2] == 0x656E6975;  // "cAMD", "uine" of Hygon
  const unsigned top = r[0];
  if (top >= 0xB) {
    ask(0xB, 0, r);
    const int beside = static_cast<int>(r[1] & 0xFFFF);
    if ((r[2] >> 8 & 0xFF) == 1 && beside > 1) found.cores = std::max(1, threads / beside);
  }
  ask(0x80000000u, 0, r);
  const unsigned leaf = amd ? 0x8000001Du : 4u;
  if (amd ? r[0] >= leaf : top >= leaf) {
    std::size_t most = 0;
    for (unsigned part = 0; part < 16; ++part) {
      ask(leaf, part, r);
      if ((r[0] & 31) == 0) break;
      const std::size_t line = (r[1] & 4095) + 1, parts = (r[1] >> 12 & 1023) + 1, ways = (r[1] >> 22) + 1;
      const std::size_t size = line * parts * ways * (std::size_t{r[2]} + 1), users = (r[0] >> 14 & 4095) + 1;
      most = std::max(most, size * std::max<std::size_t>(1, static_cast<std::size_t>(threads) / users));
    }
    if (most >= std::size_t{1} << 20) found.cache = most;
  }
#endif
  return found;
}

const Machine& machine() {
  static const Machine known = find_machine();
  return known;
}

constexpr int kMostThreads = 256, kPieces = 8;

// The rows of one thread, taken from the front by itself and by others.
struct alignas(64) Lane {
  std::atomic<i64> next{0};
  i64 end = 0;
};

thread_local bool t_inside = false;
thread_local int t_slot = 0;

class Pool {
 public:
  bool run(i64 count, i64 grain, int threads, const std::function<bool(i64, i64)>& part) {
    try {
      for (; made_ < threads - 1; ++made_) std::thread([this, k = made_ + 1] { worker(k); }).detach();
    } catch (const std::exception&) {  // the system has no more threads to give
      threads = made_ + 1;
    }
    part_ = &part;
    threads_ = threads;
    // Pieces small enough that nobody waits long for the last one.
    piece_ = std::max<i64>(1, count / grain / threads / kPieces) * grain;
    for (int k = 0; k < threads; ++k) {
      lanes_[k].next.store(count / grain * k / threads * grain, std::memory_order_relaxed);
      lanes_[k].end = k + 1 == threads ? count : count / grain * (k + 1) / threads * grain;
    }
    fine_.store(true, std::memory_order_relaxed);
    if (++round_ == 0) ++round_;  // 0 stands for no round
    open_.store(round_);
    for (int k = 1; k < threads; ++k) lanes_[k].wake.store(round_);
    wake(0);
    work(0);
    open_.store(0);
    // Nobody enters any more. Those inside are about to finish.
    for (int turn = 0; inside_.load() != 0; ++turn) {
      if (turn < 4000) {
        relax();
      } else {
        const int left = inside_.load();
        if (left) inside_.wait(left);
      }
    }
    return fine_.load();
  }

  std::mutex caller;

 private:
  struct Place : Lane {
    alignas(64) std::atomic<std::uint32_t> wake{0};
  };

  // Each thread wakes two others: the last one starts sooner than in a row.
  void wake(int k) {
    for (int next = 2 * k + 1; next <= 2 * k + 2 && next < threads_; ++next) lanes_[next].wake.notify_one();
  }

  void work(int own) {
    t_inside = true;
    t_slot = own;
    for (int k = 0; k < threads_; ++k) {
      Lane& lane = lanes_[(own + k) % threads_];
      while (fine_.load(std::memory_order_relaxed) && lane.next.load(std::memory_order_relaxed) < lane.end) {
        const i64 lo = lane.next.fetch_add(piece_, std::memory_order_relaxed);
        if (lo >= lane.end) break;
        bool fine = false;
        try {
          fine = (*part_)(lo, std::min(lo + piece_, lane.end));
        } catch (...) {  // no memory: the caller has another way
        }
        if (!fine) fine_.store(false, std::memory_order_relaxed);
      }
    }
    t_inside = false;
    t_slot = 0;
  }

  void worker(int k) {
    std::uint32_t seen = 0;
    for (;;) {
      std::uint32_t now = lanes_[k].wake.load();
      for (int turn = 0; now == seen && turn < 2000; ++turn) {
        relax();
        now = lanes_[k].wake.load(std::memory_order_relaxed);
      }
      if (now == seen) {
        lanes_[k].wake.wait(seen);
        continue;
      }
      seen = now;
      ++inside_;
      if (open_.load() == seen) {  // else it is over already
        wake(k);
        work(k);
      }
      if (--inside_ == 0) inside_.notify_one();
    }
  }

  Place lanes_[kMostThreads];
  const std::function<bool(i64, i64)>* part_ = nullptr;
  i64 piece_ = 1;
  int threads_ = 0, made_ = 0;
  std::uint32_t round_ = 0;
  alignas(64) std::atomic<std::uint32_t> open_{0};
  alignas(64) std::atomic<int> inside_{0};
  alignas(64) std::atomic<bool> fine_{true};
};

// Never destroyed: threads that end while the process unloads can hang.
std::atomic<Pool*> g_pool{nullptr};

Pool& pool() {
  static std::once_flag once;
  std::call_once(once, [] {
    g_pool = new Pool;
#if defined(__unix__) || defined(__APPLE__)
    pthread_atfork(nullptr, nullptr, [] { g_pool = new Pool; });  // a child process has none of the threads
#endif
  });
  return *g_pool;
}

}  // namespace

int cores() { return machine().cores; }

int slot() { return t_slot; }

// From half of the caches on: a thread that moves to another core finds none of
// its rows there, and close to the limit each call would be a matter of luck.
bool past_caches(std::size_t bytes) { return bytes >= machine().cache / 2; }

bool share(i64 count, i64 grain, int threads, const std::function<bool(i64, i64)>& part) {
  threads = static_cast<int>(std::min<i64>({threads, kMostThreads, count / grain}));
  if (threads > 1 && !t_inside) {
    Pool& all = pool();
    const std::unique_lock<std::mutex> one_at_a_time(all.caller, std::try_to_lock);
    if (one_at_a_time.owns_lock()) return all.run(count, grain, threads, part);
  }
  const int before = std::exchange(t_slot, 0);
  const bool fine = part(0, count);
  t_slot = before;
  return fine;
}

}  // namespace turbosk
