// Writes a long result from front to back.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define TURBOSK_STREAM 1
#endif

namespace turbosk {

// With `stream`, whole cache lines go past the caches. An ordinary write reads
// each line from memory first, which costs a third to a half of the bandwidth
// where the result is larger than the caches.
template <class T>
class Out {
  static constexpr std::size_t kLine = 64;

 public:
  Out() = default;
  Out(T* to, std::size_t most, bool stream) { open(to, most, stream); }

  // `most` is the largest number of items taken at once. `room` has as many
  // bytes as `size` says, from the start of a cache line on.
  static constexpr std::size_t size(std::size_t most) { return (most * sizeof(T) + 3 * kLine - 1) / kLine * kLine; }
  void open(T* to, std::size_t most, bool stream, char* room = nullptr) {
    to_ = reinterpret_cast<char*>(to);
#ifdef TURBOSK_STREAM
    if (!stream) return;
    held_ = reinterpret_cast<std::uintptr_t>(to) % kLine;
    skip_ = held_;
    to_ -= held_;
    if (!room) {
      memory_ = std::make_unique_for_overwrite<char[]>(size(most) + kLine);
      room = memory_.get() + (kLine - reinterpret_cast<std::uintptr_t>(memory_.get()) % kLine) % kLine;
    }
    buffer_ = room;
#else
    static_cast<void>(most);
    static_cast<void>(stream);
    static_cast<void>(room);
#endif
  }

  // Room for the next items; `give` says how many were written there.
  T* take() { return reinterpret_cast<T*>(buffer_ ? buffer_ + held_ : to_); }

  void give(std::size_t items) {
    const std::size_t bytes = items * sizeof(T);
    if (!buffer_) {
      to_ += bytes;
      return;
    }
#ifdef TURBOSK_STREAM
    held_ += bytes;
    std::size_t at = 0;
    if (skip_ && held_ >= kLine) {
      std::memcpy(to_ + skip_, buffer_ + skip_, kLine - skip_);
      skip_ = 0;
      at = kLine;
    }
    for (; at + kLine <= held_; at += kLine) {
      for (std::size_t k = 0; k < kLine; k += 16)
        _mm_stream_si128(reinterpret_cast<__m128i*>(to_ + at + k),
                         _mm_load_si128(reinterpret_cast<const __m128i*>(buffer_ + at + k)));
    }
    to_ += at;
    held_ -= at;
    std::memmove(buffer_, buffer_ + at, held_);
#endif
  }

  void close() {
    if (!buffer_) return;
    if (held_ > skip_) std::memcpy(to_ + skip_, buffer_ + skip_, held_ - skip_);
#ifdef TURBOSK_STREAM
    _mm_sfence();
#endif
  }

 private:
  char *to_ = nullptr, *buffer_ = nullptr;
  std::size_t held_ = 0, skip_ = 0;
  std::unique_ptr<char[]> memory_;
};

}  // namespace turbosk
