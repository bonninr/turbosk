// Columns of data frames: text as codes, results by code, tables side by side.
#include "common.h"

#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace turbosk {
namespace {

// ---- Text -------------------------------------------------------------------

struct Text {
  const char* data;
  i64 bytes;
  int kind;  // the size of a character, or one of the two below
};
constexpr int kNone = 0, kMissing = -1;  // None and NaN, which are values too

bool operator==(const Text& a, const Text& b) {
  if (a.kind != b.kind || a.bytes != b.bytes) return false;
  return a.bytes == 0 || std::memcmp(a.data, b.data, static_cast<std::size_t>(a.bytes)) == 0;
}

u64 hash(const Text& t) {
  u64 h = 0x9E3779B97F4A7C15ull, sum = static_cast<u64>(t.bytes) * 8 + static_cast<u64>(t.kind + 1);
  for (i64 k = 0; k < t.bytes; k += 8) {
    u64 w = 0;
    std::memcpy(&w, t.data + k, static_cast<std::size_t>(std::min<i64>(8, t.bytes - k)));
    sum += (w ^ (w >> 29)) * h;
    h += 0x3C79AC492BA7B654ull;  // stays odd
  }
  sum ^= sum >> 32;
  return sum * 0xD6E8FEB86659FD93ull;
}

// Numbers for different texts, in the order in which they turn up.
class Numbers {
 public:
  struct Entry {
    Text text;
    u64 hash;
    i64 row;  // where it was seen
  };
  i32 of(const Text& t, i64 row) { return of({t, hash(t), row}); }
  i32 of(const Entry& e) {
    const u64 mask = slots_.size() - 1;
    u64 at = (e.hash >> 20) & mask;
    while (const i32 k = slots_[at]) {
      const Entry& known = all[static_cast<std::size_t>(k - 1)];
      if (known.hash == e.hash && known.text == e.text) return k - 1;
      at = (at + 1) & mask;
    }
    all.push_back(e);
    const i32 number = static_cast<i32>(all.size());
    slots_[at] = number;
    if (2 * all.size() > slots_.size()) grow();
    return number - 1;
  }
  std::vector<Entry> all;

 private:
  void grow() {
    std::vector<i32> wider(4 * slots_.size());
    const u64 mask = wider.size() - 1;
    for (std::size_t k = 0; k < all.size(); ++k) {
      u64 at = (all[k].hash >> 20) & mask;
      while (wider[at]) at = (at + 1) & mask;
      wider[at] = static_cast<i32>(k + 1);
    }
    slots_.swap(wider);
  }
  std::vector<i32> slots_ = std::vector<i32>(256);
};

// Strings of Python, None and NaN. The threads only look at them: the one that
// called holds the GIL all the time, so that they stay as they are.
class Objects {
 public:
  explicit Objects(const py::array& x) : at_(static_cast<const char*>(x.data())), step_(x.strides(0)), n_(x.shape(0)) {
    require(x.ndim() == 1 && x.dtype().kind() == 'O' && (x.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_));
  }

  class Reader {
   public:
    explicit Reader(const Objects& x) : x_(x), seen_(kSeen) {}
    // The number of the item in row i, or -1 for what is no text.
    i32 number(i64 i, Numbers& numbers) {
#if defined(__SSE2__) || defined(_M_X64)
      if (i + kAhead < x_.n_) _mm_prefetch(reinterpret_cast<const char*>(x_.item(i + kAhead)), _MM_HINT_T0);
#endif
      PyObject* const item = x_.item(i);
      // The same object again: most columns have few.
      Seen& seen = seen_[(reinterpret_cast<std::uintptr_t>(item) * 0x9E3779B97F4A7C15ull) >> 53];
      if (seen.item == item) return seen.number;
      Text t;
      if (!read(item, t)) return -1;
      seen = {item, numbers.of(t, i)};
      return seen.number;
    }

   private:
    struct Seen {
      const PyObject* item = nullptr;
      i32 number = 0;
    };
    static constexpr std::size_t kSeen = 1 << 11;
    static constexpr i64 kAhead = 12;
    static bool read(PyObject* item, Text& t) {
      if (item == nullptr || item == Py_None) {
        if (item == nullptr) return false;
        t = {nullptr, 0, kNone};
      } else if (PyUnicode_CheckExact(item)) {
        const int kind = static_cast<int>(PyUnicode_KIND(item));
        t = {static_cast<const char*>(PyUnicode_DATA(item)), static_cast<i64>(PyUnicode_GET_LENGTH(item)) * kind, kind};
      } else if (PyFloat_CheckExact(item)) {
        const double v = PyFloat_AS_DOUBLE(item);
        if (v == v) return false;
        t = {nullptr, 0, kMissing};
      } else {
        return false;
      }
      return true;
    }
    const Objects& x_;
    std::vector<Seen> seen_;
  };

 private:
  PyObject* item(i64 i) const { return *reinterpret_cast<PyObject* const*>(at_ + i * step_); }
  const char* at_;
  i64 step_, n_;
};

// Text in the form of Arrow: all bytes in a row, with where each one starts.
template <class Offset>
class Strings {
 public:
  Strings(std::uintptr_t valid, std::uintptr_t offsets, std::uintptr_t data, i64 first)
      : valid_(reinterpret_cast<const u8*>(valid)), offsets_(reinterpret_cast<const Offset*>(offsets)), data_(reinterpret_cast<const char*>(data)), first_(first) {}

  class Reader {
   public:
    explicit Reader(const Strings& x) : x_(x) {}
    i32 number(i64 i, Numbers& numbers) {
      const i64 k = x_.first_ + i;
      if (x_.valid_ && !(x_.valid_[k >> 3] >> (k & 7) & 1)) return numbers.of({nullptr, 0, kMissing}, i);
      const i64 lo = static_cast<i64>(x_.offsets_[k]), hi = static_cast<i64>(x_.offsets_[k + 1]);
      return numbers.of({x_.data_ + lo, hi - lo, 1}, i);
    }

   private:
    const Strings& x_;
  };

 private:
  const u8* valid_;
  const Offset* offsets_;
  const char* data_;
  i64 first_;
};

// A number for each row and, for each number, a row where it occurs. False for
// what is no text and for more than `most` different ones.
template <class Code, class Source>
bool number_rows(const Source& x, i64 n, i64 most, Code* codes, std::vector<i64>& rows, int threads) {
  constexpr i64 kChunk = 1 << 12;
  const i64 chunks = (n + kChunk - 1) / kChunk;
  struct Part {
    Numbers numbers;
    std::unique_ptr<typename Source::Reader> reader;
    std::vector<Code> whole;  // their numbers among all
    bool alike = true;
  };
  std::vector<std::unique_ptr<Part>> parts(static_cast<std::size_t>(std::max(1, threads)));
  std::vector<int> owner(static_cast<std::size_t>(chunks));
  if (!share(chunks, 1, threads, [&](i64 lo, i64 hi) {
        auto& mine = parts[static_cast<std::size_t>(slot())];
        if (!mine) {
          mine = std::make_unique<Part>();
          mine->reader = std::make_unique<typename Source::Reader>(x);
        }
        for (i64 c = lo; c < hi; ++c) {
          owner[static_cast<std::size_t>(c)] = slot();
          for (i64 i = c * kChunk; i < std::min(n, (c + 1) * kChunk); ++i) {
            const i32 number = mine->reader->number(i, mine->numbers);
            if (number < 0 || number >= most) return false;
            codes[i] = static_cast<Code>(number);
          }
        }
        return true;
      }))
    return false;
  Numbers all;
  bool alike = true;
  for (auto& part : parts) {
    if (!part) continue;
    for (const Numbers::Entry& e : part->numbers.all) {
      const i32 number = all.of(e);
      if (number >= most) return false;
      part->alike &= number == static_cast<i32>(part->whole.size());
      part->whole.push_back(static_cast<Code>(number));
    }
    alike &= part->alike;
  }
  for (const Numbers::Entry& e : all.all) rows.push_back(e.row);
  return alike || share(chunks, 1, threads, [&](i64 lo, i64 hi) {
    for (i64 c = lo; c < hi; ++c) {
      const Part& part = *parts[static_cast<std::size_t>(owner[static_cast<std::size_t>(c)])];
      if (part.alike) continue;
      const Code* const whole = part.whole.data();
      for (i64 i = c * kChunk; i < std::min(n, (c + 1) * kChunk); ++i) codes[i] = whole[codes[i]];
    }
    return true;
  });
}

template <class Source>
py::object numbered(const Source& x, i64 n, i64 most, bool free, int threads) {
  std::vector<i64> rows;
  py::object found = py::none();
  const auto attempt = [&](auto type, i64 limit) {
    using Code = decltype(type);
    py::array_t<Code> codes(static_cast<py::ssize_t>(n));
    Code* const to = codes.mutable_data();
    bool fine;
    rows.clear();
    if (free) {
      py::gil_scoped_release unlocked;
      fine = number_rows(x, n, limit, to, rows, threads);
    } else {
      fine = number_rows(x, n, limit, to, rows, threads);
    }
    if (fine) found = py::make_tuple(codes, py::array_t<i64>(static_cast<py::ssize_t>(rows.size()), rows.data()));
    return fine;
  };
  if (!attempt(u8{}, std::min<i64>(most, 255)) && most > 255) attempt(i32{}, most);
  return found;
}

py::object number_objects(const py::array& x, i64 most, int threads) {
  return numbered(Objects(x), x.shape(0), most, false, threads);
}

// The addresses of the buffers of an Arrow array, which the caller keeps.
py::object number_strings(std::uintptr_t valid, std::uintptr_t offsets, std::uintptr_t data, i64 first, i64 n, bool wide, i64 most, int threads) {
  require(offsets != 0 && first >= 0 && n >= 0);
  if (wide) return numbered(Strings<i64>(valid, offsets, data, first), n, most, true, threads);
  return numbered(Strings<i32>(valid, offsets, data, first), n, most, true, threads);
}

// ---- Results by code --------------------------------------------------------

// f(a value with the size of the items)
template <class F>
auto by_size(const py::array& x, F&& f) {
  switch (x.itemsize()) {
    case 8: return f(u64{});
    case 4: return f(u32{});
    case 1: return f(u8{});
    default: throw py::value_error("turbosk: unexpected array");
  }
}

struct Codes {  // of a column, in one or four bytes
  const u8* narrow = nullptr;
  const i32* wide = nullptr;
  explicit Codes(const py::array& a) {
    if (holds<u8>(a)) narrow = solid<u8>(a, 1);
    else wide = solid<i32>(a, 1);
  }
  template <class F>
  void look(F&& f) const {
    if (narrow) f(narrow);
    else f(wide);
  }
  i64 most(i64 n) const {
    i64 last = 0;
    look([&](const auto* c) {
      for (i64 i = 0; i < n; ++i) last = std::max<i64>(last, c[i]);
    });
    return last;
  }
};

// A result from a small one with a row per code: the columns of `small` from
// begin[j] to begin[j + 1] belong to codes[j].
bool spread(const std::vector<py::array>& codes, const py::array& small, const std::vector<i64>& begin, const py::array& out, int threads) {
  by_size(small, [&](auto type) {
    using T = decltype(type);
    require(small.ndim() == 2 && (small.flags() & py::array::c_style) && out.ndim() == 2 && out.writeable() && !codes.empty());
    require(small.dtype().equal(out.dtype()) && begin.size() == codes.size() + 1 && begin.front() == 0 && begin.back() == out.shape(1));
    const T* const table = static_cast<const T*>(small.data());
    const i64 count = small.shape(0), width = small.shape(1), n = out.shape(0), m = static_cast<i64>(codes.size());
    require(width == out.shape(1));
    std::vector<Codes> from;
    for (const py::array& c : codes) {
      from.emplace_back(c);
      require(c.shape(0) == n);
    }
    for (std::size_t j = 0; j < codes.size(); ++j) require(begin[j] <= begin[j + 1]);
    const bool by_rows = (out.flags() & py::array::c_style) != 0;
    require(by_rows || (out.flags() & py::array::f_style));
    T* const to = static_cast<T*>(const_cast<py::array&>(out).mutable_data());
    py::gil_scoped_release free;
    const bool known = share(m, 1, threads, [&](i64 lo, i64 hi) {
      for (i64 j = lo; j < hi; ++j)
        if (from[static_cast<std::size_t>(j)].most(n) >= count) return false;
      return true;
    });
    require(known || n == 0);
    const bool stream = past_caches(static_cast<std::size_t>(n * width) * sizeof(T));
    if (!by_rows) {
      share(n * width, kTile, threads, [&](i64 lo, i64 hi) {
        Out<T> writer(to + lo, 512, stream);
        std::vector<T> own(static_cast<std::size_t>(count));
        i64 last = -1, input = 0;
        down(lo, hi, n, 512, [&](i64 c, i64 i, i64 size, i64) {
          if (std::exchange(last, c) != c) {
            while (begin[static_cast<std::size_t>(input + 1)] <= c) ++input;
            for (i64 k = 0; k < count; ++k) own[static_cast<std::size_t>(k)] = table[k * width + c];
          }
          T* const place = writer.take();
          const T* const values = own.data();
          from[static_cast<std::size_t>(input)].look([&](const auto* code) {
            for (i64 k = 0; k < size; ++k) place[k] = values[code[i + k]];
          });
          writer.give(static_cast<std::size_t>(size));
          return true;
        });
        writer.close();
        return true;
      });
      return;
    }
    // At most one item that is not zero for each code of each column: these are
    // few among many zeros.
    struct One {
      i32 at;
      T value;
    };
    std::vector<One> ones(static_cast<std::size_t>(count * m));
    bool thin = true;
    for (i64 k = 0; k < count && thin; ++k)
      for (i64 j = 0; j < m; ++j) {
        const i64 first = begin[static_cast<std::size_t>(j)], end = begin[static_cast<std::size_t>(j + 1)];
        One one{static_cast<i32>(first), T{0}};
        int found = 0;
        for (i64 c = first; c < end; ++c)
          if (table[k * width + c] != T{0}) one = {static_cast<i32>(c), table[k * width + c]}, ++found;
        thin &= found <= 1 && first < end;
        ones[static_cast<std::size_t>(j * count + k)] = one;
      }
    const i64 rows = std::max<i64>(1, std::min<i64>(kTile, 4096 / std::max<i64>(1, width)));
    share(n, rows, threads, [&](i64 lo, i64 hi) {
      Out<T> writer(to + lo * width, static_cast<std::size_t>(rows * width), stream);
      for (i64 at = lo; at < hi; at += rows) {
        const i64 size = std::min(rows, hi - at);
        T* const block = writer.take();
        if (thin) std::fill_n(block, size * width, T{0});
        for (i64 j = 0; j < m; ++j)
          from[static_cast<std::size_t>(j)].look([&](const auto* all) {
            const auto* const code = all + at;
            if (thin) {
              const One* const mine = ones.data() + j * count;
              for (i64 i = 0; i < size; ++i) block[i * width + mine[code[i]].at] = mine[code[i]].value;
              return;
            }
            const i64 first = begin[static_cast<std::size_t>(j)], some = begin[static_cast<std::size_t>(j + 1)] - first;
            for (i64 i = 0; i < size; ++i) std::copy_n(table + code[i] * width + first, some, block + i * width + first);
          });
        writer.give(static_cast<std::size_t>(size * width));
      }
      writer.close();
      return true;
    });
  });
  return true;
}

// The rows of a table with a one in each of their places, and zeros. A negative
// place stands for none. False if one lies outside.
bool dense(const py::array& places, const py::array& out, int threads) {
  return by_float(out, [&](auto type) {
    using T = decltype(type);
    T* const to = writable<T>(out, 2);
    const i64 n = out.shape(0), width = out.shape(1);
    require(n > 0 && width > 0 && places.shape(0) % n == 0);
    const i32* const from = solid<i32>(places, 1);
    const i64 m = places.shape(0) / n, step = std::max<i64>(1, 2048 / width);
    py::gil_scoped_release free;
    const bool stream = past_caches(static_cast<std::size_t>(n * width) * sizeof(T) + static_cast<std::size_t>(n * m) * sizeof(i32));
    return share(n, step, threads, [&](i64 lo, i64 hi) {
      Out<T> writer(to + lo * width, static_cast<std::size_t>(step * width), stream);
      for (i64 at = lo; at < hi; at += step) {
        const i64 rows = std::min(step, hi - at);
        T* row = writer.take();
        std::fill_n(row, rows * width, T{0});
        for (i64 i = 0; i < rows; ++i, row += width)
          for (const i32* p = from + (at + i) * m; p != from + (at + i + 1) * m; ++p) {
            if (*p >= width) return false;
            if (*p >= 0) row[*p] = T{1};
          }
        writer.give(static_cast<std::size_t>(rows * width));
      }
      writer.close();
      return true;
    });
  });
}

// The places of ones in a sparse result, row after row: tables[j, code] for the
// codes of column j, -1 for none, and with `ends` where each row ends. How many
// there are.
i64 places(const std::vector<py::array>& codes, const py::array& tables, const py::array& out, const std::optional<py::array>& ends, int threads) {
  const i32* const table = solid<i32>(tables, 2);
  const i64 m = static_cast<i64>(codes.size()), count = tables.shape(1), n = m ? codes[0].shape(0) : 0;
  i32* const to = writable<i32>(out, 1);
  i32* const end = ends ? writable<i32>(*ends, 1) : nullptr;
  require(tables.shape(0) == m && out.shape(0) == n * m && (!end || ends->shape(0) == n));
  std::vector<Codes> from;
  for (const py::array& c : codes) {
    from.emplace_back(c);
    require(c.shape(0) == n);
  }
  py::gil_scoped_release free;
  for (const Codes& c : from) require(n == 0 || c.most(n) < count);
  // Of rows from lo to hi, f(row, j, place).
  const auto each = [&](i64 lo, i64 hi, auto&& f) {
    i32* const some = scratch<i32>(0, kTile * m);
    for (i64 at = lo; at < hi; at += kTile) {
      const i64 size = std::min(kTile, hi - at);
      for (i64 j = 0; j < m; ++j)
        from[static_cast<std::size_t>(j)].look([&](const auto* c) {
          for (i64 i = 0; i < size; ++i) some[i * m + j] = table[j * count + c[at + i]];
        });
      f(at, size, some);
    }
    return true;
  };
  if (!end) {
    share(n, kTile, threads, [&](i64 lo, i64 hi) {
      return each(lo, hi, [&](i64 at, i64 size, const i32* some) { std::copy_n(some, size * m, to + at * m); });
    });
    return n * m;
  }
  // Without the gaps: what each part has comes first, then where it goes.
  constexpr i64 kPart = 1 << 12;
  const i64 parts = (n + kPart - 1) / kPart;
  std::vector<i64> start(static_cast<std::size_t>(parts + 1));
  share(parts, 1, threads, [&](i64 lo, i64 hi) {
    for (i64 p = lo; p < hi; ++p)
      each(p * kPart, std::min(n, (p + 1) * kPart), [&](i64, i64 size, const i32* some) {
        for (i64 k = 0; k < size * m; ++k) start[static_cast<std::size_t>(p + 1)] += some[k] >= 0;
      });
    return true;
  });
  for (i64 p = 0; p < parts; ++p) start[static_cast<std::size_t>(p + 1)] += start[static_cast<std::size_t>(p)];
  share(parts, 1, threads, [&](i64 lo, i64 hi) {
    for (i64 p = lo; p < hi; ++p) {
      i64 next = start[static_cast<std::size_t>(p)];
      each(p * kPart, std::min(n, (p + 1) * kPart), [&](i64 at, i64 size, const i32* some) {
        for (i64 i = 0; i < size; ++i) {
          for (i64 j = 0; j < m; ++j)
            if (some[i * m + j] >= 0) to[next++] = some[i * m + j];
          end[at + i] = static_cast<i32>(next);
        }
      });
    }
    return true;
  });
  return start.back();
}

// A row where each of the codes below `count` occurs, -1 for those that do not.
py::array_t<i64> first_rows(const py::array& codes, i64 count) {
  const Codes from(codes);
  const i64 n = codes.shape(0);
  require(count > 0 && (n == 0 || from.most(n) < count));
  py::array_t<i64> rows(static_cast<py::ssize_t>(count));
  i64* const to = rows.mutable_data();
  std::fill_n(to, count, i64{-1});
  from.look([&](const auto* c) {
    for (i64 i = n; i-- > 0;) to[c[i]] = i;
  });
  return rows;
}

// How often each code below `count` occurs.
py::array_t<i64> occurrences(const py::array& codes, i64 count) {
  const Codes from(codes);
  const i64 n = codes.shape(0);
  std::vector<i64> found(4 * static_cast<std::size_t>(count));
  require(count > 0 && (n == 0 || from.most(n) < count));
  from.look([&](const auto* c) {
    i64* const parts = found.data();  // in turns: the same code twice does not wait for itself
    i64 i = 0;
    for (; i + 4 <= n; i += 4)
      for (i64 k = 0; k < 4; ++k) ++parts[k * count + c[i + k]];
    for (; i < n; ++i) ++parts[c[i]];
  });
  py::array_t<i64> all(static_cast<py::ssize_t>(count));
  for (i64 k = 0; k < count; ++k)
    all.mutable_data()[k] = found[static_cast<std::size_t>(k)] + found[static_cast<std::size_t>(count + k)] +
                            found[static_cast<std::size_t>(2 * count + k)] + found[static_cast<std::size_t>(3 * count + k)];
  return all;
}

// ---- Side by side -----------------------------------------------------------

// Tables of the same type and length next to each other, as rows in one piece.
bool beside(const std::vector<py::array>& parts, const py::array& out, int threads) {
  by_size(out, [&](auto type) {
    using T = decltype(type);
    struct Part {
      const T* data;
      i64 row, column, m, at;
    };
    std::vector<Part> list;
    const i64 n = out.shape(0), width = out.shape(1), size = sizeof(T);
    i64 at = 0;
    require(out.ndim() == 2 && out.writeable() && (out.flags() & py::array::c_style));
    for (const py::array& p : parts) {
      require(p.ndim() == 2 && p.shape(0) == n && p.dtype().equal(out.dtype()) && p.strides(0) % size == 0 && p.strides(1) % size == 0);
      require(p.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_);
      if (p.shape(1) == 0) continue;
      list.push_back({static_cast<const T*>(p.data()), p.strides(0) / size, p.shape(1) == 1 ? 1 : p.strides(1) / size, p.shape(1), at});
      at += p.shape(1);
    }
    require(at == width);
    T* const to = static_cast<T*>(const_cast<py::array&>(out).mutable_data());
    py::gil_scoped_release free;
    const bool stream = past_caches(2 * static_cast<std::size_t>(n * width) * sizeof(T));
    // A block of the result that fits into the first cache.
    const i64 rows = std::max<i64>(4, std::min<i64>(kTile, 3072 / width / 4 * 4));
    share(n, rows, threads, [&](i64 lo, i64 hi) {
      Out<T> writer(to + lo * width, static_cast<std::size_t>(rows * width), stream);
      for (i64 i = lo; i < hi; i += rows) {
        const i64 some = std::min(rows, hi - i);
        T* const block = writer.take();
        for (const Part& p : list) {
          const T* const from = p.data + i * p.row;
          T* const place = block + p.at;
          if (p.column == 1) {
            for (i64 k = 0; k < some; ++k) std::copy_n(from + k * p.row, p.m, place + k * width);
          } else if (p.row == 1 && sizeof(T) >= 4) {
            if constexpr (sizeof(T) >= 4) turn(from, p.column, p.m, some, place, width);
          } else {
            for (i64 k = 0; k < some; ++k)
              for (i64 j = 0; j < p.m; ++j) place[k * width + j] = from[k * p.row + j * p.column];
          }
        }
        writer.give(static_cast<std::size_t>(some * width));
      }
      writer.close();
      return true;
    });
  });
  return true;
}

}  // namespace

void add_tables(py::module_& m) {
  m.def("number_objects", &number_objects);
  m.def("number_strings", &number_strings);
  m.def("spread", &spread);
  m.def("places", &places);
  m.def("dense", &dense);
  m.def("first_rows", &first_rows);
  m.def("occurrences", &occurrences);
  m.def("beside", &beside);
}

}  // namespace turbosk
