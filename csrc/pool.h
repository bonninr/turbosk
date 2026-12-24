// Threads that share the rows of a loop.
#pragma once

#include <cstddef>
#include <functional>

#include "loops.h"

namespace turbosk {

// Cores with arithmetic units of their own: threads beyond them help loops that
// wait for a cache, and get in the way of those that wait for main memory.
int cores();

// Whether so many bytes, read and written, are too many for the last caches. A
// result is then written past them.
bool past_caches(std::size_t bytes);

// part(lo, hi) for pieces of [0, count) that start at multiples of `grain`, the
// calling thread included. A thread takes the same rows in every call: what the
// last call left in its cache is of use to the next. One that has finished
// takes over from others. False once a part has returned false.
bool share(i64 count, i64 grain, int threads, const std::function<bool(i64, i64)>& part);

// Within a part: the number of the thread, less than `threads`. Two parts with
// the same number never run at the same time.
int slot();

}  // namespace turbosk
