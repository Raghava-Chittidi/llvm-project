//===-- tsan_l0_filter.cpp ------------------------------------*- C++ -*-===//
//
// Runtime-side hooks for the L0 inline cache filter. All state lives in
// ThreadState (thr->l0_cache / thr->local_epoch), not module-level TLS —
// this avoids the lazy-TLS-allocation hazard on Apple platforms.
//
//===----------------------------------------------------------------------===//

#include "sanitizer_common/sanitizer_libc.h"
#include "tsan_rtl.h"

using namespace __tsan;

namespace {
// Must match ThreadSanitizer.cpp's kL0CacheEntries / EPOCH_MASK exactly —
// see the comment there. 1024 entries, 13-bit epoch (contiguous with the
// 10-bit cache index, no gap between index and tag bits).
constexpr u64 kL0CacheEntries = 1024;
constexpr u64 kMaxEpoch = 0x1FFF;
}  // namespace

extern "C" {

SANITIZER_INTERFACE_ATTRIBUTE
void* __tsan_l0_cache_ptr() { return cur_thread()->l0_cache; }

SANITIZER_INTERFACE_ATTRIBUTE
void* __tsan_l0_epoch_ptr() { return &cur_thread()->local_epoch; }

SANITIZER_INTERFACE_ATTRIBUTE
void __tsan_l0_advance_epoch() {
  ThreadState* thr = cur_thread();
  u64 next = thr->local_epoch + 1;
  if (__builtin_expect(next > kMaxEpoch, 0)) {
    internal_memset(thr->l0_cache, 0, kL0CacheEntries * sizeof(u64));
    thr->local_epoch = 1;
  } else {
    thr->local_epoch = next;
  }
}

SANITIZER_INTERFACE_ATTRIBUTE
void __tsan_l0_warmup_thread() {
  ScopedIgnoreInterceptors ignore;
  ThreadState* thr = cur_thread();
  internal_memset(thr->l0_cache, 0, kL0CacheEntries * sizeof(u64));
  thr->local_epoch = 1;
}
}