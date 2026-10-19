//===-- tsan_l0_filter.cpp ------------------------------------*- C++ -*-===//
//
// Runtime-side hooks for the L0 inline cache filter. All state is kept in a
// dedicated per-thread struct that lives completely outside ThreadState, so
// this file is the single place that needs to change if the cache layout
// changes. On Apple platforms the struct is reached through an independent
// pthread key (not a compiler-emitted `thread_local`), which avoids the
// lazy-TLS-allocation-via-malloc hazard on Darwin, at the cost of a real
// call (pthread_getspecific) on every access. On other platforms it is a
// plain `initial-exec` THREADLOCAL, exactly like TSan's own
// cur_thread_placeholder -- and critically, ThreadSanitizer.cpp references
// the `__tsan_l0_data` global directly (see getL0EpochAndCacheBase() there)
// instead of calling __tsan_l0_data_ptr(), so a non-Apple hit path costs a
// few inline TLS-relative instructions, not a call. Keeping that fast path
// correct requires the struct to need no per-access initialization check:
// relying on zero-initialization (epoch starts at 0, not 1) means
// GetL0Data() is never called on that path at all, so it must stay in sync
// with the layout and zero-is-a-safe-start invariant documented below.
//
//===----------------------------------------------------------------------===//

#include "sanitizer_common/sanitizer_allocator_internal.h"
#include "sanitizer_common/sanitizer_libc.h"
#include "sanitizer_common/sanitizer_platform.h"
#include "tsan_defs.h"

#if SANITIZER_APPLE
#  include <pthread.h>
#endif

// Must match the layout ThreadSanitizer.cpp's IR generation assumes exactly
// -- see the comment on getL0EpochAndCacheBase() there. `epoch` is the first
// field (at offset 0) and `cache` immediately follows; the pass addresses
// both off a single base pointer instead of making two separate runtime
// calls.
//
// Invariant relied on by both sides: `epoch` is always in [0, kMaxEpoch]. It
// starts at 0 (zero-initialization, not an explicit set-to-1 -- see below)
// and __tsan_l0_advance_epoch() below is the only thing that ever changes
// it, incrementing by 1 and resetting to 1 (never back to 0) on overflow.
// ThreadSanitizer.cpp's check does NOT mask the loaded epoch before using
// it, relying on this invariant instead of re-deriving it at every access.
constexpr __sanitizer::u64 kL0CacheEntries = 1024;
constexpr __sanitizer::u64 kMaxEpoch = 0x1FFF;

// Kept at file scope, not inside the anonymous namespace below: a type from
// an unnamed namespace used to declare an externally-linked symbol
// (__tsan_l0_data on non-Apple) is the kind of thing -Wsubobject-linkage
// warns about, and there is no reason to court that here.
struct L0ThreadData {
  __sanitizer::u64 epoch;
  __sanitizer::u64 cache[kL0CacheEntries];
};

#if !SANITIZER_APPLE
// Declared at file scope with "C" linkage and default visibility so
// ThreadSanitizer.cpp can reference it as an external global directly,
// instead of calling __tsan_l0_data_ptr() -- see getL0EpochAndCacheBase()
// there. Every other symbol in this file has no such requirement and stays
// internal-linkage (anonymous namespace, below).
extern "C" {
__attribute__((tls_model("initial-exec")))
THREADLOCAL L0ThreadData __tsan_l0_data SANITIZER_INTERFACE_ATTRIBUTE;
}
#endif

namespace {
#if SANITIZER_APPLE
pthread_key_t g_l0_key;
pthread_once_t g_l0_key_once = PTHREAD_ONCE_INIT;

void InitL0Key() {
  int res = pthread_key_create(&g_l0_key, [](void* p) {
    __sanitizer::InternalFree(p);
  });
  (void)res;
}

L0ThreadData* GetL0Data() {
  pthread_once(&g_l0_key_once, InitL0Key);
  auto* d = static_cast<L0ThreadData*>(pthread_getspecific(g_l0_key));
  if (__builtin_expect(!d, 0)) {
    d = static_cast<L0ThreadData*>(
        __sanitizer::InternalAlloc(sizeof(L0ThreadData)));
    // Zero-initialized: epoch starts at 0, which the invariant above treats
    // identically to any other pre-rollover value -- a cold cache entry is
    // 0, and 0 never matches a real address tag, so the first access on a
    // fresh thread is always correctly a miss regardless of which valid
    // epoch value the thread starts at.
    __sanitizer::internal_memset(d, 0, sizeof(L0ThreadData));
    pthread_setspecific(g_l0_key, d);
  }
  return d;
}
#else
L0ThreadData* GetL0Data() { return &__tsan_l0_data; }
#endif
}  // namespace

extern "C" {

SANITIZER_INTERFACE_ATTRIBUTE
void* __tsan_l0_data_ptr() { return GetL0Data(); }

SANITIZER_INTERFACE_ATTRIBUTE
void __tsan_l0_advance_epoch() {
  L0ThreadData* d = GetL0Data();
  __sanitizer::u64 next = d->epoch + 1;
  if (__builtin_expect(next > kMaxEpoch, 0)) {
    __sanitizer::internal_memset(d->cache, 0, sizeof(d->cache));
    d->epoch = 1;
  } else {
    d->epoch = next;
  }
}
}
