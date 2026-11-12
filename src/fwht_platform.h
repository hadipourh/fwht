#ifndef FWHT_PLATFORM_H
#define FWHT_PLATFORM_H

/* Small, private C99 synchronization layer. Never expose OS types in fwht.h. */
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef SRWLOCK fwht_mutex_t;
#define FWHT_MUTEX_INITIALIZER SRWLOCK_INIT
static inline void fwht_mutex_lock(fwht_mutex_t* lock) { AcquireSRWLockExclusive(lock); }
static inline void fwht_mutex_unlock(fwht_mutex_t* lock) { ReleaseSRWLockExclusive(lock); }
#else
#include <pthread.h>
typedef pthread_mutex_t fwht_mutex_t;
#define FWHT_MUTEX_INITIALIZER PTHREAD_MUTEX_INITIALIZER
static inline void fwht_mutex_lock(fwht_mutex_t* lock) { (void)pthread_mutex_lock(lock); }
static inline void fwht_mutex_unlock(fwht_mutex_t* lock) { (void)pthread_mutex_unlock(lock); }
#endif

#ifdef __cplusplus
class fwht_lock_guard {
    fwht_mutex_t* lock_;
public:
    explicit fwht_lock_guard(fwht_mutex_t* lock) : lock_(lock) { fwht_mutex_lock(lock_); }
    ~fwht_lock_guard() { fwht_mutex_unlock(lock_); }
    fwht_lock_guard(const fwht_lock_guard&) = delete;
    fwht_lock_guard& operator=(const fwht_lock_guard&) = delete;
};
#endif
#endif
