#pragma once
#include <chrono>
#ifndef _TIMEVAL_DEFINED
#define _TIMEVAL_DEFINED
struct timeval { long tv_sec; long tv_usec; };
#endif
inline int gettimeofday(timeval *t, void*) {
    using namespace std::chrono;
    auto us=duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
    t->tv_sec=long(us/1000000);
    t->tv_usec=long(us%1000000);
    return 0;
}
