/* Test-only OpenCL ABI simulation. Execute the identical kernel source
 * as scalar C work items. Never link this into the production miner. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Faults are fixed at compile time (-D), so each test has its own library.
 * SIM_FALSE_POSITIVE, SIM_FALSE_NEGATIVE, SIM_FAIL_BATCH and SIM_HANG_BATCH
 * count batches from 1; the self-test uses the first two. A false positive
 * keeps the first result. SIM_EXTRA_PLATFORM adds a platform before the
 * normal one, with that status and an untouched device count. */
#ifndef SIM_USABLE
#define SIM_USABLE gpu0
#endif
#ifndef SIM_COUNT_STATUS
#define SIM_COUNT_STATUS 0
#endif
#ifndef SIM_HANDLES_STATUS
#define SIM_HANDLES_STATUS 0
#endif
#ifndef SIM_BUILD_STATUS
#define SIM_BUILD_STATUS 0
#endif
#ifndef SIM_LOG_STATUS
#define SIM_LOG_STATUS 0
#endif
#ifndef SIM_FALSE_POSITIVE
#define SIM_FALSE_POSITIVE 0
#endif
#ifndef SIM_FALSE_NEGATIVE
#define SIM_FALSE_NEGATIVE 0
#endif
#ifndef SIM_FAIL_BATCH
#define SIM_FAIL_BATCH 0
#endif
#ifndef SIM_HANG_BATCH
#define SIM_HANG_BATCH 0
#endif

typedef uint64_t ulong;
typedef uint32_t uint;
typedef uint8_t uchar;
#define __constant static const
#define __global
#define __kernel
static size_t id, total;
static size_t get_global_id(uint dimension) { (void)dimension; return id; }
static size_t get_global_size(uint dimension) { (void)dimension; return total; }
#include "../src/search.cl"

typedef void *handle;
typedef struct { uchar *bytes; size_t size; } buffer;
typedef struct { buffer *input, *output; } kernel;
static int platform, gpu0, gpu1;
static unsigned long batches;
static volatile int blocked;

/* A real driver may also wait for its own thread when the process exits. */
__attribute__((destructor)) static void unload(void) { while (blocked) pause(); }

#ifdef SIM_EXTRA_PLATFORM
static int extra;
int clGetPlatformIDs(uint n, handle *p, uint *count) {
    if (count) *count = 2;
    if (n >= 2 && p) { p[0] = &extra; p[1] = &platform; }
    return 0;
}
#else
int clGetPlatformIDs(uint n, handle *p, uint *count) {
    if (count) *count = 1;
    if (n && p) p[0] = &platform;
    return 0;
}
#endif
int clGetDeviceIDs(handle p, ulong type, uint n, handle *d, uint *count) {
#ifdef SIM_EXTRA_PLATFORM
    if (p == &extra) return SIM_EXTRA_PLATFORM;
#endif
    if (p != &platform || type != 4) return -1;
    if (SIM_COUNT_STATUS && count) return SIM_COUNT_STATUS;
    if (SIM_HANDLES_STATUS && d) return SIM_HANDLES_STATUS;
    if (count) *count = 2;
    if (n >= 2 && d) { d[0] = &gpu0; d[1] = &gpu1; }
    return 0;
}
int clGetDeviceInfo(handle d, uint key, size_t size, handle data, size_t *n) {
    if ((d != &gpu0 && d != &gpu1) || key != 0x102b) return -30;
    const char name[] = "Simulated GPU";
    if (n) *n = sizeof(name);
    if (data && size >= sizeof(name)) memcpy(data,name,sizeof(name));
    return 0;
}
static handle object(size_t n, int *status) {
    handle p = calloc(1,n);
    *status = p ? 0 : -6;
    return p;
}
handle clCreateContext(const intptr_t *props, uint n, const handle *device,
    void (*callback)(const char*,const void*,size_t,handle), handle user, int *status) {
    (void)n; (void)callback; (void)user;
    if (!props || props[0] != 0x1084 || props[1] != (intptr_t)&platform || props[2]) {
        *status = -32;
        return NULL;
    }
    if (*device != &SIM_USABLE) { *status = -2; return NULL; }
    return object(1,status);
}
handle clCreateCommandQueue(handle context, handle device, ulong properties, int *status) {
    (void)context; (void)device; (void)properties; return object(1,status);
}
handle clCreateProgramWithSource(handle c, uint n, const char **s, const size_t *lengths, int *status) {
    (void)c; (void)n; (void)s; (void)lengths; return object(1,status);
}
int clBuildProgram(handle p, uint n, const handle *d, const char *opts,
    void (*callback)(handle,handle), handle user) {
    (void)p; (void)n; (void)d; (void)callback; (void)user;
    return strcmp(opts,"-cl-std=CL1.2") ? -43 : SIM_BUILD_STATUS;
}
int clGetProgramBuildInfo(handle p, handle d, uint key, size_t size, handle data, size_t *n) {
    (void)p; (void)d;
    static char log[8192] = "unsupported\033\nkernel ";
    if (key != 0x1183) return -30;
    if (SIM_LOG_STATUS) return SIM_LOG_STATUS;
    if (n) *n = sizeof(log);
    if (data && size < sizeof(log)) return -30;
    memset(log+strlen(log),'x',sizeof(log)-1-strlen(log));
    if (data) memcpy(data,log,sizeof(log));
    return 0;
}
handle clCreateKernel(handle p, const char *name, int *status) {
    (void)p;
    if (strcmp(name,"search")) { *status = -46; return NULL; }
    return object(sizeof(kernel),status);
}
handle clCreateBuffer(handle c, ulong flags, size_t n, handle host, int *status) {
    (void)c; (void)flags; (void)host;
    buffer *b = object(sizeof(buffer),status);
    if (!b) return NULL;
    b->bytes = object(n,status); b->size = n;
    if (!b->bytes) { free(b); return NULL; }
    return b;
}
int clSetKernelArg(handle k, uint index, size_t n, const void *arg) {
    if (n != sizeof(handle) || index > 1) return -50;
    buffer *b;
    memcpy(&b,arg,sizeof(b));
    if (index == 0) ((kernel*)k)->input = b; else ((kernel*)k)->output = b;
    return 0;
}
int clEnqueueWriteBuffer(handle q, handle mem, uint blocking, size_t offset, size_t n,
    const void *data, uint ne, const handle *events, handle *event) {
    (void)q; (void)ne; (void)events; (void)event;
    buffer *b = mem;
    if (!blocking || offset > b->size || n > b->size-offset) return -30;
    memcpy(b->bytes+offset,data,n); return 0;
}
int clEnqueueNDRangeKernel(handle q, handle k, uint dimensions, const size_t *offset,
    const size_t *global, const size_t *local, uint ne, const handle *events, handle *event) {
    (void)q; (void)offset; (void)local; (void)ne; (void)events; (void)event;
    kernel *s = k;
    if (dimensions != 1 || s->input->size != 352 || *global+64 > s->output->size) return -30;
    ++batches;
    if (SIM_FAIL_BATCH && batches >= SIM_FAIL_BATCH) return -5;
    if (SIM_HANG_BATCH && batches >= SIM_HANG_BATCH) for (blocked=1;;) pause();
    total = *global;
    for (id=0; id<total; ++id) search(s->input->bytes,s->output->bytes);
    if (SIM_FALSE_POSITIVE && batches >= SIM_FALSE_POSITIVE) memset(s->output->bytes+1,1,total-1);
    if (SIM_FALSE_NEGATIVE && batches >= SIM_FALSE_NEGATIVE) memset(s->output->bytes,0,total);
    return 0;
}
int clEnqueueReadBuffer(handle q, handle mem, uint blocking, size_t offset, size_t n,
    void *data, uint ne, const handle *events, handle *event) {
    (void)q; (void)ne; (void)events; (void)event;
    buffer *b = mem;
    if (!blocking || offset > b->size || n > b->size-offset) return -30;
    memcpy(data,b->bytes+offset,n); return 0;
}
int clFinish(handle q) { (void)q; return 0; }
int clReleaseMemObject(handle mem) { buffer *b=mem; free(b->bytes); free(b); return 0; }
int clReleaseKernel(handle k) { free(k); return 0; }
int clReleaseProgram(handle p) { free(p); return 0; }
int clReleaseCommandQueue(handle q) { free(q); return 0; }
int clReleaseContext(handle c) { free(c); return 0; }
