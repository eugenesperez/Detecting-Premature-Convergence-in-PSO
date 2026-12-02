#include <stdlib.h>
#if defined(_WIN32)
#define CEC_EXPORT __declspec(dllexport)
#else
#define CEC_EXPORT __attribute__((visibility("default")))
#endif
double *OShift, *M, *y, *z, *x_bound;
int ini_flag = 0, n_flag, func_flag, *SS;
void cec22_test_func(double *, double *, int, int, int);
extern "C" CEC_EXPORT void cec22(double *x, double *f, int nx, int mx, int fn)
{
    cec22_test_func(x, f, nx, mx, fn);
}
