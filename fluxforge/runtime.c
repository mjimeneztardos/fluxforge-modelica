/* FluxForge C99 FMI 2 runtime. Generated kernels and RK stages share
 * one translation unit. Each instance owns its solver state and workspace. */
#include "config.h"
#include "equations.c"
#include "fmi2Functions.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define LEN(k) ((k) > 0 ? (k) : 1)
#define NV (NQ + NH)
typedef struct {
    double t, q[LEN(NQ)], z[LEN(NZ)], h[LEN(NH)];
#if HYBRID
    uint64_t ticks[LEN(SCHEDULES)];
    double origin;
    int edges[LEN(RULES)], initial_event;
#endif
} Point;
typedef struct {
    Point p;
    int mode;
    fmi2Type type;
    int event_mode, dirty;
#if NZ > 0
    int newton_failed;
#endif
    double stop;
    int bounded;
    double J[LEN(NZ * NZ)], r[LEN(NZ)], ztry[LEN(NZ)], test[LEN(NC)];
    double dx[4][LEN(NX)], qstage[LEN(NQ)];
} Instance;
typedef struct {
    Instance *owner;
    int event_mode, dirty;
    Point p;
} Snapshot;
static int finitevec(const double *v, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(v[i]))
            return 0;
    return 1;
}
static double norminf(const double *v, int n) {
    double a = 0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(v[i]))
            return INFINITY;
        a = fmax(a, fabs(v[i]));
    }
    return a;
}
/* Dense partial pivoting on the residual kernel only. */
static int solve(double *A, double *b) {
    for (int k = 0; k < NZ; k++) {
        int p = k;
        for (int i = k + 1; i < NZ; i++)
            if (fabs(A[i * NZ + k]) > fabs(A[p * NZ + k]))
                p = i;
        if (!isfinite(A[p * NZ + k]) || fabs(A[p * NZ + k]) < DBL_MIN)
            return 0;
        if (p != k) {
            double t = b[k];
            b[k] = b[p];
            b[p] = t;
            for (int j = k; j < NZ; j++) {
                t = A[k * NZ + j];
                A[k * NZ + j] = A[p * NZ + j];
                A[p * NZ + j] = t;
            }
        }
        for (int i = k + 1; i < NZ; i++) {
            double m = A[i * NZ + k] / A[k * NZ + k];
            for (int j = k + 1; j < NZ; j++)
                A[i * NZ + j] -= m * A[k * NZ + j];
            b[i] -= m * b[k];
        }
    }
    for (int i = NZ - 1; i >= 0; i--) {
        for (int j = i + 1; j < NZ; j++)
            b[i] -= A[i * NZ + j] * b[j];
        b[i] /= A[i * NZ + i];
    }
    return finitevec(b, NZ);
}
#ifdef FF_CALL_ARG
/* An SX function containing calls uses the tail of both pointer arrays
 * and the numeric workspace. Never give it the caller's argument array. */
#define CALL(f, b) do { \
    const double *av[FF_CALL_ARG + 5] = {0}; \
    double *rv[FF_CALL_RES] = {(b)}, work[FF_CALL_W]; \
    casadi_int iw[FF_CALL_IW]; \
    memcpy(av, args, sizeof args); \
    if (f(av, rv, iw, work, 0)) \
        for (casadi_int i=0; i<f##_sparsity_out(0)[0]; ++i) rv[0][i]=NAN; \
} while(0)
#else
#define CALL(f, b) f(args, (double *[]){(b)}, NULL, NULL, 0)
#endif
static inline int evaluate(Instance *s, double t, const double *q, double *z, double *out,
                           int full) {
    const double *args[] = {&t, q, z};
    if (!finitevec(q, NQ))
        return 0;
#if NZ > 0
    s->newton_failed = 1;
    for (int it = 0;; it++) {
        CALL(ff_g, s->r);
        double norm = norminf(s->r, NZ);
        if (norm <= 1e-10)
            break;
        if (it >= 24 || !isfinite(norm))
            return 0;
        CALL(ff_jz, s->J);
        if (!solve(s->J, s->r))
            return 0;
        double trial[LEN(NZ)];
        int accepted = 0;
        for (double a = 1.; a >= 1. / 1024; a *= .5) {
            for (int i = 0; i < NZ; i++)
                s->ztry[i] = z[i] - a * s->r[i];
            args[2] = s->ztry;
            CALL(ff_g, trial);
            args[2] = z;
            if (norminf(trial, NZ) < norm) {
                memcpy(z, s->ztry, NZ * sizeof(double));
                accepted = 1;
                break;
            }
        }
        /* A sign change can activate a different residual branch, for
           example at zero mass flow. Try one correction on the new branch.
           Commit the pair only if it decreases the original residual. */
        if (!accepted) {
            for (int i = 0; i < NZ; i++)
                s->ztry[i] = z[i] - s->r[i];
            args[2] = s->ztry;
            CALL(ff_g, trial);
            if (!finitevec(trial, NZ))
                return 0;
            CALL(ff_jz, s->J);
            if (!solve(s->J, trial))
                return 0;
            for (int i = 0; i < NZ; i++)
                s->ztry[i] -= trial[i];
            if (!finitevec(s->ztry, NZ))
                return 0;
            CALL(ff_g, trial);
            args[2] = z;
            if (norminf(trial, NZ) >= norm)
                return 0;
            memcpy(z, s->ztry, NZ * sizeof(double));
        }
    }
    s->newton_failed = 0;
#endif
#if NC > 0
    CALL(ff_test, s->test);
    if (norminf(s->test, NC) != 0)
        return 0;
#endif
    if (full) {
        CALL(ff_values, out);
        return finitevec(out, NH);
    }
    CALL(ff_rhs, out);
    return finitevec(out, NX);
}
static int refresh(Instance *s, Point *p) { return evaluate(s, p->t, p->q, p->z, p->h, 1); }
/* Delay ME evaluation until the host has provided time, inputs and states.
   Retain a valid root if a trial evaluation fails. */
static int current(Instance *s) {
    if (s->mode == 3)
        return 0;
    if (!s->dirty && s->mode == 2)
        return 1;
    Point p = s->p;
    if (!refresh(s, &p))
        return 0;
    s->p = p;
    s->dirty = 0;
    return 1;
}
#if FF_CS
static inline int step(Instance *s, Point *p, double t, double h) {
    double *q = p->q, *w = s->qstage;
    double (*k)[LEN(NX)] = s->dx;
    memcpy(w, q, NQ * sizeof(double));
    if (!evaluate(s, t, q, p->z, k[0], 0))
        return 0;
    for (int stage = 1; stage <= 3; stage++) {
        double dt = stage == 3 ? h : .5 * h;
        for (int i = 0; i < NX; i++)
            w[i] = q[i] + dt * k[stage - 1][i];
        if (!evaluate(s, t + dt, w, p->z, k[stage], 0))
            return 0;
    }
    for (int i = 0; i < NX; i++)
        q[i] += (h / 6.) * (k[0][i] + 2. * (k[1][i] + k[2][i]) + k[3][i]);
    return 1;
}
#endif
#if HYBRID
static const unsigned char kinds[LEN(NV)] = VALUE_TYPES, held[LEN(NV)] = HELD_VALUES;
static const unsigned enum_limits[LEN(NV)] = ENUM_LIMITS;
static const int action[LEN(RULES)] = DESTINATIONS;
static const double epoch[LEN(SCHEDULES)] = CLOCK_STARTS,
                    period[LEN(SCHEDULES)] = CLOCK_PERIODS;
static double eps_time(double t) { return 32 * DBL_EPSILON * fmax(1., fabs(t)); }
static const int relative[LEN(SCHEDULES)] = CLOCK_RELATIVE;
static double clock_start(const Point *p, int j) {
    return relative[j] ? p->origin + epoch[j] : epoch[j];
}
static double pending_time(const Point *p, int j) {
    double at = clock_start(p, j);
    return period[j] > 0 ? fma((double)p->ticks[j], period[j], at)
                         : (p->ticks[j] ? INFINITY : at);
}
static double next_event(const Point *p) {
    double t = INFINITY;
    for (int j = 0; j < SCHEDULES; j++)
        t = fmin(t, pending_time(p, j));
#if DEADLINES
    double times[DEADLINES];
    const double *args[] = {&p->t, p->q, p->z};
    CALL(ff_deadlines, times);
    for (int k = 0; k < DEADLINES; k++)
        if (times[k] > p->t)
            t = fmin(t, times[k]);
#endif
    return t;
}
static int valid_value(unsigned id, double value) {
    if (!isfinite(value))
        return 0;
    if (enum_limits[id])
        return value >= 1 && value <= enum_limits[id] && trunc(value) == value;
    if (kinds[id] == 1)
        return value >= INT32_MIN && value <= INT32_MAX && trunc(value) == value;
    if (kinds[id] == 2)
        return value == 0. || value == 1.;
    return 1;
}
/* Evaluate all active RHSs from the same point. Re-evaluate algebraic
 * equations between event iterations. An unsuccessful iteration never
 * commits a partial point, including scheduler and edge history. */
static int converge(Instance *s, Point *p, int init, int *changed) {
    double pulse[PERIODIC + 2] = {0};
    pulse[PERIODIC] = init;
    pulse[PERIODIC + 1] = nextafter(p->t, -INFINITY);
    for (int j = 0; j < SCHEDULES; ++j) {
        double at = clock_start(p, j);
        if (init && p->t > at + eps_time(p->t)) {
            double skipped =
                period[j] > 0 ? ceil((p->t - at - eps_time(p->t)) / period[j]) : 1.;
            if (!isfinite(skipped) || skipped > 9007199254740991.)
                return 0;
            p->ticks[j] = (uint64_t)skipped;
        }
        if (pending_time(p, j) <= p->t + eps_time(p->t)) {
            if (j < PERIODIC)
                pulse[j] = 1.;
            p->ticks[j]++;
            if (pending_time(p, j) <= p->t + eps_time(p->t))
                return 0;
        }
    }
    for (int iter = 0; iter < 64; iter++) {
        if (!refresh(s, p))
            return 0;
        const double *args[] = {&p->t, p->q, p->z, pulse};
        double flags[LEN(RULES)], values[LEN(RULES)];
        CALL(ff_triggers, flags);
        if (!finitevec(flags, RULES))
            return 0;
        int any = 0;
        for (int k = 0; k < RULES; k++) {
            int fire = flags[k] != 0 && !p->edges[k];
            if (fire && init && !iter) {
                // Initial true relations are not rising edges. An initial()
                // or sample(0,...) pulse is permitted to fire at start.
                double zero[PERIODIC + 2] = {0}, base[LEN(RULES)];
                args[3] = zero;
                CALL(ff_triggers, base);
                args[3] = pulse;
                fire = !base[k];
            }
            if (fire) {
                if (!any) {
                    CALL(ff_assign, values);
                }
                int j = action[k];
                if (!valid_value(j, values[k]))
                    return 0;
                if (j < NX && p->q[j] != values[k])
                    *changed = 1;
                p->q[j] = values[k];
                any = 1;
            }
            p->edges[k] = flags[k] != 0;
        }
        if (!any && (iter > 0 || !RULES))
            return 1;
        memset(pulse, 0, sizeof pulse);
        pulse[PERIODIC + 1] = nextafter(p->t, -INFINITY);
    }
    return 0;
}
#if FF_CS
static int trigger_change(const Point *a, const Point *b) {
    double z[PERIODIC + 2] = {0}, f[LEN(RULES)];
    const double *args[] = {&b->t, b->q, b->z, z};
    CALL(ff_triggers, f);
    for (int i = 0; i < RULES; i++)
        if ((f[i] != 0) != a->edges[i])
            return 1;
    return 0;
}
static int advance_until(Instance *s, Point *dst, const Point *src, double t) {
    *dst = *src;
#if FUSED
    // No extrapolation of a fixed-step map into a bracket or final fraction.
    if (t == src->t + HMAX && fabs(t - src->t - HMAX) <= 1e-9 * HMAX) {
        const double *args[] = {&src->t, src->q, src->z};
        CALL(ff_advance, dst->q);
        if (!finitevec(dst->q, NX))
            return 0;
    } else
#endif
    if (NX && !step(s, dst, src->t, t - src->t))
        return 0;
    dst->t = t;
    return refresh(s, dst);
}
static int hybrid_advance(Instance *s, Point *p, double end) {
    int changed = 0;
    if (!converge(s, p, 0, &changed))
        return 0;
    for (unsigned iter = 0; p->t < end; iter++) {
        if (iter >= 100000000)
            return 0;
        double edge = next_event(p);
        double limit = fmin(end, edge);
#if GROUP > 1 && SCHEDULED_ONLY
        // An affine group uses one held input vector and must fit wholly
        // within this clock interval. The endpoint event is processed below.
        double stop = p->t + GROUP * HMAX;
        if (stop <= limit && stop > p->t &&
            fabs(stop - p->t - GROUP * HMAX) <= 1e-9 * GROUP * HMAX) {
            const double *args[] = {&p->t, p->q, p->z};
            double valid = 1.;
#if GUARDED
            CALL(ff_group_ok, &valid);
#endif
            if (valid) {
                CALL(ff_group, s->qstage);
                if (!finitevec(s->qstage, NX))
                    return 0;
                memcpy(p->q, s->qstage, NX * sizeof(double));
                p->t = stop;
                if (edge <= stop + eps_time(stop)) {
                    if (!converge(s, p, 0, &changed))
                        return 0;
                } else if (!refresh(s, p))
                    return 0;
                continue;
            }
        }
#endif
        double t = fmin(limit, (NX || RULES) ? p->t + HMAX : end);
        if (t <= p->t)
            return 0;
        Point b;
        if (!advance_until(s, &b, p, t))
            return 0;
        if (SCHEDULED_ONLY && edge > t + eps_time(t)) {
            *p = b;
            continue;
        }
        if (!SCHEDULED_ONLY && RULES && trigger_change(p, &b)) {
            double lo = p->t, hi = t;
            for (int j = 0; j < 60 && hi - lo > eps_time(hi); j++) {
                double m = lo + .5 * (hi - lo);
                Point trial;
                if (!advance_until(s, &trial, p, m))
                    return 0;
                if (trigger_change(p, &trial)) {
                    hi = m;
                    b = trial;
                } else
                    lo = m;
            }
        }
        if (!converge(s, &b, 0, &changed))
            return 0;
        *p = b;
    }
    return 1;
}
#endif
#endif

static void reset(Instance *s) {
    static const Point init = {0., Q_INIT, Z_INIT, {0}};
    s->p = init;
    s->mode = 0;
    s->event_mode = 0;
    s->dirty = 1;
    s->bounded = 0;
}
const char *fmi2GetVersion(void) { return "2.0"; }
const char *fmi2GetTypesPlatform(void) { return fmi2TypesPlatform; }
fmi2Component fmi2Instantiate(fmi2String name, fmi2Type type, fmi2String guid,
                              fmi2String resource, const fmi2CallbackFunctions *cb,
                              fmi2Boolean visible, fmi2Boolean logging) {
    if (!name || !*name || !guid || strcmp(guid, FF_GUID) ||
        !((FF_CS && type == fmi2CoSimulation) || (FF_ME && type == fmi2ModelExchange)))
        return NULL;
    Instance *s = calloc(1, sizeof(*s));
    if (s) {
        s->type = type;
        reset(s);
    }
    return s;
}
void fmi2FreeInstance(fmi2Component c) { free(c); }
fmi2Status fmi2Reset(fmi2Component c) {
    if (!c)
        return fmi2Error;
    reset(c);
    return fmi2OK;
}
fmi2Status fmi2SetDebugLogging(fmi2Component c, fmi2Boolean on, size_t n,
                               const fmi2String categories[]) {
    return c && n == 0 ? fmi2OK : fmi2Error;
}
fmi2Status fmi2SetupExperiment(fmi2Component c, fmi2Boolean td, double tol, double start,
                               fmi2Boolean sd, double stop) {
    Instance *s = c;
    if (!s || s->mode || !isfinite(start) || (sd && (!isfinite(stop) || stop <= start)))
        return fmi2Error;
#if HYBRID && INIT_AT_ZERO
    if (start != 0.)
        return fmi2Error;
#endif
    s->p.t = start;
#if HYBRID
    s->p.origin = start;
#endif
    s->bounded = sd;
    s->stop = stop;
    return fmi2OK;
}
fmi2Status fmi2EnterInitializationMode(fmi2Component c) {
    Instance *s = c;
    if (!s || s->mode != 0)
        return fmi2Error;
    s->mode = 1;
    return fmi2OK;
}
fmi2Status fmi2ExitInitializationMode(fmi2Component c) {
    Instance *s = c;
    if (!s || s->mode != 1 || !refresh(s, &s->p))
        return fmi2Error;
#if NI > 0
    double r[LEN(NI)];
    const double *args[] = {&s->p.t, s->p.q, s->p.z};
    CALL(ff_initial, r);
    if (norminf(r, NI) > 2e-7)
        return fmi2Error;
#endif
#if HYBRID
    if (s->type == fmi2CoSimulation) {
        Point p = s->p;
        int changed = 0;
        if (!converge(s, &p, 1, &changed))
            return fmi2Error;
        s->p = p;
    } else
        s->p.initial_event = 1;
#endif
    s->mode = 2;
    s->event_mode = s->type == fmi2ModelExchange;
    s->dirty = 0;
    return fmi2OK;
}
fmi2Status fmi2Terminate(fmi2Component c) {
    Instance *s = c;
    if (!s || s->mode != 2)
        return fmi2Error;
    s->mode = 3;
    return fmi2OK;
}
#if FF_ME
static int me_running(Instance *s) {
    return s && s->type == fmi2ModelExchange && s->mode == 2;
}
fmi2Status fmi2EnterEventMode(fmi2Component c) {
    Instance *s = c;
    if (!me_running(s) || s->event_mode)
        return fmi2Error;
    s->event_mode = 1;
    return fmi2OK;
}
fmi2Status fmi2NewDiscreteStates(fmi2Component c, fmi2EventInfo *info) {
    Instance *s = c;
    if (!me_running(s) || !s->event_mode || !info)
        return fmi2Error;
    *info = (fmi2EventInfo){0};
#if HYBRID
    Point p = s->p;
    int changed = 0;
    if (!converge(s, &p, p.initial_event, &changed))
        return fmi2Error;
    p.initial_event = 0;
    s->p = p;
    s->dirty = 0;
    info->valuesOfContinuousStatesChanged = changed;
    double event = next_event(&p);
    if (isfinite(event)) {
        info->nextEventTimeDefined = 1;
        info->nextEventTime = event;
    }
#endif
    return current(s) ? fmi2OK : fmi2Error;
}
fmi2Status fmi2EnterContinuousTimeMode(fmi2Component c) {
    Instance *s = c;
    if (!me_running(s) || !s->event_mode)
        return fmi2Error;
    s->event_mode = 0;
    return fmi2OK;
}
fmi2Status fmi2CompletedIntegratorStep(fmi2Component c, fmi2Boolean noRollback,
                                       fmi2Boolean *event, fmi2Boolean *terminate) {
    Instance *s = c;
    if (!me_running(s) || s->event_mode || !event || !terminate)
        return fmi2Error;
    *event = *terminate = fmi2False;
    return fmi2OK;
}
fmi2Status fmi2SetTime(fmi2Component c, fmi2Real t) {
    Instance *s = c;
    if (!me_running(s) || !isfinite(t))
        return fmi2Error;
    s->p.t = t;
    s->dirty = 1;
    return fmi2OK;
}
fmi2Status fmi2SetContinuousStates(fmi2Component c, const double x[], size_t n) {
    Instance *s = c;
    if (!me_running(s) || s->event_mode || n != NX || (n && (!x || !finitevec(x, NX))))
        return fmi2Error;
    if (n)
        memcpy(s->p.q, x, NX * sizeof(double));
    s->dirty = 1;
    return fmi2OK;
}
fmi2Status fmi2GetContinuousStates(fmi2Component c, double x[], size_t n) {
    Instance *s = c;
    if (!me_running(s) || n != NX || (n && !x))
        return fmi2Error;
    if (n)
        memcpy(x, s->p.q, NX * sizeof(double));
    return fmi2OK;
}
fmi2Status fmi2GetDerivatives(fmi2Component c, double dx[], size_t n) {
    Instance *s = c;
    if (!me_running(s) || n != NX || (n && !dx))
        return fmi2Error;
    if (!n)
        return fmi2OK;
    if (!s->dirty) {
        memcpy(dx, s->p.h, NX * sizeof(double));
        return fmi2OK;
    }
    /* The integrator usually needs just xdot. Defer other observations. */
    if (s->dirty == 1) {
        double z[LEN(NZ)];
        if (NZ)
            memcpy(z, s->p.z, NZ * sizeof(double));
        if (!evaluate(s, s->p.t, s->p.q, z, s->p.h, 0))
            return fmi2Discard;
        if (NZ)
            memcpy(s->p.z, z, NZ * sizeof(double));
        s->dirty = 2;
    }
    memcpy(dx, s->p.h, NX * sizeof(double));
    return fmi2OK;
}
fmi2Status fmi2GetNominalsOfContinuousStates(fmi2Component c, double x[], size_t n) {
    Instance *s = c;
    if (!me_running(s) || n != NX || (n && !x))
        return fmi2Error;
    for (size_t i = 0; i < n; ++i)
        x[i] = 1.0;
    return fmi2OK;
}
fmi2Status fmi2GetEventIndicators(fmi2Component c, double indicators[], size_t n) {
    Instance *s = c;
    if (!me_running(s) || n != NE || (n && !indicators))
        return fmi2Error;
#if NE > 0
#if NZ > 0
    if (s->dirty == 1 && !current(s))
        return fmi2Discard;
#endif
    const double *args[] = {&s->p.t, s->p.q, s->p.z};
    CALL(ff_events, indicators);
    if (!finitevec(indicators, NE))
        return fmi2Discard;
#endif
    return fmi2OK;
}
#endif
#if FF_CS
fmi2Status fmi2DoStep(fmi2Component c, double t, double dt, fmi2Boolean noRollback) {
    Instance *s = c;
    if (!s || s->type != fmi2CoSimulation || s->mode != 2 || !isfinite(t) || !isfinite(dt) ||
        dt <= 0 || !isfinite(t + dt) || t + dt <= t ||
        fabs(t - s->p.t) > 1e-10 * fmax(1., fabs(t)) ||
        (s->bounded && t + dt > s->stop + 1e-10 * fmax(1., fabs(s->stop))))
        return fmi2Error;
    double count = dt / HMAX;
    if (count > 1e8)
        return fmi2Error;
#if HYBRID
    Point trial = s->p;
    if (!hybrid_advance(s, &trial, t + dt))
        return fmi2Discard;
    s->p = trial;
    s->dirty = 0;
    return fmi2OK;
#endif
    /* Subtracting consecutive communication times can lose low bits. */
    double tol = fmin(1e-9, 8 * DBL_EPSILON * (fabs(t) + dt) / dt);
    int n = (int)fmax(1., ceil(count - tol * count));
    double h = dt / n;
    Point p = s->p;
    int i = 0;
#if FUSED
    if (fabs(h - HMAX) <= tol * HMAX) {
        double now = t;
        const double *args[] = {&now, p.q, p.z};
        double *next = s->qstage;
#if GROUP > 1
        for (; i <= n - GROUP; i += GROUP) {
            now = t + i * h;
#if GUARDED
            double valid;
            CALL(ff_group_ok, &valid);
            if (!valid)
                break;
#endif
            CALL(ff_group, next);
            if (!finitevec(next, NX))
                return fmi2Discard;
            memcpy(p.q, next, NX * sizeof(double));
        }
#endif
        for (; i < n; i++) {
            now = t + i * h;
            CALL(ff_advance, next);
            if (!finitevec(next, NX))
                return fmi2Discard;
            memcpy(p.q, next, NX * sizeof(double));
        }
    }
#endif
#if NZ > 0
    /* The previous point is immutable until a full interval succeeds.
       Retry only a failed algebraic solve, never a violated assertion. */
    for (int level = 0;; level++) {
        s->newton_failed = 0;
        for (; i < n; i++)
            if (!step(s, &p, t + i * h, h))
                break;
        p.t = t + dt;
        if (i == n && refresh(s, &p))
            break;
        if (!s->newton_failed || level >= 3 || n > 50000000)
            return fmi2Discard;
        n *= 2;
        h = dt / n;
        i = 0;
        p = s->p;
    }
#else
    for (; i < n; i++)
        if (!step(s, &p, t + i * h, h))
            return fmi2Discard;
    p.t = t + dt;
    if (!refresh(s, &p))
        return fmi2Discard;
#endif
    s->p = p;
    return fmi2OK;
}
#endif
fmi2Status fmi2GetReal(fmi2Component c, const fmi2ValueReference vr[], size_t n, double v[]) {
    Instance *s = c;
    if (!s || (n && (!vr || !v)))
        return fmi2Error;
    if (!current(s))
        return fmi2Error;
    for (size_t i = 0; i < n; i++) {
#if HYBRID
        if (vr[i] >= NV || kinds[vr[i]] != 0)
            return fmi2Error;
#endif
        if (vr[i] >= NV)
            return fmi2Error;
        v[i] = vr[i] < NQ ? s->p.q[vr[i]] : s->p.h[vr[i] - NQ];
    }
    return fmi2OK;
}
fmi2Status fmi2SetReal(fmi2Component c, const fmi2ValueReference vr[], size_t n,
                       const double v[]) {
    Instance *s = c;
    if (!s || s->mode > 2 || (n && (!vr || !v)))
        return fmi2Error;
    Point p = s->p;
    for (size_t i = 0; i < n; i++) {
#if HYBRID
        if (vr[i] >= NV || kinds[vr[i]] != 0 || held[vr[i]])
            return fmi2Error;
#endif
        if (vr[i] < NX || vr[i] >= NQ || !isfinite(v[i]))
            return fmi2Error;
        p.q[vr[i]] = v[i];
    }
    if (s->type == fmi2ModelExchange)
        s->dirty = 1;
    else if (s->mode == 2 && !refresh(s, &p))
        return fmi2Error;
    s->p = p;
    return fmi2OK;
}
fmi2Status fmi2GetDirectionalDerivative(fmi2Component c, const fmi2ValueReference out[],
                                        size_t no, const fmi2ValueReference in[], size_t ni,
                                        const double seed[], double result[]) {
    Instance *s = c;
    if (!s || (ni && (!in || !seed)) || (no && (!out || !result)))
        return fmi2Error;
    if (!current(s))
        return fmi2Error;
    double dq[LEN(NQ)] = {0}, dz[LEN(NZ)] = {0}, dh[LEN(NH)];
    const double *args[] = {&s->p.t, s->p.q, s->p.z, dq, dz};
    for (size_t j = 0; j < ni; j++) {
#if HYBRID
        if (in[j] >= NQ || kinds[in[j]] || held[in[j]])
            return fmi2Error;
#endif
        if (in[j] >= NQ || !isfinite(seed[j]))
            return fmi2Error;
        dq[in[j]] += seed[j];
    }
#if NZ > 0
    CALL(ff_jz, s->J);
    CALL(ff_gdir, dz);
    for (int j = 0; j < NZ; j++)
        dz[j] = -dz[j];
    if (!solve(s->J, dz))
        return fmi2Error;
#endif
    CALL(ff_hdir, dh);
    for (size_t j = 0; j < no; j++) {
#if HYBRID
        if (out[j] >= NV || kinds[out[j]])
            return fmi2Error;
#endif
        if (out[j] >= NV)
            return fmi2Error;
        result[j] = out[j] < NQ ? dq[out[j]] : dh[out[j] - NQ];
        if (!isfinite(result[j]))
            return fmi2Error;
    }
    return fmi2OK;
}
FMI2_Export double ffMaxResidual(fmi2Component c) {
    Instance *s = c;
    if (!s || !current(s))
        return NAN;
    double r[LEN(NR)];
    const double *args[] = {&s->p.t, s->p.q, s->p.z};
    CALL(ff_audit, r);
    return norminf(r, NR);
}
fmi2Status fmi2GetFMUstate(fmi2Component c, fmi2FMUstate *state) {
    Instance *s = c;
    if (!s || s->mode != 2 || !state)
        return fmi2Error;
    if (!*state)
        *state = calloc(1, sizeof(Snapshot));
    Snapshot *v = *state;
    if (!v || (v->owner && v->owner != s))
        return fmi2Error;
    v->owner = s;
    v->p = s->p;
    v->event_mode = s->event_mode;
    v->dirty = s->dirty;
    return fmi2OK;
}
fmi2Status fmi2SetFMUstate(fmi2Component c, fmi2FMUstate state) {
    Snapshot *v = state;
    Instance *s = c;
    if (!s || !v || s->mode != 2 || v->owner != s)
        return fmi2Error;
    s->p = v->p;
    s->event_mode = v->event_mode;
    s->dirty = v->dirty;
    return fmi2OK;
}
fmi2Status fmi2FreeFMUstate(fmi2Component c, fmi2FMUstate *state) {
    if (!state || (*state && ((Snapshot *)*state)->owner != c))
        return fmi2Error;
    free(*state);
    *state = NULL;
    return fmi2OK;
}
#if FF_CS
fmi2Status fmi2GetRealStatus(fmi2Component c, fmi2StatusKind k, double *v) {
    if (!c || k != fmi2LastSuccessfulTime || !v)
        return fmi2Discard;
    *v = ((Instance *)c)->p.t;
    return fmi2OK;
}
fmi2Status fmi2GetBooleanStatus(fmi2Component c, fmi2StatusKind k, fmi2Boolean *v) {
    if (!c || k != fmi2Terminated || !v)
        return fmi2Discard;
    *v = ((Instance *)c)->mode == 3;
    return fmi2OK;
}
#endif
#define EMPTY(T)                                                                              \
    fmi2Status fmi2Get##T(fmi2Component c, const fmi2ValueReference r[], size_t n,            \
                          fmi2##T v[]) {                                                      \
        return n ? fmi2Error : fmi2OK;                                                        \
    }                                                                                         \
    fmi2Status fmi2Set##T(fmi2Component c, const fmi2ValueReference r[], size_t n,            \
                          const fmi2##T v[]) {                                                \
        return n ? fmi2Error : fmi2OK;                                                        \
    }
#if HYBRID
static fmi2Status typed_data(Instance *s, const fmi2ValueReference vr[], size_t n, int *values,
                             const int *input, int kind, int write) {
    if (!s || s->mode > 2 || (n && (!vr || (write ? !input : !values))))
        return fmi2Error;
    if (!write && !current(s))
        return fmi2Error;
    Point p = s->p;
    for (size_t i = 0; i < n; i++) {
        unsigned j = vr[i];
        if (j >= NV || kinds[j] != kind)
            return fmi2Error;
        if (write) {
            if (j < NX || j >= NQ || held[j] || !valid_value(j, input[i]))
                return fmi2Error;
            p.q[j] = input[i];
        } else {
            double x = j < NQ ? p.q[j] : p.h[j - NQ];
            if (!valid_value(j, x))
                return fmi2Error;
            values[i] = (int)x;
        }
    }
    if (write) {
        s->p = p;
        s->dirty = 1;
    }
    return fmi2OK;
}
#define TYPED(T, K)                                                                           \
    fmi2Status fmi2Get##T(fmi2Component c, const fmi2ValueReference v[], size_t n,            \
                          fmi2##T a[]) {                                                      \
        return typed_data(c, v, n, a, NULL, K, 0);                                            \
    }                                                                                         \
    fmi2Status fmi2Set##T(fmi2Component c, const fmi2ValueReference v[], size_t n,            \
                          const fmi2##T a[]) {                                                \
        return typed_data(c, v, n, NULL, a, K, 1);                                            \
    }
TYPED(Integer, 1)
TYPED(Boolean, 2)
#else
EMPTY(Integer)
EMPTY(Boolean)
#endif

EMPTY(String)
#define UNSUP(name, ...)                                                                      \
    fmi2Status fmi2##name(fmi2Component c, __VA_ARGS__) { return fmi2Error; }
UNSUP(SerializedFMUstateSize, fmi2FMUstate state, size_t *size)
UNSUP(SerializeFMUstate, fmi2FMUstate state, fmi2Byte data[], size_t size)
UNSUP(DeSerializeFMUstate, const fmi2Byte data[], size_t size, fmi2FMUstate *state)
#if FF_CS
UNSUP(SetRealInputDerivatives, const fmi2ValueReference r[], size_t n, const int order[],
      const double v[])
UNSUP(GetRealOutputDerivatives, const fmi2ValueReference r[], size_t n, const int order[],
      double v[])
UNSUP(GetStatus, fmi2StatusKind k, fmi2Status *v)
UNSUP(GetIntegerStatus, fmi2StatusKind k, fmi2Integer *v)
UNSUP(GetStringStatus, fmi2StatusKind k, fmi2String *v)
fmi2Status fmi2CancelStep(fmi2Component c) { return fmi2Error; }

#endif
