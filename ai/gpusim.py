"""Solo driving on the GPU (user: "would training run quicker if we utilised my
GPU as well?").

A copy of evolve.PackRun -- a whole population driving the track alone, as
ghosts -- that runs every driver in its own CUDA thread (Numba).  It mirrors,
step for step, sim/car.py (Car.step), sim/world.py (step, _relocate,
_collide_wall, _update_checkpoints), sim/track.py (nearest_index, frenet,
surface_at), ai/brain.py (observe, pace_inputs, Population.act), ai/hands.py
and evolve._Progress, in float64.

It is not bit-identical to the Python sim: the GPU's sin/cos/tanh/pow can
differ from the CPU's in the last bit and the network sums in another order,
and a car on the limit amplifies that, so after a few seconds single cars
drift apart.  tests/test_gpusim.py checks the two agree tick for tick at the
start and statistically over whole drives.

`run_solo(...)` returns what evolve.test_solo returns.  evolve uses it for
solo drives when NARMING_GPU=1 is set (see evolve._job) and a CUDA GPU is
there; everything else (races, the game) stays on the CPU.

Windows stops a GPU call that runs for more than about 2 s (TDR), so a drive
runs in chunks of CHUNK_TICKS, with all state kept on the GPU between them.
"""
from __future__ import annotations

import math

import numpy as np

from sim import cartraits, tuning
from sim.track import GRASS

from . import brain as B

CHUNK_TICKS = 240             # 2 s of sim per GPU call
MAX_LAPS = 96
HIST = 256                    # pace samples kept (5 s at 30 decisions/s is about 150)
MAXN = 128                    # widest layer (inputs + memory)
THREADS = 32

# ---------------------------------------------------------------- layouts

PARAMS = ("accel", "top_speed", "brake_decel", "reverse_accel", "reverse_speed", "rolling_friction", "drag",
          "grip", "throttle_grip_loss", "brake_grip_loss", "scrub", "brake_circle", "throttle_circle",
          "front_limit", "yaw_lag", "balance", "brake_transfer", "lock_ratio", "weight_transfer",
          "lateral_transfer", "load_sensitivity", "suspension_lag", "steer_rate_low", "steer_rate_high",
          "steer_full_speed", "slide_threshold", "dirty_air", "tyre_wear", "radius", "mass")
(P_ACCEL, P_TOP, P_BRAKE, P_REV_ACCEL, P_REV_SPEED, P_ROLL, P_DRAG, P_GRIP, P_TGL, P_BGL, P_SCRUB, P_BC, P_TC,
 P_FRONT, P_YAWLAG, P_BAL, P_BT, P_LOCK, P_WT, P_LT, P_LS, P_SUSP, P_SRL, P_SRH, P_SFS, P_SLIDE, P_DIRTY,
 P_WEAR, P_RADIUS, P_MASS) = range(len(PARAMS))

CONSTS = ("DT", "GRASS_GRIP", "GRASS_DRAG", "WALL_RESTITUTION", "WALL_FRICTION", "DAMAGE_MIN_IMPACT",
          "WALL_DAMAGE", "DAMAGE_TOP_SPEED_LOSS", "DAMAGE_ACCEL_LOSS", "DRAFT_TOP_SPEED_GAIN", "DRAFT_ACCEL_GAIN",
          "TYRE_GRIP_LOSS", "LOCKED_DECEL", "LOCKED_STEER", "LOCKED_SIDE_GRIP", "CAR_RESTITUTION", "CAR_DAMAGE",
          "MIN_IMPACT_SPEED", "DRAFT_LENGTH", "DRAFT_MIN_SPEED", "DRAFT_HALF_WIDTH", "DRAFT_SPREAD",
          "TYRE_GRIP_CURVE", "TYRE_WORK_BASE", "TYRE_WORK_FRONT", "TYRE_WORK_SLIDE")
(K_DT, K_GG, K_GD, K_WR, K_WF, K_DMI, K_WD, K_DTSL, K_DAL, K_DTSG, K_DAG, K_TGL, K_LD, K_LST, K_LSG, K_CR, K_CD,
 K_MIS, K_DLEN, K_DMIN, K_DHW, K_DSPR, K_TCURVE, K_WBASE, K_WFRONT, K_WSLIDE) = range(len(CONSTS))
# Traffic inputs handed to observe (what a ghost sees: nobody about)
GHOST_TRAFFIC = ((0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0)
                 + (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0))     # ... then the extra senses (brain.SENSE_NAMES)
N_TRAFFIC = len(GHOST_TRAFFIC)

# float state per car
(F_X, F_Y, F_VX, F_VY, F_HEAD, F_PX, F_PY, F_PH, F_S, F_LAT, F_SPEED, F_FWD, F_SLIP, F_STEER, F_THR, F_BRK,
 F_LAPSTART, F_BEST, F_DAMAGE, F_YAW, F_FUSE, F_RSLIP, F_ALONG, F_ALAT, F_FLOAD, F_RLOAD, F_WEAR, F_DRAFT,
 F_PLAST, F_PTOTAL, F_PBEST, F_TS, F_TP, F_HS, F_HP, F_CS, F_CT, F_CB, F_JIT, F_SLIDE, F_DEC, F_O0, F_O1,
 NF) = range(44)
# int state per car
(I_IDX, I_SURF, I_LOCKED, I_NEXTCP, I_CROSSED, I_LAPS, I_CPS, I_RETIRED, I_PBTICK, I_PACELAPS, I_PACELAST,
 I_HASBEST, I_HHEAD, I_HLEN, I_SEEN, I_WEARN, NI) = range(17)

# brain constants
LOOK_AHEAD = B.LOOK_AHEAD
FAR_AHEAD = B.FAR_AHEAD
CORNER_SCAN = B.CORNER_SCAN
N_IN = B.N_INPUTS
N_ALL = N_IN + B.N_SENSES       # observations are kept this wide; a brain reads as many as it has
T_SENSE = 19                    # where the extra senses sit among the traffic values
OWN_S, OWN_P = B.OWN_HANDS


def available() -> bool:
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:          # no numba-cuda, no driver
        return False


# ------------------------------------------------------------------ kernels

_KERNELS = None
_DEVICE = None


def _device():
    """The device functions shared by solo drives and races (ai/gpurace.py), compiled once per process."""
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    from numba import cuda

    la = LOOK_AHEAD
    fa = FAR_AHEAD
    cs = CORNER_SCAN

    @cuda.jit(device=True, inline=True)
    def fmod_py(a, b):                      # Python's float %
        m = math.fmod(a, b)
        if m != 0.0 and ((b < 0.0) != (m < 0.0)):
            m += b
        return m

    @cuda.jit(device=True, inline=True)
    def imod(a, b):
        r = a % b
        if r < 0:
            r += b
        return r

    @cuda.jit(device=True, inline=True)
    def clampf(v, lo, hi):
        return lo if v < lo else hi if v > hi else v

    @cuda.jit(device=True)
    def nearest(px, py, n, x, y, hint):
        i = imod(hint, n)
        best = (px[i] - x) ** 2 + (py[i] - y) ** 2
        for step in (1, -1):
            moved = False
            for _ in range(n):
                j = imod(i + step, n)
                d2 = (px[j] - x) ** 2 + (py[j] - y) ** 2
                if d2 < best:
                    best = d2
                    i = j
                    moved = True
                else:
                    break
            if moved:
                break
        return i

    @cuda.jit(device=True)
    def relocate(c, F, I, px, py, tx, ty, hw, ds, length, n, hint):
        idx = nearest(px, py, n, F[c, F_X], F[c, F_Y], hint)
        I[c, I_IDX] = idx
        dx = F[c, F_X] - px[idx]
        dy = F[c, F_Y] - py[idx]
        along = dx * tx[idx] + dy * ty[idx]
        F[c, F_LAT] = -dx * ty[idx] + dy * tx[idx]
        F[c, F_S] = fmod_py(idx * ds + along, length)
        I[c, I_SURF] = 0 if abs(F[c, F_LAT]) <= hw[idx] else 1

    @cuda.jit(device=True)
    def refresh_speed(c, F):
        ch = math.cos(F[c, F_HEAD])
        sh = math.sin(F[c, F_HEAD])
        F[c, F_FWD] = F[c, F_VX] * ch + F[c, F_VY] * sh
        F[c, F_SLIP] = abs(-F[c, F_VX] * sh + F[c, F_VY] * ch)
        F[c, F_SPEED] = math.hypot(F[c, F_VX], F[c, F_VY])

    @cuda.jit(device=True)
    def load_grip(load, ls):
        return max(0.0, load) ** ls

    @cuda.jit(device=True)
    def car_step(c, F, I, P, K, steering, throttle, brake, on_grass):
        dt = K[K_DT]
        F[c, F_PX] = F[c, F_X]
        F[c, F_PY] = F[c, F_Y]
        F[c, F_PH] = F[c, F_HEAD]
        F[c, F_STEER] = steering
        F[c, F_THR] = throttle
        F[c, F_BRK] = brake
        ch = math.cos(F[c, F_HEAD])
        sh = math.sin(F[c, F_HEAD])
        vf = F[c, F_VX] * ch + F[c, F_VY] * sh
        avf = abs(vf)
        tyres = 1.0
        draft = F[c, F_DRAFT]
        if P[P_DIRTY] != 0.0 and draft != 0.0:
            tyres -= P[P_DIRTY] * draft * min(1.0, avf / P[P_TOP]) ** 2
        if P[P_WEAR] != 0.0:
            worn = F[c, F_WEAR] if K[K_TCURVE] == 1.0 else F[c, F_WEAR] ** K[K_TCURVE]
            tyres *= 1.0 - K[K_TGL] * worn
        limit = 0.0
        locked = False
        if P[P_LOCK] > 0.0:
            limit = P[P_LOCK] * P[P_GRIP] * tyres
            if P[P_WT] > 0.0:
                limit *= load_grip(F[c, F_FLOAD], P[P_LS])
            turning = min(1.0, abs(F[c, F_ALAT]) / P[P_GRIP])
            limit *= math.sqrt(max(0.1, 1.0 - turning * turning))
            if on_grass:
                limit *= K[K_GG]
            locked = brake > 0.0 and vf > 3.0 and brake * P[P_BRAKE] > limit
        I[c, I_LOCKED] = 1 if locked else 0

        authority = min(avf / P[P_SFS], 1.0)
        blend = min(avf / P[P_TOP], 1.0)
        rate = P[P_SRL] + (P[P_SRH] - P[P_SRL]) * blend
        direction = 1.0 if vf >= 0.0 else -1.0
        omega = steering * rate * authority * direction
        if locked:
            omega *= K[K_LST]
        two_grip = P[P_FRONT] > 0.0
        if two_grip:
            front = P[P_GRIP] * tyres * P[P_FRONT] * (1.0 + 0.15 * P[P_BAL]) * load_grip(F[c, F_FLOAD], P[P_LS])
            front *= math.sqrt(max(0.0, 1.0 - (P[P_BC] * brake) ** 2))
            if on_grass:
                front *= K[K_GG]
            demand = avf * abs(omega)
            F[c, F_FUSE] = demand / front if front > 0.0 else 0.0
            if demand > front and front > 0.0:
                omega *= front / demand
        if P[P_YAWLAG] > 0.0:
            tau = P[P_YAWLAG] * (1.0 + 2.0 * F[c, F_RSLIP])
            F[c, F_YAW] += (omega - F[c, F_YAW]) * min(1.0, dt / tau)
            omega = F[c, F_YAW]
        else:
            F[c, F_YAW] = omega
        F[c, F_HEAD] += omega * dt

        ch = math.cos(F[c, F_HEAD])
        sh = math.sin(F[c, F_HEAD])
        vf = F[c, F_VX] * ch + F[c, F_VY] * sh
        vl = -F[c, F_VX] * sh + F[c, F_VY] * ch

        damage = F[c, F_DAMAGE]
        top = (P[P_TOP] * (1.0 - K[K_DTSL] * damage) * (1.0 + K[K_DTSG] * draft))
        accel = (P[P_ACCEL] * (1.0 - K[K_DAL] * damage) * (1.0 + K[K_DAG] * draft))
        if throttle > 0.0:
            if vf < top:
                vf += throttle * accel * (1.0 - max(vf, 0.0) / top) ** 0.5 * dt
        if brake > 0.0:
            if locked:
                vf = max(vf - K[K_LD] * limit * dt, 0.0)
            elif vf > 0.3:
                vf = max(vf - brake * P[P_BRAKE] * dt, 0.0)
            elif throttle == 0.0 and vf > -P[P_REV_SPEED]:
                vf -= brake * P[P_REV_ACCEL] * dt

        resist = (P[P_ROLL] + P[P_DRAG] * vf * vf) * dt
        if vf > resist:
            vf -= resist
        elif vf < -resist:
            vf += resist
        else:
            vf = 0.0

        if two_grip:
            used = (P[P_TC] * throttle) ** 2
            grip = P[P_GRIP] * (1.0 - 0.15 * P[P_BAL]) * math.sqrt(max(0.0, 1.0 - used))
            if P[P_WT] > 0.0:
                grip *= load_grip(F[c, F_RLOAD], P[P_LS])
            else:
                grip *= 1.0 - P[P_BT] * brake
        elif P[P_BC] != 0.0 or P[P_TC] != 0.0:
            used = (P[P_BC] * brake) ** 2 + (P[P_TC] * throttle) ** 2
            grip = P[P_GRIP] * math.sqrt(max(0.0, 1.0 - used))
        else:
            grip = P[P_GRIP] * (1.0 - P[P_TGL] * throttle) * (1.0 - P[P_BGL] * brake)
        grip *= tyres
        if on_grass:
            grip *= K[K_GG]
        if locked:
            grip *= K[K_LSG]
        max_cancel = grip * dt
        if vl > max_cancel:
            vl -= max_cancel
        elif vl < -max_cancel:
            vl += max_cancel
        else:
            vl = 0.0

        if P[P_SCRUB] != 0.0 and vf > 0.0:
            vf = max(0.0, vf - P[P_SCRUB] * abs(vl) * dt)

        vx = vf * ch - vl * sh
        vy = vf * sh + vl * ch
        if on_grass:
            keep = max(0.0, 1.0 - K[K_GD] * dt)
            vx *= keep
            vy *= keep
            vl *= keep
            vf *= keep
        F[c, F_VX] = vx
        F[c, F_VY] = vy
        F[c, F_X] += vx * dt
        F[c, F_Y] += vy * dt

        if P[P_WT] > 0.0 or P[P_LT] > 0.0:
            a_long = max(-80.0, min(80.0, (vf - F[c, F_FWD]) / dt))
            a_lat = vf * omega
            k = min(1.0, dt / P[P_SUSP]) if P[P_SUSP] > 0.0 else 1.0
            F[c, F_ALONG] += (a_long - F[c, F_ALONG]) * k
            F[c, F_ALAT] += (a_lat - F[c, F_ALAT]) * k
            shift = P[P_WT] * F[c, F_ALONG] / P[P_GRIP]
            shift = max(-0.6, min(0.6, shift))
            side = 1.0 - P[P_LT] * min(1.0, (F[c, F_ALAT] / P[P_GRIP]) ** 2)
            F[c, F_FLOAD] = (1.0 - shift) * side
            F[c, F_RLOAD] = (1.0 + shift) * side
        F[c, F_FWD] = vf
        F[c, F_SLIP] = abs(vl)
        F[c, F_RSLIP] = min(1.0, abs(vl) / 6.0)
        F[c, F_SPEED] = math.hypot(vx, vy)
        if P[P_WEAR] != 0.0 and avf > 1.0:
            work = (K[K_WBASE] + K[K_WFRONT] * min(1.5, F[c, F_FUSE]) + K[K_WSLIDE] * F[c, F_RSLIP]
                    + 2.0 * (1.0 if locked else 0.0)
                    + (0.5 * draft if P[P_DIRTY] != 0.0 else 0.0))
            F[c, F_WEAR] = min(1.0, F[c, F_WEAR] + P[P_WEAR] * work * dt)

    @cuda.jit(device=True)
    def collide_wall(c, F, I, P, K, px, py, tx, ty, hw, lim, ds, length, n):
        idx = I[c, I_IDX]
        room = lim[idx] - P[P_RADIUS]
        lat = F[c, F_LAT]
        if -room <= lat and lat <= room:
            return 0.0
        side = 1.0 if lat > 0.0 else -1.0
        nx = ty[idx] * side
        ny = -tx[idx] * side
        over = abs(lat) - room
        F[c, F_X] += nx * over
        F[c, F_Y] += ny * over
        vn = F[c, F_VX] * nx + F[c, F_VY] * ny
        impact = 0.0
        if vn < 0.0:
            impact = -vn
            ttx = -ny
            tty = nx
            vt = F[c, F_VX] * ttx + F[c, F_VY] * tty
            bounce = -vn * K[K_WR]
            scrub = K[K_WF] * (bounce - vn)
            if vt > scrub:
                vt -= scrub
            elif vt < -scrub:
                vt += scrub
            else:
                vt = 0.0
            F[c, F_VX] = nx * bounce + ttx * vt
            F[c, F_VY] = ny * bounce + tty * vt
            refresh_speed(c, F)
            amount = K[K_WD] * (-vn - K[K_DMI])
            if amount > 0.0:
                F[c, F_DAMAGE] = min(1.0, F[c, F_DAMAGE] + amount)
        relocate(c, F, I, px, py, tx, ty, hw, ds, length, n, idx)
        return impact

    @cuda.jit(device=True)
    def checkpoints(c, F, I, P, K, cp, ncp, tick, lap_times, lap_wear):
        g = I[c, I_NEXTCP]
        ax = cp[g, 0]
        ay = cp[g, 1]
        bx = cp[g, 2]
        by = cp[g, 3]
        gtx = cp[g, 4]
        gty = cp[g, 5]
        mx = F[c, F_X] - F[c, F_PX]
        my = F[c, F_Y] - F[c, F_PY]
        if mx * gtx + my * gty <= 0.0:
            return
        gx = bx - ax
        gy = by - ay
        denom = mx * gy - my * gx
        if denom == 0.0:
            return
        t = ((ax - F[c, F_PX]) * gy - (ay - F[c, F_PY]) * gx) / denom
        u = ((ax - F[c, F_PX]) * my - (ay - F[c, F_PY]) * mx) / denom
        if not (0.0 <= t and t < 1.0 and 0.0 <= u and u <= 1.0):
            return
        I[c, I_NEXTCP] = (g + 1) % ncp
        I[c, I_CPS] += 1
        if g != 0:
            return
        if P[P_WEAR] != 0.0:
            w = I[c, I_WEARN]
            if w < MAX_LAPS + 1:
                lap_wear[c, w] = F[c, F_WEAR]
            I[c, I_WEARN] = w + 1
        if I[c, I_CROSSED] == 0:
            I[c, I_CROSSED] = 1
            return
        now = (tick - 1 + t) * K[K_DT]
        lap_time = now - F[c, F_LAPSTART]
        F[c, F_LAPSTART] = now
        k = I[c, I_LAPS]
        if k < MAX_LAPS:
            lap_times[c, k] = lap_time
        I[c, I_LAPS] = k + 1
        if F[c, F_BEST] < 0.0 or lap_time < F[c, F_BEST]:
            F[c, F_BEST] = lap_time

    @cuda.jit(device=True)
    def pace(c, F, I, lap_times, bins, best, hist_t, hist_d, now, npb, out):
        out[0] = 0.0
        out[1] = 0.0
        if I[c, I_CROSSED] == 0 or I[c, I_RETIRED] != 0:
            return
        done = I[c, I_LAPS]
        if done != I[c, I_PACELAPS]:
            pl = I[c, I_PACELAPS]
            if pl >= 0 and done > pl and F[c, F_BEST] >= 0.0 and done - 1 < MAX_LAPS:
                if abs(lap_times[c, done - 1] - F[c, F_BEST]) < 1e-9:
                    filled = 0
                    for k in range(npb):
                        if not math.isnan(bins[c, k]):
                            filled += 1
                    if filled >= 0.9 * npb:
                        for k in range(npb):
                            best[c, k] = bins[c, k]
                        I[c, I_HASBEST] = 1
            I[c, I_PACELAPS] = done
            for k in range(npb):
                bins[c, k] = math.nan
            I[c, I_HLEN] = 0
            I[c, I_HHEAD] = 0
            I[c, I_PACELAST] = -1
        t = now - F[c, F_LAPSTART]
        b = min(npb - 1, int(F[c, F_S] / 2.0))
        last = I[c, I_PACELAST]
        if last >= 0 and b > last + 1 and not math.isnan(bins[c, last]):
            t0 = bins[c, last]
            for k in range(last + 1, b):
                bins[c, k] = t0 + (t - t0) * (k - last) / (b - last)
        if b >= last and math.isnan(bins[c, b]):
            bins[c, b] = t
        if b >= last:
            I[c, I_PACELAST] = b
        if I[c, I_HASBEST] == 0 or math.isnan(best[c, b]):
            return
        delta = t - best[c, b]
        head = I[c, I_HHEAD]
        ln = I[c, I_HLEN]
        if ln < HIST:
            pos = (head + ln) % HIST
            hist_t[c, pos] = now
            hist_d[c, pos] = delta
            ln += 1
        else:                                  # full (never at 30 decisions/s): drop the oldest
            hist_t[c, head] = now
            hist_d[c, head] = delta
            head = (head + 1) % HIST
        while ln > 2 and hist_t[c, (head + 1) % HIST] <= now - 5.0:
            head = (head + 1) % HIST
            ln -= 1
        I[c, I_HHEAD] = head
        I[c, I_HLEN] = ln
        t_old = hist_t[c, head]
        d_old = hist_d[c, head]
        rate = (delta - d_old) / (now - t_old) if now - t_old > 0.5 else 0.0
        out[0] = max(-1.0, min(1.0, rate / 0.15))
        out[1] = max(-1.0, min(1.0, delta / 2.0))

    @cuda.jit(device=True)
    def observe(c, F, I, P, K, TR, TRAITS, px, hw, lim, curv, theading, ioff, icurv, cof, cexit, notes, has_notes,
                n, ds, length, tick, end_tick, lap_times, bins, best, hist_t, hist_d, npb, obs, tr):
        idx = I[c, I_IDX]
        h = hw[idx]
        herr = fmod_py(F[c, F_HEAD] - theading[idx] + math.pi, 2.0 * math.pi) - math.pi
        ch = math.cos(F[c, F_HEAD])
        sh = math.sin(F[c, F_HEAD])
        vx = F[c, F_VX]
        vy = F[c, F_VY]
        lat = F[c, F_LAT]
        obs[0] = (vx * ch + vy * sh) / 32.0
        obs[1] = (-vx * sh + vy * ch) / 10.0
        obs[2] = lat / h
        obs[3] = herr
        k = 4
        for d in la:
            obs[k] = curv[(idx + int(d / ds)) % n] * 8.0
            k += 1
        straight = 70.0
        step = max(1, int(2.0 / ds))
        for kk in range(0, int(70.0 / ds), step):
            if abs(curv[(idx + kk) % n]) > 0.035:
                straight = kk * ds
                break
        obs[k] = h / 6.0
        obs[k + 1] = straight / 70.0
        obs[k + 2] = F[c, F_DAMAGE]
        obs[k + 3] = F[c, F_DRAFT]
        obs[k + 4] = tr[0]                                 # tow I give
        k += 5
        for j in range(13):                                # ahead1, ahead2, behind, left, right
            obs[k + j] = tr[1 + j]
        k += 13
        for d in fa:
            obs[k] = curv[(idx + int(d / ds)) % n] * 8.0
            k += 1
        limit = lim[idx] - P[P_RADIUS]
        obs[k] = min(2.0, (limit + lat) / 6.0)
        obs[k + 1] = min(2.0, (limit - lat) / 6.0)
        obs[k + 2] = tr[14]                                # race place
        obs[k + 3] = max(0.0, 1.0 - tick / end_tick)       # race left (timed drive)
        k += 4
        for j in range(5):
            obs[k] = TRAITS[j]
            k += 1
        hn = has_notes[c] != 0
        # line_at(idx), line 12 ahead, line 30 ahead
        for j in range(3):
            kk = idx
            if j == 1:
                kk = (idx + int(12.0 / ds)) % n
            elif j == 2:
                kk = (idx + int(30.0 / ds)) % n
            off = ioff[kk]
            if hn:
                room = hw[kk] - 1.0
                off = max(-room, min(room, off + 0.5 * notes[c, cof[kk], 1] * hw[kk]))
            obs[k] = max(-2.0, min(2.0, (off - lat) / hw[kk]))
            k += 1
        vf = max(0.0, (vx * ch + vy * sh))
        grip = P[P_GRIP] * 0.9
        decel = P[P_BRAKE] * 0.6
        allowed = 1e9
        slowest = 1e9
        where = cs[len(cs) - 1]
        for d in cs:
            kk = (idx + int(d / ds)) % n
            kappa = icurv[kk]
            safe = math.sqrt(grip / kappa) if kappa > 1e-4 else 60.0
            if hn:
                safe *= 1.0 + 0.25 * notes[c, cof[kk], 0]
            if safe < slowest:
                slowest = safe
                where = d
            allowed = min(allowed, math.sqrt(safe * safe + 2.0 * decel * d))
        margin = vf / allowed - 1.0
        if hn and cexit[idx] != 0:
            margin -= 0.5 * notes[c, cof[idx], 2]
        obs[k] = max(-1.0, min(1.0, margin))
        obs[k + 1] = min(1.5, slowest / 32.0)
        obs[k + 2] = where / cs[len(cs) - 1]
        obs[k + 3] = min(2.0, vf * vf * icurv[idx] / grip)
        obs[k + 4] = max(-2.0, min(2.0, F[c, F_YAW] / 3.0))
        obs[k + 5] = min(2.0, F[c, F_FUSE])
        obs[k + 6] = F[c, F_RSLIP]
        obs[k + 7] = P[P_BAL]
        obs[k + 8] = F[c, F_FLOAD] - 1.0
        obs[k + 9] = F[c, F_RLOAD] - 1.0
        edge = hw[idx]
        verge = max(1e-6, lim[idx] - edge)
        obs[k + 10] = min(1.0, max(0.0, (abs(lat) - edge) / verge))
        obs[k + 11] = K[K_GG] if I[c, I_SURF] == 1 else 1.0
        obs[k + 12] = max(-1.0, min(2.0, (edge + lat) / 6.0))
        obs[k + 13] = max(-1.0, min(2.0, (edge - lat) / 6.0))
        obs[k + 14] = tr[15]                               # lanes
        obs[k + 15] = tr[16]
        obs[k + 16] = tr[17]                               # ahead3
        obs[k + 17] = tr[18]
        obs[k + 18] = F[c, F_STEER]
        obs[k + 19] = F[c, F_THR] - F[c, F_BRK]
        obs[k + 20] = min(1.0, F[c, F_WEAR])
        k += 21
        pout = cuda.local.array(2, np.float64)
        pace(c, F, I, lap_times, bins, best, hist_t, hist_d, tick * K[K_DT], npb, pout)
        obs[k] = pout[0]
        obs[k + 1] = pout[1]
        for j in range(N_ALL - N_IN):                      # the extra senses (read only by brains with them)
            obs[N_IN + j] = tr[T_SENSE + j]

    @cuda.jit(device=True)
    def network(W, row, sizes, x, y, memory, mrow, mem_size, n_in):
        """x[:n_in] = inputs -> x[:2] = controls; memory row `mrow` read and written."""
        nl = sizes.shape[0] - 1
        for j in range(mem_size):
            x[n_in + j] = memory[mrow, j]
        off = 0
        for L in range(nl):
            ni = sizes[L]
            no = sizes[L + 1]
            for o in range(no):
                acc = 0.0
                base = off + o * ni
                for i in range(ni):
                    acc += W[row, base + i] * x[i]
                y[o] = acc
            off += no * ni
            for o in range(no):
                y[o] = math.tanh(y[o] + W[row, off + o])
            off += no
            for o in range(no):
                x[o] = y[o]
        for j in range(mem_size):
            memory[mrow, j] = x[2 + j]

    from types import SimpleNamespace
    _DEVICE = SimpleNamespace(fmod_py=fmod_py, imod=imod, clampf=clampf, nearest=nearest, relocate=relocate,
                              refresh_speed=refresh_speed, load_grip=load_grip, car_step=car_step,
                              collide_wall=collide_wall, checkpoints=checkpoints, pace=pace, observe=observe,
                              network=network)
    return _DEVICE


def _build():
    """Compile the solo kernel (once per process)."""
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    from numba import cuda
    D = _device()
    clampf, car_step, relocate, collide_wall, checkpoints, observe, network = (
        D.clampf, D.car_step, D.relocate, D.collide_wall, D.checkpoints, D.observe, D.network)
    ghost = GHOST_TRAFFIC

    @cuda.jit(cache=True)
    def drive(t0, t1, total_ticks, F, I, P, K, TR, TRAITS, px, py, tx, ty, hw, lim, curv, theading, ioff, icurv,
              cof, cexit, cp, notes, has_notes, W, sizes, mem_size, hands_on, limits_on, lag, steer_step,
              pedal_step, seen, memory, lap_times, lap_wear, bins, best, hist_t, hist_d, npb, stall_ticks, dbg,
              dbg_n):
        c = cuda.grid(1)
        if c >= F.shape[0]:
            return
        n = px.shape[0]
        ds = TR[0]
        length = TR[1]
        ncp = cp.shape[0]
        half = length / 2.0
        obs = cuda.local.array(MAXN, np.float64)
        x = cuda.local.array(MAXN, np.float64)
        y = cuda.local.array(MAXN, np.float64)
        tr = cuda.local.array(N_TRAFFIC, np.float64)
        for j in range(N_TRAFFIC):
            tr[j] = ghost[j]
        for tick in range(t0, t1):
            if tick % 4 == 0:
                # progress.update(retire=True)
                if I[c, I_RETIRED] == 0:
                    d = F[c, F_S] - F[c, F_PLAST]
                    if d > half:
                        d -= length
                    elif d < -half:
                        d += length
                    F[c, F_PLAST] = F[c, F_S]
                    F[c, F_PTOTAL] += d
                    if F[c, F_PTOTAL] > F[c, F_PBEST] + 1.0:
                        F[c, F_PBEST] = F[c, F_PTOTAL]
                        I[c, I_PBTICK] = tick
                    elif tick - I[c, I_PBTICK] > stall_ticks:
                        I[c, I_RETIRED] = 1
                live = I[c, I_RETIRED] == 0
                if live:
                    observe(c, F, I, P, K, TR, TRAITS, px, hw, lim, curv, theading, ioff, icurv, cof, cexit,
                            notes, has_notes, n, ds, length, tick, total_ticks, lap_times, bins, best, hist_t,
                            hist_d, npb, obs, tr)
                else:
                    for j in range(N_ALL):
                        obs[j] = 0.0
                if c == 0 and tick // 4 < dbg_n:
                    for j in range(N_IN):
                        dbg[tick // 4, j] = obs[j]
                if hands_on:
                    # hands.see: keep the last lag+1 observations, give the oldest with its own hands now
                    cnt = I[c, I_SEEN]
                    if cnt < lag + 1:
                        for j in range(N_ALL):
                            seen[c, cnt, j] = obs[j]
                        cnt += 1
                        I[c, I_SEEN] = cnt
                    else:
                        for r in range(lag):
                            for j in range(N_ALL):
                                seen[c, r, j] = seen[c, r + 1, j]
                        for j in range(N_ALL):
                            seen[c, lag, j] = obs[j]
                    s_now = obs[OWN_S]
                    p_now = obs[OWN_P]
                    for j in range(N_ALL):
                        obs[j] = seen[c, 0, j]
                    obs[OWN_S] = s_now
                    obs[OWN_P] = p_now
                # the network
                for j in range(N_ALL):
                    x[j] = obs[j]
                network(W, c, sizes, x, y, memory, c, mem_size, sizes[0] - mem_size)
                o0 = x[0]
                o1 = x[1]
                if tick > 0:
                    if live:
                        F[c, F_JIT] += abs(o0 - F[c, F_O0]) + abs(o1 - F[c, F_O1])
                        if F[c, F_SLIP] > 3.0:
                            F[c, F_SLIDE] += 1.0
                        F[c, F_DEC] += 1.0
                F[c, F_O0] = o0
                F[c, F_O1] = o1
                F[c, F_TS] = o0
                F[c, F_TP] = o1
                F[c, F_CS] = o0
                if o1 >= 0.0:
                    F[c, F_CT] = o1
                    F[c, F_CB] = 0.0
                else:
                    F[c, F_CT] = 0.0
                    F[c, F_CB] = -o1
            if hands_on:
                ts = F[c, F_TS]
                tp = F[c, F_TP]
                if limits_on:
                    F[c, F_HS] += max(-steer_step, min(steer_step, ts - F[c, F_HS]))
                    F[c, F_HP] += max(-pedal_step, min(pedal_step, tp - F[c, F_HP]))
                else:
                    F[c, F_HS] = ts
                    F[c, F_HP] = tp
                F[c, F_CS] = F[c, F_HS]
                if F[c, F_HP] >= 0.0:
                    F[c, F_CT] = F[c, F_HP]
                    F[c, F_CB] = 0.0
                else:
                    F[c, F_CT] = 0.0
                    F[c, F_CB] = -F[c, F_HP]
            # world.step
            if I[c, I_RETIRED] == 0:
                st = clampf(F[c, F_CS], -1.0, 1.0)
                th = clampf(F[c, F_CT], 0.0, 1.0)
                br = clampf(F[c, F_CB], 0.0, 1.0)
                car_step(c, F, I, P, K, st, th, br, I[c, I_SURF] == 1)
                relocate(c, F, I, px, py, tx, ty, hw, ds, length, n, I[c, I_IDX])
                collide_wall(c, F, I, P, K, px, py, tx, ty, hw, lim, ds, length, n)
                checkpoints(c, F, I, P, K, cp, ncp, tick + 1, lap_times, lap_wear)
            if tick + 1 >= total_ticks and I[c, I_RETIRED] == 0:
                # progress.update(retire=False) at the end
                d = F[c, F_S] - F[c, F_PLAST]
                if d > half:
                    d -= length
                elif d < -half:
                    d += length
                F[c, F_PLAST] = F[c, F_S]
                F[c, F_PTOTAL] += d

    _KERNELS = drive
    return _KERNELS


# ------------------------------------------------------------------- host

def _track_arrays(track):
    ioff, icurv = track.ideal()
    corners = track.corners()
    cof = np.array(corners["of"], dtype=np.int64)
    cexit = np.array(corners["exit"], dtype=np.int8)
    cp = np.array(track.checkpoints, dtype=np.float64)
    return dict(px=np.array(track._px), py=np.array(track._py), tx=np.array(track._tx), ty=np.array(track._ty),
                hw=np.array(track._hw), lim=np.array(track._lim), curv=np.array(track._curv),
                theading=np.array(track._heading), ioff=np.array(ioff), icurv=np.array(icurv), cof=cof,
                cexit=cexit, cp=cp, TR=np.array([track.ds, track.length]))


def run_solo(weights: np.ndarray, arch: dict, track_name: str, seconds: float | None = None, slot: int = 0,
             damage: float = 0.0, car: dict | None = None, debug_decisions: int = 0, extras: bool = False) -> dict:
    """What evolve.test_solo returns, driven on the GPU.  With `extras` also "lap_wear",
    "retired" and "wear" per driver; with debug_decisions, "obs": car 0's first observations."""
    from numba import cuda

    from sim.world import World

    from . import evolve
    from .hands import effective, lag_decisions

    import warnings
    from numba.core.errors import NumbaPerformanceWarning
    warnings.simplefilter("ignore", NumbaPerformanceWarning)     # small populations use few GPU threads
    drive = _build()
    weights = np.asarray(weights, dtype=np.float64)
    count = len(weights)
    track = evolve.get_track(track_name)
    params = cartraits.params_for(car) if car else None
    # The Python world sets every car up (physics options, rolling start, first relocate): copy that state.
    world = World(track, slots=[slot] * count, ghost=True, laps=10 ** 9, rolling=True, params=[params] * count)
    p0 = world.cars[0].params
    P = np.array([float(getattr(p0, k)) for k in PARAMS])
    K = np.array([float(getattr(tuning, k)) for k in CONSTS])
    TRAITS = np.array([float(v) for v in p0.traits])
    ticks = int((seconds or evolve.SOLO_SECONDS.get(track_name, evolve.DEFAULT_SECONDS)) * tuning.TICK_RATE)

    F = np.zeros((count, NF))
    I = np.zeros((count, NI), dtype=np.int64)
    for c, cr in enumerate(world.cars):
        F[c, F_X], F[c, F_Y], F[c, F_VX], F[c, F_VY], F[c, F_HEAD] = cr.x, cr.y, cr.vx, cr.vy, cr.heading
        F[c, F_PX], F[c, F_PY], F[c, F_PH] = cr.prev_x, cr.prev_y, cr.prev_heading
        F[c, F_S], F[c, F_LAT], F[c, F_SPEED], F[c, F_FWD], F[c, F_SLIP] = cr.s, cr.lateral, cr.speed, cr.forward_speed, cr.slip
        F[c, F_LAPSTART] = cr.lap_start_time
        F[c, F_BEST] = -1.0
        F[c, F_DAMAGE] = damage
        F[c, F_FLOAD] = cr.front_load
        F[c, F_RLOAD] = cr.rear_load
        F[c, F_PLAST] = cr.s
        I[c, I_IDX], I[c, I_SURF], I[c, I_NEXTCP] = cr.idx, cr.surface, cr.next_checkpoint
        I[c, I_PACELAPS] = -1
        I[c, I_PACELAST] = -1

    # The brains: upgraded to the current inputs, flat per driver; notes (own + the track's reference)
    w_net, arch_now = B.upgrade(weights, arch)
    nw = B.n_weights(arch_now)
    W = np.ascontiguousarray(w_net[:, :nw])
    sizes = np.array(B.layer_sizes(arch_now), dtype=np.int64)
    if sizes.max() > MAXN or sizes[0] != B.n_inputs(arch_now) + int(arch_now.get("memory", 0)):
        raise ValueError("network too wide for the GPU kernel")
    mem = int(arch_now.get("memory", 0))
    ref = B.track_reference(track, p0)
    corners = track.corners()["count"]
    notes = np.zeros((count, max(1, corners), 3))
    has = np.zeros(count, dtype=np.int8)
    for c in range(count):
        own = B.notes_for(weights[c], arch, track)
        eff = ref if own is None else (own if ref is None else np.clip(own + ref, -1.5, 1.5))
        if eff is not None:
            notes[c, :len(eff)] = eff
            has[c] = 1

    h = effective(arch)
    hands_on = h is not None
    lag = lag_decisions(h["delay"], B.DECISION_TICKS) if hands_on else 0
    limits_on = bool(hands_on and h["limits"])
    steer_step = h["steer_rate"] * tuning.DT if hands_on else 0.0
    pedal_step = h["pedal_rate"] * tuning.DT if hands_on else 0.0

    npb = max(1, int(track.length / B.PACE_SPACING))
    T = _track_arrays(track)
    d = {k: cuda.to_device(v) for k, v in T.items()}
    dF, dI = cuda.to_device(F), cuda.to_device(I)
    dP, dK, dTR, dTRAITS = (cuda.to_device(a) for a in (P, K, T["TR"], TRAITS))
    dW, dsizes = cuda.to_device(W), cuda.to_device(sizes)
    dnotes, dhas = cuda.to_device(notes), cuda.to_device(has)
    dseen = cuda.to_device(np.zeros((count, lag + 1, N_ALL)))
    dmem = cuda.to_device(np.zeros((count, max(1, mem))))
    dlt = cuda.to_device(np.full((count, MAX_LAPS), np.nan))
    dlw = cuda.to_device(np.full((count, MAX_LAPS + 1), np.nan))
    nanb = np.full((count, npb), np.nan)
    dbins, dbest = cuda.to_device(nanb), cuda.to_device(nanb.copy())
    dht, dhd = cuda.to_device(np.zeros((count, HIST))), cuda.to_device(np.zeros((count, HIST)))
    ddbg = cuda.to_device(np.zeros((max(1, debug_decisions), N_IN)))
    stall = int(evolve.STALL_SECONDS * tuning.TICK_RATE)
    blocks = (count + THREADS - 1) // THREADS
    for t0 in range(0, ticks, CHUNK_TICKS):
        t1 = min(ticks, t0 + CHUNK_TICKS)
        drive[blocks, THREADS](t0, t1, ticks, dF, dI, dP, dK, dTR, dTRAITS, d["px"], d["py"], d["tx"], d["ty"],
                               d["hw"], d["lim"], d["curv"], d["theading"], d["ioff"], d["icurv"], d["cof"],
                               d["cexit"], d["cp"], dnotes, dhas, dW, dsizes, mem, hands_on, limits_on, lag,
                               steer_step, pedal_step, dseen, dmem, dlt, dlw, dbins, dbest, dht, dhd, npb, stall,
                               ddbg, debug_decisions)
    cuda.synchronize()
    F, I = dF.copy_to_host(), dI.copy_to_host()
    lt, lw = dlt.copy_to_host(), dlw.copy_to_host()
    dec = np.maximum(F[:, F_DEC], 1)
    lap_times = [[float(v) for v in lt[c, :min(I[c, I_LAPS], MAX_LAPS)]] for c in range(count)]
    out = {"laps": (F[:, F_PTOTAL] / track.length).tolist(), "damage": (F[:, F_DAMAGE] - damage).tolist(),
           "best_lap": [float(F[c, F_BEST]) if F[c, F_BEST] >= 0.0 else None for c in range(count)],
           "recorded": [], "lap_times": lap_times,
           "jitter": (F[:, F_JIT] / dec).tolist(), "slide": (F[:, F_SLIDE] / dec).tolist(),
           "wear": F[:, F_WEAR].tolist()}                 # as evolve.test_solo (tyre care in training)
    if extras:
        out.update(lap_wear=[[float(v) for v in lw[c, :min(I[c, I_WEARN], MAX_LAPS + 1)]] for c in range(count)],
                   retired=I[:, I_RETIRED].astype(bool).tolist())
    if debug_decisions:
        out["obs"] = ddbg.copy_to_host()
    return out
