"""Races between brains on the GPU (user: "move races to GPU", stage 1).

A copy of evolve.test_race for fields where every rival is a brain (Race
Academy's fixed fields, derby fields of the learner's own bests and partner
files): one race per learner, all at once, one CUDA block per race and one
thread per car.  It mirrors sim/world.py's race step (tow, cars, walls, car
collisions in the same pair order, lap gates), ai/brain.py's traffic inputs,
evolve.RaceStats and lessons.CraftMeter, using the solo kernel's device
functions (ai/gpusim.py) for the car, track, sensors, pace and network.

Races with scripted, wreck or traffic rivals, lessons (a start in trouble),
school races and fields over MAX_CARS stay on the CPU: `supported(scenario)`.

Like the solo drives it is not bit-identical (the GPU's sin/cos/tanh differ in
the last bit), so races agree tick for tick at first and then drift as much as
a Python race does from itself after a tiny nudge (tests/test_gpurace.py).
"""
from __future__ import annotations

import math

import numpy as np

from sim import cartraits, contacts, tuning

from . import brain as B
from . import gpusim as G
from .gpusim import (F_BEST, F_DAMAGE, F_DRAFT, F_WEAR, F_HEAD, F_HP, F_HS, F_LAPSTART, F_LAT, F_PLAST,
                     F_PTOTAL, F_S, F_SLIP,
                     F_BRK, F_SPEED, F_TP, F_TS, F_CS, F_CT, F_CB, F_VX, F_VY, F_X, F_Y, I_CPS, I_IDX, I_NEXTCP,
                     I_PACELAPS, I_PACELAST, I_RETIRED, I_SEEN, I_SURF, MAXN, N_IN, N_TRAFFIC, NF, NI, OWN_P,
                     OWN_S, P_MASS, P_RADIUS, P_SLIDE, K_CR, K_CD, K_MIS, K_DLEN, K_DMIN, K_DHW, K_DSPR)

MAX_CARS = 20          # as many as a race can have (sim.tuning.MAX_RACE_CARS)
MAX_PASSES = 128
SIDES = contacts.CUT_TICKS // contacts.SAMPLE_TICKS + 2     # each car's offsets across, sim/contacts.py
CHUNK_TICKS = 240

# per-race statistics (floats)
(S_FAULT, S_SUFF, S_DRAFTT, S_TICKS, S_MAXGAP, S_LASTLAT, S_OFF, S_SLIDE, S_BLAME, NS) = range(10)
# per-race statistics (ints)
(J_WALLS, J_OVER, J_PASSED, J_ATTACK, J_REACHED, J_NPASS, J_CAUGHT, J_HASLAT, J_LASTDIR, J_N, J_CLOSE, J_TAIL,
 J_DEFEND, J_WEAVES, J_CORNER_N, J_CORNER_TAIL, J_WALL0, J_NEV, NJ) = range(19)


def supported(scenario: dict) -> bool:
    """Whether this race can run on the GPU: every rival a brain (a weight vector), no lesson start."""
    rivals = scenario.get("rivals") or []
    if len(rivals) + 1 > MAX_CARS or not rivals:
        return False
    if any(isinstance(r, str) for r in rivals):
        return False
    if isinstance(scenario.get("rival_hands"), list):        # each rival its own hands: the CPU races
        return False
    return not (scenario.get("start") or scenario.get("school") or scenario.get("lesson") or scenario.get("drill"))


_KERNEL = None
_BLAME_OF = None      # the kernel's fault judge, for its test


def _build():
    global _KERNEL, _BLAME_OF
    if _KERNEL is not None:
        return _KERNEL
    from numba import cuda
    D = G._device()
    fmod_py, clampf, car_step, relocate, collide_wall, checkpoints, observe, network = (
        D.fmod_py, D.clampf, D.car_step, D.relocate, D.collide_wall, D.checkpoints, D.observe, D.network)
    G_refresh = D.refresh_speed
    K_DMI_ = G.K_DMI
    CLEAN = 2 * 120          # evolve.CLEAN_TICKS
    NOSE, SAME, MARGIN = contacts.NOSE_ANGLE, contacts.SAME_TICKS, contacts.SIDE_MARGIN     # sim/contacts.py
    NOSE_SHARE, MOVED_SHARE = contacts.NOSE_SHARE, contacts.MOVED_SHARE
    SIDE_SCALE, CONTACT_S = B.SIDE_CLOSING_SCALE, B.CONTACT_SECONDS
    N_ALL, T_SENSE = G.N_ALL, G.T_SENSE
    CUT, MOVE, EVERY, KEPT = contacts.CUT_TICKS, contacts.CUT_MOVE, contacts.SAMPLE_TICKS, SIDES
    REACH = 6.0              # evolve.REACH_GAP
    REPASS = 5 * 120

    @cuda.jit(device=True)
    def progress_of(c, F, I, length, ncp):
        """World.race_progress."""
        gate_len = length / ncp
        last_gate = (I[c, I_NEXTCP] - 1) % ncp
        if last_gate < 0:
            last_gate += ncp
        into = fmod_py(F[c, F_S] - last_gate * gate_len, length)
        if into > length / 2.0:
            into -= length
        return I[c, I_CPS] * gate_len + min(into, gate_len)

    @cuda.jit(device=True)
    def side_closing(c, o, F, I, tx, ty):
        """brain._side_closing."""
        side = F[o, F_LAT] - F[c, F_LAT]
        if abs(side) < 1e-9:
            return 0.0
        i = I[c, I_IDX]
        mine = -F[c, F_VX] * ty[i] + F[c, F_VY] * tx[i]
        theirs = -F[o, F_VX] * ty[i] + F[o, F_VY] * tx[i]
        value = (mine - theirs) * (1.0 if side > 0.0 else -1.0) / SIDE_SCALE
        return max(-1.5, min(1.5, value))

    @cuda.jit(device=True)
    def traffic(c, k, base, nc, F, I, DSRC, length, ncp, tr, tx, ty):
        """The traffic inputs of brain.observe for car c (index k in its race)."""
        half = length / 2.0
        ag = cuda.local.array(MAX_CARS, np.float64)
        asd = cuda.local.array(MAX_CARS, np.float64)
        acl = cuda.local.array(MAX_CARS, np.float64)
        aid = cuda.local.array(MAX_CARS, np.int64)         # which car each of them is
        bid = -1
        lid = -1
        rid = -1
        na = 0
        giving = 0.0
        hb = False
        bg = 0.0
        bs = 0.0
        bc = 0.0
        hl = False
        ln = 0.0
        la_ = 0.0
        hr = False
        rn = 0.0
        ra = 0.0
        si = F[c, F_S]
        li = F[c, F_LAT]
        vi = F[c, F_SPEED]
        for j in range(nc):
            o = base + j
            if j == k or I[o, I_RETIRED] != 0:
                continue
            if DSRC[o] == k and F[o, F_DRAFT] > giving:
                giving = F[o, F_DRAFT]
            gap = fmod_py(F[o, F_S] - si + half, length) - half
            side = F[o, F_LAT] - li
            if 0.0 < gap and gap < 30.0:
                # insert keeping (gap, side, closing) order
                closing = vi - F[o, F_SPEED]
                m = na
                while m > 0 and (ag[m - 1] > gap or (ag[m - 1] == gap and (asd[m - 1] > side or (
                        asd[m - 1] == side and acl[m - 1] > closing)))):
                    ag[m] = ag[m - 1]
                    asd[m] = asd[m - 1]
                    acl[m] = acl[m - 1]
                    aid[m] = aid[m - 1]
                    m -= 1
                ag[m] = gap
                asd[m] = side
                acl[m] = closing
                aid[m] = o
                na += 1
            elif -15.0 < gap and gap <= 0.0 and (not hb or -gap < bg):
                hb = True
                bg = -gap
                bs = side
                bc = F[o, F_SPEED] - vi
                bid = o
            if abs(gap) < 5.0 and abs(side) < 6.0:
                near = 1.0 - abs(side) / 6.0
                if side < 0.0:
                    if not hl or near > ln:
                        hl = True
                        ln = near
                        la_ = gap / 5.0
                        lid = o
                else:
                    if not hr or near > rn:
                        hr = True
                        rn = near
                        ra = gap / 5.0
                        rid = o
        tr[0] = giving
        for m in range(2):
            if m < na:
                tr[1 + 3 * m] = ag[m] / 30.0
                tr[2 + 3 * m] = asd[m] / 5.0
                tr[3 + 3 * m] = acl[m] / 15.0
            else:
                tr[1 + 3 * m] = 1.0
                tr[2 + 3 * m] = 0.0
                tr[3 + 3 * m] = 0.0
        if hb:
            tr[7] = bg / 15.0
            tr[8] = bs / 5.0
            tr[9] = bc / 15.0
        else:
            tr[7] = 1.0
            tr[8] = 0.0
            tr[9] = 0.0
        tr[10] = ln if hl else 0.0
        tr[11] = la_ if hl else 0.0
        tr[12] = rn if hr else 0.0
        tr[13] = ra if hr else 0.0
        mine = progress_of(c, F, I, length, ncp)
        better = 0
        live = 0
        for j in range(nc):
            o = base + j
            if j == k or I[o, I_RETIRED] != 0:
                continue
            live += 1
            if progress_of(o, F, I, length, ncp) > mine:
                better += 1
        tr[14] = better / live if live > 0 else 0.0
        l0 = 1.0
        l1 = 1.0
        for m in range(na):
            if li + asd[m] < 0.0:
                l0 = min(l0, ag[m] / 30.0)
            else:
                l1 = min(l1, ag[m] / 30.0)
        tr[15] = l0
        tr[16] = l1
        if na > 2:
            tr[17] = ag[2] / 30.0
            tr[18] = asd[2] / 5.0
        else:
            tr[17] = 1.0
            tr[18] = 0.0
        # the extra senses (brain._senses): sideways closing, time to contact, the brake lights ahead
        for m in range(2):
            there = m < na
            tr[T_SENSE + m] = side_closing(c, aid[m], F, I, tx, ty) if there else 0.0
            closing = acl[m] if there else 0.0
            tr[T_SENSE + 5 + m] = min(1.0, ag[m] / closing / CONTACT_S) if closing > 0.1 else 1.0
            tr[T_SENSE + 7 + m] = F[aid[m], F_BRK] if there else 0.0
        tr[T_SENSE + 2] = side_closing(c, bid, F, I, tx, ty) if bid >= 0 else 0.0
        tr[T_SENSE + 3] = side_closing(c, lid, F, I, tx, ty) if lid >= 0 else 0.0
        tr[T_SENSE + 4] = side_closing(c, rid, F, I, tx, ty) if rid >= 0 else 0.0

    @cuda.jit(device=True)
    def draft(c, k, base, nc, F, I, DSRC, K):
        """World._update_draft for follower c: the strongest tow, the first lead on a tie."""
        F[c, F_DRAFT] = 0.0
        DSRC[c] = -1
        if I[c, I_RETIRED] != 0:
            return
        length = K[K_DLEN]
        min_speed = K[K_DMIN]
        for j in range(nc):
            if j == k:
                continue
            o = base + j
            if I[o, I_RETIRED] != 0 or F[o, F_SPEED] < min_speed:
                continue
            dx = F[o, F_VX] / F[o, F_SPEED]
            dy = F[o, F_VY] / F[o, F_SPEED]
            power = min(1.0, (F[o, F_SPEED] - min_speed) / min_speed)
            rx = F[c, F_X] - F[o, F_X]
            ry = F[c, F_Y] - F[o, F_Y]
            behind = -(rx * dx + ry * dy)
            if behind <= 0.0 or behind >= length:
                continue
            if F[c, F_VX] * dx + F[c, F_VY] * dy <= 0.0:
                continue
            half = K[K_DHW] + K[K_DSPR] * behind
            side = abs(rx * dy - ry * dx)
            if side >= half:
                continue
            strength = power * (1.0 - behind / length) * (1.0 - side / half)
            if strength > F[c, F_DRAFT]:
                F[c, F_DRAFT] = strength
                DSRC[c] = j

    @cuda.jit(device=True)
    def off_nose(c, dx, dy, F):
        a = math.atan2(dy, dx) - F[c, F_HEAD]
        return abs(fmod_py(a + math.pi, 2.0 * math.pi) - math.pi)

    @cuda.jit(device=True)
    def damage_share(a, o, wtick, F, I, tx, ty, PREV, LATH):
        """sim/contacts.py `damage_share`: car a's multiple of this collision's damage."""
        dx = F[o, F_X] - F[a, F_X]
        dy = F[o, F_Y] - F[a, F_Y]
        mine = off_nose(a, dx, dy, F) <= NOSE
        theirs = off_nose(o, -dx, -dy, F) <= NOSE
        if mine and theirs:
            return 1.0
        slot = ((wtick - CUT) // EVERY) % KEPT if wtick >= CUT else 0
        was_a = LATH[a, slot]
        was_o = LATH[o, slot]
        moved_a = 0.0
        moved_o = 0.0
        if was_a != was_o:
            toward = 1.0 if was_o > was_a else -1.0
            moved_a = (F[a, F_LAT] - was_a) * toward
            moved_o = (F[o, F_LAT] - was_o) * -toward
        if mine or theirs:
            struck = moved_o if mine else moved_a
            striker = moved_a if mine else moved_o
            if struck >= MOVE and struck > striker:                  # cut across
                return MOVED_SHARE if moved_a > moved_o else 2.0 - MOVED_SHARE
            return NOSE_SHARE if mine else 2.0 - NOSE_SHARE
        i = I[a, I_IDX]
        nx = -ty[i]
        ny = tx[i]
        if nx * dx + ny * dy < 0.0:
            nx = -nx
            ny = -ny
        into_o = PREV[a, 0] * nx + PREV[a, 1] * ny
        into_a = -(PREV[o, 0] * nx + PREV[o, 1] * ny)
        if into_o - into_a > MARGIN:
            return MOVED_SHARE
        if into_a - into_o > MARGIN:
            return 2.0 - MOVED_SHARE
        return 1.0

    @cuda.jit(device=True)
    def collide_cars(b, base, nc, F, I, P2, K, px, py, tx, ty, hw, ds, length, n, EVJ, SJ, wtick, PREV, LATH,
                     fault, HT, HS):
        """World._collide_cars, in its pair order; car 0's impacts recorded for the statistics."""
        nev = 0
        for a in range(nc):
            ca = base + a
            if I[ca, I_RETIRED] != 0:
                continue
            for bb in range(a + 1, nc):
                cb = base + bb
                if I[cb, I_RETIRED] != 0:
                    continue
                dx = F[cb, F_X] - F[ca, F_X]
                dy = F[cb, F_Y] - F[ca, F_Y]
                reach = P2[a, P_RADIUS] + P2[bb, P_RADIUS]
                d2 = dx * dx + dy * dy
                if d2 >= reach * reach:
                    continue
                dist = math.sqrt(d2)
                if dist > 1e-9:
                    nx = dx / dist
                    ny = dy / dist
                else:
                    nx = 1.0
                    ny = 0.0
                ma = P2[a, P_MASS]
                mb = P2[bb, P_MASS]
                total = ma + mb
                over = reach - dist
                F[ca, F_X] -= nx * over * (mb / total)
                F[ca, F_Y] -= ny * over * (mb / total)
                F[cb, F_X] += nx * over * (ma / total)
                F[cb, F_Y] += ny * over * (ma / total)
                closing = (F[ca, F_VX] - F[cb, F_VX]) * nx + (F[ca, F_VY] - F[cb, F_VY]) * ny
                if closing > 0.0:
                    jj = (1.0 + K[K_CR]) * closing / total
                    F[ca, F_VX] -= jj * mb * nx
                    F[ca, F_VY] -= jj * mb * ny
                    F[cb, F_VX] += jj * ma * nx
                    F[cb, F_VY] += jj * ma * ny
                    G_refresh(ca, F)
                    G_refresh(cb, F)
                    hurt = K[K_CD] * (closing - K[K_DMI_])
                    if hurt > 0.0:
                        mine = 1.0
                        if fault:                       # damage by fault: judged at the first touch
                            if wtick - HT[b, a, bb] > SAME:
                                HS[b, a, bb] = damage_share(ca, cb, wtick, F, I, tx, ty, PREV, LATH)
                            HT[b, a, bb] = wtick
                            mine = HS[b, a, bb]
                        F[ca, F_DAMAGE] = min(1.0, F[ca, F_DAMAGE] + hurt * mine)
                        F[cb, F_DAMAGE] = min(1.0, F[cb, F_DAMAGE] + hurt * (2.0 - mine))
                    if closing >= K[K_MIS] and a == 0 and nev < MAX_CARS:
                        EVJ[b, nev] = bb
                        nev += 1
                relocate(ca, F, I, px, py, tx, ty, hw, ds, length, n, I[ca, I_IDX])
                relocate(cb, F, I, px, py, tx, ty, hw, ds, length, n, I[cb, I_IDX])
        SJ[b, J_NEV] = nev

    @cuda.jit(device=True)
    def blame_of(me, o, wtick, F, I, tx, ty, PREV, LATH):
        """sim/contacts.py `judge` for car 0 (`me`) against car `o`: its share, 1, 0.5 or 0."""
        dx = F[o, F_X] - F[me, F_X]
        dy = F[o, F_Y] - F[me, F_Y]
        mine = off_nose(me, dx, dy, F) <= NOSE
        theirs = off_nose(o, -dx, -dy, F) <= NOSE
        if mine and theirs:
            return 0.5
        # how far each moved across toward the other since half a second ago
        slot = ((wtick - CUT) // EVERY) % KEPT if wtick >= CUT else 0
        was_me = LATH[me, slot]
        was_o = LATH[o, slot]
        moved_me = 0.0
        moved_o = 0.0
        if was_me != was_o:
            toward = 1.0 if was_o > was_me else -1.0
            moved_me = (F[me, F_LAT] - was_me) * toward
            moved_o = (F[o, F_LAT] - was_o) * -toward
        if mine or theirs:
            struck = moved_o if mine else moved_me
            striker = moved_me if mine else moved_o
            if struck >= MOVE and struck > striker:
                return 0.5
            return 1.0 if mine else 0.0
        i = I[me, I_IDX]
        nx = -ty[i]
        ny = tx[i]
        if nx * dx + ny * dy < 0.0:
            nx = -nx
            ny = -ny
        into_o = PREV[me, 0] * nx + PREV[me, 1] * ny
        into_me = -(PREV[o, 0] * nx + PREV[o, 1] * ny)
        if into_o - into_me > MARGIN:
            return 1.0
        if into_me - into_o > MARGIN:
            return 0.0
        return 0.5

    _BLAME_OF = blame_of

    @cuda.jit(device=True)
    def on_tick(b, base, nc, wtick, F, I, SF, SJ, AHEAD, CONTACT, PJ, PT, PC, EVJ, length, ncp, tx, ty, PREV,
                LATH, TOUCH):
        """RaceStats.on_tick for car 0 (world.tick = wtick, after the step), and its collision faults."""
        me = base
        SF[b, S_TICKS] += 1.0
        if F[me, F_DRAFT] > 0.1:
            SF[b, S_DRAFTT] += 1.0
        if SJ[b, J_WALL0] != 0:
            SJ[b, J_WALLS] += 1
        half = length / 2.0
        for e in range(SJ[b, J_NEV]):
            j = EVJ[b, e]
            o = base + j
            CONTACT[b, j] = wtick
            if wtick - TOUCH[b, j] > SAME:                  # a new collision: judge it
                SF[b, S_BLAME] += blame_of(me, o, wtick, F, I, tx, ty, PREV, LATH)
            TOUCH[b, j] = wtick
            gap = fmod_py(F[o, F_S] - F[me, F_S] + half, length) - half
            bit = 1 << j
            if gap > 1.5 and AHEAD[b, j] == 0:
                SJ[b, J_REACHED] |= bit
            recent = False
            for m in range(SJ[b, J_NPASS]):
                if PJ[b, m] == j and wtick - PT[b, m] <= CLEAN:
                    recent = True
            if (AHEAD[b, j] == 0 and (SJ[b, J_REACHED] & bit) != 0) or recent:
                SJ[b, J_ATTACK] += 1
            for m in range(SJ[b, J_NPASS]):
                if PJ[b, m] == j and wtick - PT[b, m] <= CLEAN:
                    PC[b, m] = 0
            if gap > 1.5:
                SF[b, S_FAULT] += 1.0
            elif gap < -1.5:
                SF[b, S_SUFF] += 1.0
            else:
                SF[b, S_FAULT] += 0.5
                SF[b, S_SUFF] += 0.5
        if wtick % 4 == 0:
            mine = progress_of(me, F, I, length, ncp)
            for j in range(1, nc):
                o = base + j
                d = mine - progress_of(o, F, I, length, ncp)
                bit = 1 << j
                if AHEAD[b, j] == 0 and -REACH < d and F[o, F_SPEED] > 5.0:
                    SJ[b, J_REACHED] |= bit
                if AHEAD[b, j] == 0 and d > 1.0:
                    AHEAD[b, j] = 1
                    SJ[b, J_OVER] += 1
                    moving = F[o, F_SPEED] > 5.0
                    m = SJ[b, J_NPASS]
                    if m < MAX_PASSES:
                        PJ[b, m] = j
                        PT[b, m] = wtick
                        PC[b, m] = 1 if (moving and wtick - CONTACT[b, j] > CLEAN) else 0
                        SJ[b, J_NPASS] = m + 1
                elif AHEAD[b, j] != 0 and d < -1.0:
                    AHEAD[b, j] = 0
                    SJ[b, J_PASSED] += 1
                    for m in range(SJ[b, J_NPASS]):
                        if PJ[b, m] == j and wtick - PT[b, m] <= REPASS:
                            PC[b, m] = 0

    @cuda.jit(device=True)
    def meter(b, base, nc, F, I, SF, SJ, tcurv, length):
        """lessons.CraftMeter.sample for car 0."""
        me = base
        sme = F[me, F_S]
        ha = False
        ad = 0.0
        alat = 0.0
        hbh = False
        bd = 0.0
        for j in range(1, nc):
            o = base + j
            if I[o, I_RETIRED] != 0:
                continue
            d = fmod_py(F[o, F_S] - sme, length)
            if d < length / 2.0:
                if not ha or d < ad:
                    ha = True
                    ad = d
                    alat = F[o, F_LAT]
            elif not hbh or length - d < bd:
                hbh = True
                bd = length - d
        SJ[b, J_N] += 1
        in_corner = abs(tcurv[I[me, I_IDX]]) > 0.012
        lat = F[me, F_LAT]
        tail = ha and ad < 4.5 and abs(alat - lat) < 2.6
        if in_corner:
            SJ[b, J_CORNER_N] += 1
            if tail:
                SJ[b, J_CORNER_TAIL] += 1
        sp = max(F[me, F_SPEED], 5.0)
        if ha and ad / sp <= 1.0:
            SJ[b, J_CLOSE] += 1
            SJ[b, J_CAUGHT] = 1
            if tail:
                SJ[b, J_TAIL] += 1
        if ha and SJ[b, J_CAUGHT] != 0:
            SF[b, S_MAXGAP] = max(SF[b, S_MAXGAP], ad / sp)
        if hbh and bd < 10.0:
            SJ[b, J_DEFEND] += 1
            if SJ[b, J_HASLAT] != 0:
                move = lat - SF[b, S_LASTLAT]
                dd = 1 if move > 0.22 else (-1 if move < -0.22 else 0)
                if dd != 0 and SJ[b, J_LASTDIR] != 0 and dd != SJ[b, J_LASTDIR]:
                    SJ[b, J_WEAVES] += 1
                if dd != 0:
                    SJ[b, J_LASTDIR] = dd
        else:
            SJ[b, J_LASTDIR] = 0
        SF[b, S_LASTLAT] = lat
        SJ[b, J_HASLAT] = 1

    @cuda.jit(cache=True)
    def race(t0, t1, total, nc, F, I, P2, K, TR, TRAITS2, px, py, tx, ty, hw, lim, curv, tcurv, theading, ioff,
             icurv, cof, cexit, cp, notes, has_notes, LW, RW, sizes, mem_size, hands_l, hands_r, limits_on, lag,
             steer_step, pedal_step, seen, memory, lap_times, lap_wear, bins, best, hist_t, hist_d, npb, DSRC, SLD,
             SF, SJ, AHEAD, CONTACT, PJ, PT, PC, EVJ, derby, nlearn, PREV, LATH, TOUCH, fault, HT, HS):
        b = cuda.blockIdx.x
        k = cuda.threadIdx.x
        base = b * nc
        c = base + k
        act = k < nc
        n = px.shape[0]
        ds = TR[0]
        length = TR[1]
        ncp = cp.shape[0]
        half = length / 2.0
        obs = cuda.local.array(MAXN, np.float64)
        x = cuda.local.array(MAXN, np.float64)
        y = cuda.local.array(MAXN, np.float64)
        tr = cuda.local.array(N_TRAFFIC, np.float64)
        kk = k if act else 0
        hands_on = (hands_l if k == 0 else hands_r)
        for tick in range(t0, t1):
            if tick % 4 == 0:
                if k == 0 and I[base, I_RETIRED] == 0:          # _Progress.update(retire=False), car 0
                    d = F[base, F_S] - F[base, F_PLAST]
                    if d > half:
                        d -= length
                    elif d < -half:
                        d += length
                    F[base, F_PLAST] = F[base, F_S]
                    F[base, F_PTOTAL] += d
                if act:
                    traffic(c, k, base, nc, F, I, DSRC, length, ncp, tr, tx, ty)
                    observe(c, F, I, P2[kk], K, TR, TRAITS2[kk], px, hw, lim, curv, theading, ioff, icurv, cof,
                            cexit, notes, has_notes, n, ds, length, tick, total, lap_times, bins, best, hist_t,
                            hist_d, npb, obs, tr)
                    if hands_on:
                        cnt = I[c, I_SEEN]
                        if cnt < lag + 1:
                            for j in range(N_ALL):
                                seen[c, cnt, j] = obs[j]
                            I[c, I_SEEN] = cnt + 1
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
                    for j in range(N_ALL):
                        x[j] = obs[j]
                    if k == 0:
                        network(LW, b % nlearn, sizes, x, y, memory, c, mem_size, sizes[0] - mem_size)
                    else:
                        network(RW, k - 1, sizes, x, y, memory, c, mem_size, sizes[0] - mem_size)
                    F[c, F_TS] = x[0]
                    F[c, F_TP] = x[1]
                    F[c, F_CS] = x[0]
                    if x[1] >= 0.0:
                        F[c, F_CT] = x[1]
                        F[c, F_CB] = 0.0
                    else:
                        F[c, F_CT] = 0.0
                        F[c, F_CB] = -x[1]
                cuda.syncthreads()
            if act and hands_on:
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
            # world.step: tow, then every car, then car-to-car, then the lap gates
            if act:
                draft(c, k, base, nc, F, I, DSRC, K)
            cuda.syncthreads()
            if act:
                PREV[c, 0] = F[c, F_VX]                     # before this tick's impacts
                PREV[c, 1] = F[c, F_VY]
                if tick % EVERY == 0:
                    LATH[c, (tick // EVERY) % KEPT] = F[c, F_LAT]
                if k == 0:
                    SJ[b, J_WALL0] = 0
                if I[c, I_RETIRED] == 0:
                    st = clampf(F[c, F_CS], -1.0, 1.0)
                    th = clampf(F[c, F_CT], 0.0, 1.0)
                    br = clampf(F[c, F_CB], 0.0, 1.0)
                    car_step(c, F, I, P2[kk], K, st, th, br, I[c, I_SURF] == 1)
                    SLD[c] = 1 if F[c, F_SLIP] > P2[kk, P_SLIDE] else 0
                    relocate(c, F, I, px, py, tx, ty, hw, ds, length, n, I[c, I_IDX])
                    impact = collide_wall(c, F, I, P2[kk], K, px, py, tx, ty, hw, lim, ds, length, n)
                    if k == 0 and impact >= K[K_MIS]:
                        SJ[b, J_WALL0] = 1
            cuda.syncthreads()
            if k == 0:
                collide_cars(b, base, nc, F, I, P2, K, px, py, tx, ty, hw, ds, length, n, EVJ, SJ, tick + 1,
                             PREV, LATH, fault, HT, HS)
            cuda.syncthreads()
            if act and I[c, I_RETIRED] == 0:
                checkpoints(c, F, I, P2[kk], K, cp, ncp, tick + 1, lap_times, lap_wear)
            cuda.syncthreads()
            if k == 0 and I[base, I_RETIRED] == 0:
                on_tick(b, base, nc, tick + 1, F, I, SF, SJ, AHEAD, CONTACT, PJ, PT, PC, EVJ, length, ncp, tx, ty,
                        PREV, LATH, TOUCH)
                if derby and F[base, F_DAMAGE] >= 0.999:
                    I[base, I_RETIRED] = 1
                if tick % 4 == 0:
                    if I[base, I_SURF] != 0:
                        SF[b, S_OFF] += 1.0
                    if SLD[base] != 0:
                        SF[b, S_SLIDE] += 1.0
                    meter(b, base, nc, F, I, SF, SJ, tcurv, length)
            cuda.syncthreads()
            if tick + 1 >= total and k == 0 and I[base, I_RETIRED] == 0:
                d = F[base, F_S] - F[base, F_PLAST]
                if d > half:
                    d -= length
                elif d < -half:
                    d += length
                F[base, F_PLAST] = F[base, F_S]
                F[base, F_PTOTAL] += d

    _KERNEL = race
    return _KERNEL


# ------------------------------------------------------------------- host

def _group_key(scenario: dict) -> tuple:
    """Races that can share one GPU call: everything the same but the learner's grid slot."""
    import hashlib
    h = hashlib.sha1()
    for r in scenario["rivals"]:
        h.update(np.ascontiguousarray(np.asarray(r, dtype=np.float64)).tobytes())
    return (scenario["track"], scenario.get("seconds"), len(scenario["rivals"]), h.hexdigest(),
            repr(scenario.get("car")), repr(scenario.get("rival_cars")), bool(scenario.get("school")),
            bool(scenario.get("derby")), bool(scenario.get("limp")), bool(scenario.get("rival_hands")),
            repr(scenario.get("grip")))


def run_races(weights: np.ndarray, arch: dict, scenarios: list[dict]) -> list[dict]:
    """evolve.test_race for each supported scenario; races that differ only in the
    learner's grid slot go to the GPU together (more races per call, same time)."""
    groups: dict = {}
    for i, sc in enumerate(scenarios):
        if not supported(sc):
            raise ValueError("this race needs the CPU (scripted, wreck or traffic rivals, or a lesson)")
        groups.setdefault(_group_key(sc), []).append(i)
    out: list = [None] * len(scenarios)
    for idxs in groups.values():
        for i, res in zip(idxs, _run_group(weights, arch, [scenarios[i] for i in idxs])):
            out[i] = res
    return out


def run_race(weights: np.ndarray, arch: dict, scenario: dict) -> dict:
    """What evolve.test_race returns for a supported scenario, raced on the GPU."""
    return run_races(weights, arch, [scenario])[0]


def _run_group(weights: np.ndarray, arch: dict, group: list[dict]) -> list[dict]:
    import warnings

    from numba import cuda
    from numba.core.errors import NumbaPerformanceWarning

    from sim.world import World

    from . import evolve, lessons
    from .hands import effective, lag_decisions
    warnings.simplefilter("ignore", NumbaPerformanceWarning)
    kernel = _build()
    weights = np.asarray(weights, dtype=np.float64)
    count = len(weights)
    first = group[0]
    track = evolve.get_track(first["track"])
    rivals = list(first["rivals"])
    nr = len(rivals)
    nc = nr + 1
    cars = [first.get("car")] + list(first.get("rival_cars") or [None] * nr)
    cars += [None] * (nr + 1 - len(cars))
    params = [cartraits.params_for(cc) if cc else None for cc in cars]
    if first.get("grip"):
        params = [lessons.grip_scaled(p, first["grip"]) for p in params]
    worlds, stats0 = [], []
    for sc in group:                       # one starting grid per scenario (the learner's slot differs)
        slot = sc["slot"]
        others = [q for q in range(nr + 1) if q != slot]
        w = World(track, slots=[slot] + others, laps=10 ** 9, rolling=True, params=params)
        worlds.append(w)
        stats0.append(evolve.RaceStats(w))
    seconds = first.get("seconds") or evolve.RACE_SECONDS.get(track.key, evolve.DEFAULT_SECONDS)
    ticks = int(seconds * tuning.TICK_RATE)

    P2 = np.array([[float(getattr(cr.params, name)) for name in G.PARAMS] for cr in worlds[0].cars])
    TRAITS2 = np.array([[float(v) for v in cr.params.traits] for cr in worlds[0].cars])
    K = np.array([float(getattr(tuning, name)) for name in G.CONSTS])
    nworlds = len(group) * count
    rows = nworlds * nc
    F = np.zeros((rows, NF))
    I = np.zeros((rows, NI), dtype=np.int64)
    for q, world in enumerate(worlds):
        for w in range(count):
            for k, cr in enumerate(world.cars):
                c = (q * count + w) * nc + k
                F[c, G.F_X], F[c, G.F_Y], F[c, F_VX], F[c, F_VY], F[c, G.F_HEAD] = cr.x, cr.y, cr.vx, cr.vy, cr.heading
                F[c, G.F_PX], F[c, G.F_PY], F[c, G.F_PH] = cr.prev_x, cr.prev_y, cr.prev_heading
                F[c, F_S], F[c, F_LAT], F[c, F_SPEED], F[c, G.F_FWD], F[c, F_SLIP] = (cr.s, cr.lateral, cr.speed,
                                                                                     cr.forward_speed, cr.slip)
                F[c, F_LAPSTART] = cr.lap_start_time
                F[c, F_BEST] = -1.0
                F[c, F_DAMAGE] = cr.damage
                F[c, G.F_FLOAD], F[c, G.F_RLOAD] = cr.front_load, cr.rear_load
                F[c, F_PLAST] = cr.s
                I[c, I_IDX], I[c, I_SURF], I[c, I_NEXTCP] = cr.idx, cr.surface, cr.next_checkpoint
                I[c, I_PACELAPS] = -1
                I[c, I_PACELAST] = -1

    w_l, arch_now = B.upgrade(weights, arch)
    nw = B.n_weights(arch_now)
    LW = np.ascontiguousarray(w_l[:, :nw])
    RW = np.ascontiguousarray(np.array([B.fit_senses(np.asarray(r, dtype=np.float64), arch_now)[:nw]
                                        for r in rivals]))
    sizes = np.array(B.layer_sizes(arch_now), dtype=np.int64)
    mem = int(arch_now.get("memory", 0))
    if sizes.max() > MAXN:
        raise ValueError("network too wide for the GPU kernel")
    corners = track.corners()["count"]
    notes = np.zeros((rows, max(1, corners), 3))
    has = np.zeros(rows, dtype=np.int8)
    refs = [B.track_reference(track, cr.params) for cr in worlds[0].cars]

    def put(c, own, ref):
        eff = ref if own is None else (own if ref is None else np.clip(own + ref, -1.5, 1.5))
        if eff is not None:
            notes[c, :len(eff)] = eff
            has[c] = 1
    learner_notes = [B.notes_for(weights[w], arch, track) for w in range(count)]
    rival_notes = [B.notes_for(r, arch, track) for r in rivals]
    for wb in range(nworlds):
        put(wb * nc, learner_notes[wb % count], refs[0])
        for k in range(1, nc):
            put(wb * nc + k, rival_notes[k - 1], refs[k])

    h = effective(arch)
    hands_l = h is not None
    hands_r = bool(h and first.get("rival_hands"))
    lag = lag_decisions(h["delay"], B.DECISION_TICKS) if h else 0
    limits_on = bool(h and h["limits"])
    steer_step = h["steer_rate"] * tuning.DT if h else 0.0
    pedal_step = h["pedal_rate"] * tuning.DT if h else 0.0

    npb = max(1, int(track.length / B.PACE_SPACING))
    T = G._track_arrays(track)
    tcurv = np.asarray(track.curvature, dtype=np.float64)
    d = {key: cuda.to_device(v) for key, v in T.items()}
    AHEAD = np.zeros((nworlds, MAX_CARS), dtype=np.int64)
    for q, st in enumerate(stats0):
        for j in range(1, nc):
            AHEAD[q * count:(q + 1) * count, j] = 1 if st.ahead[j] else 0
    CONTACT = np.full((nworlds, MAX_CARS), -10 ** 9, dtype=np.int64)
    dev = {name: cuda.to_device(a) for name, a in dict(
        F=F, I=I, P2=P2, K=K, TRAITS2=TRAITS2, notes=notes, has=has, LW=LW, RW=RW, sizes=sizes,
        seen=np.zeros((rows, lag + 1, G.N_ALL)), memory=np.zeros((rows, max(1, mem))),
        HT=np.full((nworlds, MAX_CARS, MAX_CARS), -10 ** 9, dtype=np.int64),
        HS=np.ones((nworlds, MAX_CARS, MAX_CARS)),
        lap_times=np.full((rows, G.MAX_LAPS), np.nan), lap_wear=np.full((rows, G.MAX_LAPS + 1), np.nan),
        bins=np.full((rows, npb), np.nan), best=np.full((rows, npb), np.nan), hist_t=np.zeros((rows, G.HIST)),
        hist_d=np.zeros((rows, G.HIST)), DSRC=np.full(rows, -1, dtype=np.int64), SLD=np.zeros(rows, dtype=np.int64),
        SF=np.zeros((nworlds, NS)), SJ=np.zeros((nworlds, NJ), dtype=np.int64), AHEAD=AHEAD, CONTACT=CONTACT,
        PJ=np.zeros((nworlds, MAX_PASSES), dtype=np.int64), PT=np.zeros((nworlds, MAX_PASSES), dtype=np.int64),
        PC=np.zeros((nworlds, MAX_PASSES), dtype=np.int64), EVJ=np.zeros((nworlds, MAX_CARS), dtype=np.int64),
        PREV=np.zeros((rows, 2)), LATH=np.zeros((rows, SIDES)),
        TOUCH=np.full((nworlds, MAX_CARS), -10 ** 9, dtype=np.int64), tcurv=tcurv).items()}
    derby = bool(first.get("school") or (first.get("derby") and not first.get("limp")))   # full damage stops it
    for t0 in range(0, ticks, CHUNK_TICKS):
        t1 = min(ticks, t0 + CHUNK_TICKS)
        kernel[nworlds, MAX_CARS](
            t0, t1, ticks, nc, dev["F"], dev["I"], dev["P2"], dev["K"], d["TR"], dev["TRAITS2"], d["px"], d["py"],
            d["tx"], d["ty"], d["hw"], d["lim"], d["curv"], dev["tcurv"], d["theading"], d["ioff"], d["icurv"],
            d["cof"], d["cexit"], d["cp"], dev["notes"], dev["has"], dev["LW"], dev["RW"], dev["sizes"], mem,
            hands_l, hands_r, limits_on, lag, steer_step, pedal_step, dev["seen"], dev["memory"], dev["lap_times"],
            dev["lap_wear"], dev["bins"], dev["best"], dev["hist_t"], dev["hist_d"], npb, dev["DSRC"], dev["SLD"],
            dev["SF"], dev["SJ"], dev["AHEAD"], dev["CONTACT"], dev["PJ"], dev["PT"], dev["PC"], dev["EVJ"], derby,
            count, dev["PREV"], dev["LATH"], dev["TOUCH"], bool(worlds[0].fault_damage), dev["HT"], dev["HS"])
    cuda.synchronize()
    F, I = dev["F"].copy_to_host(), dev["I"].copy_to_host()
    SF, SJ, PC = dev["SF"].copy_to_host(), dev["SJ"].copy_to_host(), dev["PC"].copy_to_host()

    gates = len(track.checkpoints)
    gate_len = track.length / gates

    def prog(c):
        last_gate = (int(I[c, I_NEXTCP]) - 1) % gates
        into = (float(F[c, F_S]) - last_gate * gate_len) % track.length
        if into > track.length / 2:
            into -= track.length
        return int(I[c, I_CPS]) * gate_len + min(into, gate_len)
    samples = max(1, (ticks + B.DECISION_TICKS - 1) // B.DECISION_TICKS)
    results = []
    for q in range(len(group)):
        out = {key: [] for key in ("place", "field", "laps", "damage", "fault", "suffered", "walls", "overtakes",
                                   "clean_passes", "reached", "attack_contact", "offtrack", "slide", "passed",
                                   "draft", "close", "tailgate", "corner_tail", "weaves", "max_gap_s", "wear",
                                   "blame")}
        for w in range(q * count, (q + 1) * count):
            base = w * nc
            mine = prog(base)
            n_ = max(1, int(SJ[w, J_N]))
            out["place"].append(1 + sum(1 for j in range(1, nc) if mine - prog(base + j) <= 0.0))
            out["field"].append(nc)
            out["laps"].append(float(F[base, F_PTOTAL]) / track.length)
            out["damage"].append(float(F[base, F_DAMAGE]))
            out["fault"].append(float(SF[w, S_FAULT]))
            out["suffered"].append(float(SF[w, S_SUFF]))
            out["walls"].append(int(SJ[w, J_WALLS]))
            out["overtakes"].append(int(SJ[w, J_OVER]))
            out["clean_passes"].append(int(PC[w, :int(SJ[w, J_NPASS])].sum()))
            out["reached"].append(bin(int(SJ[w, J_REACHED])).count("1"))
            out["attack_contact"].append(int(SJ[w, J_ATTACK]))
            out["offtrack"].append(float(SF[w, S_OFF]) / samples)
            out["slide"].append(float(SF[w, S_SLIDE]) / samples)
            out["passed"].append(int(SJ[w, J_PASSED]))
            out["draft"].append(float(SF[w, S_DRAFTT]) / SF[w, S_TICKS] if SF[w, S_TICKS] else 0.0)
            out["close"].append(round(int(SJ[w, J_CLOSE]) / n_, 4))
            out["tailgate"].append(round(int(SJ[w, J_TAIL]) / n_, 4))
            out["corner_tail"].append(round(int(SJ[w, J_CORNER_TAIL]) / max(1, int(SJ[w, J_CORNER_N])), 4))
            out["weaves"].append(int(SJ[w, J_WEAVES]))
            out["max_gap_s"].append(round(float(SF[w, S_MAXGAP]), 2) if SJ[w, J_CAUGHT] else 99.0)
            out["blame"].append(float(SF[w, S_BLAME]))
            out["wear"].append(float(F[base, F_WEAR]))   # as evolve.test_race (tyre care in training)
        results.append(out)
    return results
