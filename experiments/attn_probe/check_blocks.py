"""Replay and audit every dataflow x request block x loop order on small problems."""
import sys
from itertools import product

import numpy as np
from frontend.near_mem.model.attention import Attention, AttentionPlan, KVLayout, plans
from frontend.near_mem.model.attention_schedule import Schedule


def dense(p, q, k, v):
    out = np.empty_like(q)
    for h in range(p.kv_heads):
        qs = q[:, :, h*p.group:(h+1)*p.group]
        s = np.einsum('bqgd,bkd->bqgk', qs, k[:, :, h])/np.sqrt(p.head_dim)
        if p.causal:
            mask = np.arange(p.context)[None, :] > p.context-p.queries+np.arange(p.queries)[:, None]
            s = np.where(mask[None, :, None, :], -np.inf, s)
        w = np.exp(s-s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
        out[:, :, h*p.group:(h+1)*p.group] = np.einsum('bqgk,bkd->bqgd', w, v[:, :, h])
    return out


def candidates(layout):
    p = layout.problem
    for flow in ('ring', 't10', 'dram', 'flash_os', 'flash_ws'):
        for pq, pc, tq, kv, n, loop in product((1, 2, 4), (1, 2), (1, 2, 3), (0, 2, 3), (1, 2, 3), ('q', 'kv')):
            shifts = [(0, 0)] if flow.startswith('flash') else [(0, 1), (1, 0), (1, 2)]
            for a, b in shifts:
                yield AttentionPlan(pq, pc, tq, kv, a, b, dataflow=flow, requests=n, loop=loop)
    for pq, pc, kv, n in product((2, 4), (1, 2), (0, 3), (1, 2, 3)):
        yield AttentionPlan(pq, pc, 1, kv, 1, 0, batch=True, requests=n)
        yield AttentionPlan(pq, pc, 1, kv, 1, 0, dataflow='dram', batch=True, requests=n)
    for pq, pc, rot, tq, kv, n, loop, out in product((2, 4), (2, 4), (2, 4), (1, 2), (0, 2, 3), (1, 2), ('q', 'kv'),
                                                     ('sharded', 'replicated')):
        yield AttentionPlan(pq, pc, tq, kv, 0, 1, out, requests=n, loop=loop, context_rotation=rot)


cases = [(1, 9, 19, 8, 1), (3, 5, 17, 8, 2), (5, 7, 19, 8, 1), (4, 16, 40, 8, 1), (5, 1, 19, 8, 1), (4, 1, 33, 8, 2), (3, 7, 13, 4, 1), (6, 1, 3, 4, 1)]
total = 0
for batch, queries, context, cores, kvh in cases:
    p = Attention(batch, queries, context, 4*kvh, kvh, 4); layout = KVLayout(p, cores)
    rng = np.random.default_rng(batch*queries)
    q = rng.normal(size=(batch, queries, p.query_heads, 4)); k = rng.normal(size=(batch, context, kvh, 4))
    v = rng.normal(size=k.shape); ref = dense(p, q, k, v)
    count = 0
    for plan in dict.fromkeys(candidates(layout)):
        try:
            plan.validate(layout, 1 << 30)
        except ValueError:
            continue
        s = Schedule(layout, plan)
        with np.errstate(invalid='ignore'):
            np.testing.assert_allclose(s.replay(q, k, v), ref, atol=1e-12, err_msg=str(plan))
        peak = s.buffer_peak()
        assert peak <= plan.sram_bytes(p), (plan, peak, plan.sram_bytes(p))
        count += 1
    gen = list(plans(layout, 1 << 20))
    for plan in gen:
        plan.validate(layout, 1 << 20)
    print(batch, queries, context, cores, kvh, 'replayed', count, 'generated', len(gen), flush=True)
    total += count
print('total', total)
