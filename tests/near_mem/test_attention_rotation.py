"""Joint rotations must visit each legal pair once and carry online state."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from frontend.near_mem.model.attention import Attention, AttentionPlan, KVLayout, plans, endpoints, compile_attention
from frontend.near_mem.model.attention_schedule import Schedule
from frontend.near_mem.tasks import Graph, Region
from frontend.near_mem.sim import make_hardware


@pytest.mark.parametrize('queries,context,causal',[(9,19,True),(8,8,True),(7,13,False),(1,17,True)])
def test_rotating_packets_match_dense_attention(queries,context,causal):
    p = Attention(2,queries,context,4,1,4,causal)
    layout = KVLayout(p,8); rng = np.random.default_rng(37)
    q = rng.normal(size=(p.batch,queries,4,4)); k = rng.normal(size=(p.batch,context,1,4)); v = rng.normal(size=k.shape)
    scores = np.einsum('bqhd,bkd->bqhk',q,k[:,:,0])/2
    if causal:
        mask = np.arange(context)[None,:] > context-queries+np.arange(queries)[:,None]
        scores = np.where(mask[None,:,None,:],-np.inf,scores)
    weights = np.exp(scores-scores.max(axis=-1,keepdims=True)); weights /= weights.sum(axis=-1,keepdims=True)
    expected = np.einsum('bqhk,bkd->bqhd',weights,v[:,:,0])
    for pq in (1,2,4):
        if pq > queries:
            continue
        for pc in (1,2):
            shifts = [(0,1)] if pq == 1 else [(0,1),(1,0)]+([(1,2),(2,1),(3,2)] if pq == 4 else [])
            for a,b in shifts:
                plan = AttentionPlan(pq,pc,2,3,a,b)
                with np.errstate(invalid='ignore'):
                    np.testing.assert_allclose(Schedule(layout,plan).replay(q,k,v),expected,atol=1e-12)


def test_space_nests_and_rejects_incomplete_pair_coverage():
    layout = KVLayout(Attention(1,16,32,4,1,8),4)
    native = set(plans(layout,16384,False)); old = set(plans(layout,16384,joint=False)); new = set(plans(layout,16384))
    assert native < old < new
    assert any(p.query_shift and p.kv_shift for p in new)
    with pytest.raises(ValueError,match='cover'):
        AttentionPlan(4,1,1,4,1,3).validate(layout,16384)
    for p in new:
        p.validate(layout,16384)
        with pytest.raises(ValueError,match='SRAM'):
            p.validate(layout,p.sram_bytes(layout.problem)-1)


@pytest.mark.parametrize('shift',[(0,1),(1,0),(1,2),(2,1)])
def test_joint_rotation_lowering_and_output_port(tmp_path,shift):
    chip = make_hardware(tmp_path/'chip',4,32)
    graph = Graph(chip); p = Attention(1,9,19,4,1,8)
    layout = KVLayout(p,4); cache = layout.allocate(graph)
    graph.tensor(0,'q',[9,32]); q = [Region(0,'q',0,0,9,32)]
    plan = AttentionPlan(4,1,2,3,*shift)
    result = compile_attention(graph,layout,plan,q,cache)
    sig = lambda rs: sorted((r.core,r.row,r.col,r.rows,r.cols) for r in rs)
    assert sig(result) == sig(endpoints(layout,plan)[1])
    meta = graph.operations[-1]['metadata']
    assert meta['macs'] >= 2*4*8*sum(range(11,20))
    assert meta['macs'] == 2*8*meta['score_elements_issued']
    assert meta['dram_write_bytes'] == 9*32*2
    for core,phases in enumerate(graph.operations[-1]['raw']):
        for phase in phases:
            for task in phase['dram']:
                tensor = graph.tensors[core][task['name']]
                assert all(0 <= a and a+n <= d for a,n,d in zip(task['access_base'],task['access_extent'],tensor['shape']))
    measured = graph.simulate(tmp_path/'run')['result']
    assert measured['operators']['attention']['flop_count'] == 2*meta['macs']+meta['vector_ops']


def test_joint_attention_runs_inside_transformer(tmp_path):
    from frontend.near_mem.gemm.plan import Plan
    from frontend.near_mem.model.kernels import Gemm
    from frontend.near_mem.model.transformer import Workload, build, configuration
    chip = make_hardware(tmp_path/'chip',4,64)
    w = Workload(1,16,16,4,1,8,32)
    kernels = {name:Gemm(problem,Plan((1,2,2),(4,8,8)),gated=name=='expand')
               for name,problem in w.problems.items()}
    cfg = configuration(kernels,AttentionPlan(4,1,2,2,1,2))
    graph = build(w,chip,cfg)
    result = graph.simulate(tmp_path/'layer')['result']
    assert result['e2e_cycles'] > 0
    assert sum(op['span'] for op in result['operators'].values()) == result['e2e_cycles']


def dense(p, q, k, v):
    out = np.empty_like(q)
    for h in range(p.kv_heads):
        s = np.einsum('bqgd,bkd->bqgk',q[:,:,h*p.group:(h+1)*p.group],k[:,:,h])/np.sqrt(p.head_dim)
        if p.causal:
            mask = np.arange(p.context)[None,:] > p.context-p.queries+np.arange(p.queries)[:,None]
            s = np.where(mask[None,:,None,:],-np.inf,s)
        w = np.exp(s-s.max(-1,keepdims=True)); w /= w.sum(-1,keepdims=True)
        out[:,:,h*p.group:(h+1)*p.group] = np.einsum('bqgk,bkd->bqgd',w,v[:,:,h])
    return out


def operands(p, seed=5):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(p.batch,p.queries,p.query_heads,p.head_dim))
    k = rng.normal(size=(p.batch,p.context,p.kv_heads,p.head_dim))
    return q,k,rng.normal(size=k.shape)


def test_batch_rotation_matches_dense_attention_and_lowers(tmp_path):
    p = Attention(6,1,19,8,2,4)
    layout = KVLayout(p,8); q,k,v = operands(p); expected = dense(p,q,k,v)
    for pq,pc,n,kv in [(2,2,1,0),(4,1,1,3),(2,2,2,4),(2,1,1,0),(2,1,2,3)]:
        plan = AttentionPlan(pq,pc,1,kv,1,0,batch=True,requests=n)
        s = Schedule(layout,plan)
        np.testing.assert_allclose(s.replay(q,k,v),expected,atol=1e-12)
        assert s.buffer_peak() <= plan.sram_bytes(p)
    chip = make_hardware(tmp_path/'chip',16,64)
    graph = Graph(chip); layout = KVLayout(p,16); cache = layout.allocate(graph)
    graph.tensor(0,'q',[6,32]); query = [Region(0,'q',0,0,6,32)]
    plan = AttentionPlan(4,2,1,0,1,0,batch=True)
    result = compile_attention(graph,layout,plan,query,cache)
    sig = lambda rs: sorted((r.core,r.row,r.col,r.rows,r.cols) for r in rs)
    assert sig(result) == sig(endpoints(layout,plan)[1])
    meta = graph.operations[-1]['metadata']
    assert meta['macs'] == 2*4*meta['score_elements_issued'] == 2*4*6*8*19
    measured = graph.simulate(tmp_path/'run')['result']
    assert measured['operators']['attention']['flop_count'] == 2*meta['macs']+meta['vector_ops']


def test_batch_rotation_is_only_in_the_rotating_decode_space():
    decode = KVLayout(Attention(8,1,32,4,1,8),4)
    assert any(p.batch and p.query_parts > 1 for p in plans(decode,16384))
    native = list(plans(decode,16384,False))
    assert not any(p.batch for p in native) and all(p.query_parts == 1 for p in native)
    assert {p.requests for p in native} >= {1,2,4,8}
    assert not any(p.batch for p in plans(KVLayout(Attention(8,2,32,4,1,8),4),16384))
    for p in plans(decode,16384):
        p.validate(decode,16384)
    with pytest.raises(ValueError,match='[Bb]atch'):
        AttentionPlan(1,4,1,0,0,1,batch=True).validate(decode,16384)
    with pytest.raises(ValueError,match='[Rr]equest'):
        AttentionPlan(1,4,requests=16).validate(decode,1 << 30)


def test_prefill_space_stacks_requests_only_for_single_tile_lanes_and_adds_kv_loops():
    layout = KVLayout(Attention(4,16,32,4,1,8),4)
    space = list(plans(layout,1 << 20))
    assert any(p.loop == 'kv' for p in space) and any(p.requests > 1 for p in space)
    for p in space:
        p.validate(layout,1 << 20)
        assert p.requests == 1 or p.query_tile == p.sub_rows(layout.problem)
        assert p.loop == 'q' or p.query_tile < p.sub_rows(layout.problem)


FLOWS = [('ring',(1,0)),('ring',(1,2)),('t10',(0,1)),('dram',(1,0)),('dram',(0,1)),('flash_os',(0,0)),('flash_ws',(0,0))]


@pytest.mark.parametrize('flow,shift',FLOWS)
@pytest.mark.parametrize('queries',[1,7])
def test_request_blocks_run_in_lockstep_for_every_dataflow(flow,shift,queries):
    # Stacked requests share lane cores; a block fills the head group and
    # its requests start together, then merge while the next block starts.
    p = Attention(5,queries,19,4,1,4)
    layout = KVLayout(p,8); q,k,v = operands(p); expected = dense(p,q,k,v)
    pq = 1 if queries == 1 and flow != 'dram' else 4 if max(shift) > 1 else 2
    if pq == 1 and not flow.startswith('flash'):
        shift = (0,1)
    checked = 0
    for pc,n in product((1,2,4,8),(1,2,3)):
        if pq*pc > 8 or flow.startswith('flash') and pq*pc != 8:
            continue
        plan = AttentionPlan(pq,pc,2,3,*shift,dataflow=flow,requests=n)
        try:
            plan.validate(layout,1 << 30)
        except ValueError:
            continue
        checked += 1
        s = Schedule(layout,plan)
        with np.errstate(invalid='ignore'):
            np.testing.assert_allclose(s.replay(q,k,v),expected,atol=1e-12)
        assert s.buffer_peak() <= plan.sram_bytes(p)
        size = plan.block(layout)
        assert size == min(5,n*8//(pq*pc))
        first = {}
        for e in s.events:
            if e.kind == 'update':
                first.setdefault(e.key[1],e.time)
        for start in range(0,5,size):
            assert len({first[b] for b in range(start,min(5,start+size))}) == 1
            assert start == 0 or first[start] > first[start-1]
    assert checked >= 3


@pytest.mark.parametrize('flow,shift',[('ring',(0,1)),('ring',(1,0)),('t10',(0,1)),('dram',(1,0))])
def test_kv_outer_loop_reads_each_turn_once_and_spills_state(flow,shift):
    p = Attention(2,16,32,4,1,4)
    layout = KVLayout(p,4); q,k,v = operands(p,7); expected = dense(p,q,k,v)
    loads = {}
    for loop in ('q','kv'):
        plan = AttentionPlan(2,1,2,4,*shift,dataflow=flow,loop=loop)
        s = Schedule(layout,plan)
        with np.errstate(invalid='ignore'):
            np.testing.assert_allclose(s.replay(q,k,v),expected,atol=1e-12)
        assert s.buffer_peak() <= plan.sram_bytes(p)
        loads[loop] = sum(e.kind in ('kv_load','kv_restore') for e in s.events)
        saves = sum(e.kind == 'q_save' for e in s.events)
        if loop == 'kv':
            # 4 waves visit each of the 4 turns; state spills between turns.
            assert saves > 0 and loads['q'] == 4*loads['kv']
    with pytest.raises(ValueError,match='waves'):
        AttentionPlan(2,1,8,4,*shift,dataflow=flow,loop='kv').validate(layout,1 << 30)


@pytest.mark.parametrize('flow,shift',[('ring',(1,0)),('t10',(0,1)),('dram',(1,0)),('flash_os',(0,0))])
def test_single_kv_turn_stays_resident_across_query_waves(flow,shift):
    p = Attention(1,16,16,4,1,4)
    layout = KVLayout(p,4); q,k,v = operands(p,3); expected = dense(p,q,k,v)
    plan = AttentionPlan(2,2,2,0,*shift,dataflow=flow)
    s = Schedule(layout,plan)
    with np.errstate(invalid='ignore'):
        np.testing.assert_allclose(s.replay(q,k,v),expected,atol=1e-12)
    assert s.buffer_peak() <= plan.sram_bytes(p)
    reads = [e for e in s.events if e.kind in ('kv_load','kv_restore')]
    # One read per tile (per DRAM stage), independent of the 4 Q waves.
    assert len(reads) == len({e.key for e in reads})*(2 if flow == 'dram' else 1)


def test_kv_outer_lowers_and_simulates(tmp_path):
    chip = make_hardware(tmp_path/'chip',4,64)
    p = Attention(2,16,32,4,1,8)
    graph = Graph(chip); layout = KVLayout(p,4); cache = layout.allocate(graph)
    graph.tensor(0,'q',[32,32]); query = [Region(0,'q',0,0,32,32)]
    plan = AttentionPlan(2,2,2,4,1,0,loop='kv',requests=2)
    result = compile_attention(graph,layout,plan,query,cache)
    sig = lambda rs: sorted((r.core,r.row,r.col,r.rows,r.cols) for r in rs)
    assert sig(result) == sig(endpoints(layout,plan)[1])
    meta = graph.operations[-1]['metadata']
    assert meta['loop'] == 'kv' and meta['requests'] == 2
    measured = graph.simulate(tmp_path/'run')['result']
    assert measured['operators']['attention']['flop_count'] == 2*meta['macs']+meta['vector_ops']

@pytest.mark.parametrize('loop',['q','kv'])
@pytest.mark.parametrize('pq,pc,rot',[(2,2,2),(2,4,2),(2,4,4),(4,2,2)])
def test_segment_rotation_moves_query_pieces_and_merges_fewer_replicas(loop,pq,pc,rot):
    p = Attention(2,16,37,4,1,4)
    layout = KVLayout(p,8); q,k,v = operands(p,11); expected = dense(p,q,k,v)
    plan = AttentionPlan(pq,pc,1,3,0,1,loop=loop,context_rotation=rot)
    plan.validate(layout,1 << 30)
    s = Schedule(layout,plan)
    with np.errstate(invalid='ignore'):
        np.testing.assert_allclose(s.replay(q,k,v),expected,atol=1e-12)
    assert s.buffer_peak() <= plan.sram_bytes(p)
    assert plan.merges == pc//rot
    finished = {e.key for e in s.events if e.kind == 'finish'}
    merges = sum(e.kind == 'merge' for e in s.events)
    assert merges == len(finished)*(plan.merges-1)
    # Each sub-piece visits every segment of its group exactly once.
    visits = {}
    for e in s.events:
        if e.kind == 'update':
            visits.setdefault(e.key,set()).add(e.other[2])
    for key,segments in visits.items():
        group = key[-1]-key[-1]%rot
        assert segments == set(range(group,group+rot))


def test_segment_rotation_is_ring_only_and_needs_a_kv_ring():
    layout = KVLayout(Attention(1,16,32,4,1,8),8)
    space = list(plans(layout,1 << 20))
    rotated = [p for p in space if p.context_rotation > 1]
    assert rotated and all(p.dataflow == 'ring' and p.query_shift == 0 and p.query_parts > 1 for p in rotated)
    assert not any(p.context_rotation > 1 for p in plans(layout,1 << 20,joint=False))
    assert not any(p.context_rotation > 1 for p in plans(layout,1 << 20,dataflow='t10'))
    for bad in (AttentionPlan(2,4,1,0,1,0,context_rotation=2),AttentionPlan(1,4,1,0,0,1,context_rotation=2),
                AttentionPlan(2,4,1,0,0,1,dataflow='t10',context_rotation=2)):
        with pytest.raises(ValueError,match='Segment rotation'):
            bad.validate(layout,1 << 20)
    with pytest.raises(ValueError,match='divide'):
        AttentionPlan(2,4,1,0,0,1,context_rotation=3).validate(layout,1 << 20)


@pytest.mark.parametrize('output',['sharded','replicated'])
def test_segment_rotation_lowers_and_simulates(tmp_path,output):
    chip = make_hardware(tmp_path/'chip',16,64)
    p = Attention(1,16,40,4,1,8)
    graph = Graph(chip); layout = KVLayout(p,16); cache = layout.allocate(graph)
    graph.tensor(0,'q',[16,32]); query = [Region(0,'q',0,0,16,32)]
    plan = AttentionPlan(2,8,2,4,0,1,output,context_rotation=4)
    result = compile_attention(graph,layout,plan,query,cache)
    sig = lambda rs: sorted((r.core,r.row,r.col,r.rows,r.cols) for r in rs)
    assert sig(result) == sig(endpoints(layout,plan)[1])
    meta = graph.operations[-1]['metadata']
    assert meta['context_rotation'] == 4
    assert meta['dram_write_bytes'] == 16*32*2*(2 if output == 'replicated' else 1)
    measured = graph.simulate(tmp_path/'run')['result']
    assert measured['operators']['attention']['flop_count'] == 2*meta['macs']+meta['vector_ops']

def test_dram_baseline_rotates_q_or_requests_without_replicating(tmp_path):
    from frontend.near_mem.methods import METHODS
    p = Attention(6,1,19,8,2,4)
    layout = KVLayout(p,8); q,k,v = operands(p); expected = dense(p,q,k,v)
    space = list(METHODS['dram'].attention(layout,1 << 20))
    assert all(plan.context_parts == 1 and plan.replica_bytes(p) == 0 for plan in space)
    for shape in ((6,1,19,8,2,4),(1,16,32,4,1,8)):
        rotating = KVLayout(Attention(*shape),8)
        norep = METHODS['ours_norep'].attention(rotating,1 << 20)
        assert norep and all(plan.merges == 1 for plan in norep)
        assert set(norep) < set(METHODS['ours'].attention(rotating,1 << 20))
    assert any(plan.context_parts > 1 for plan in METHODS['ours_norep'].attention(KVLayout(Attention(1,16,32,4,1,8),8),1 << 20))
    batch = [plan for plan in space if plan.batch]
    assert {plan.query_parts for plan in batch} == {2,4}
    for plan in batch:
        s = Schedule(layout,plan)
        np.testing.assert_allclose(s.replay(q,k,v),expected,atol=1e-12)
        assert s.buffer_peak() <= plan.sram_bytes(p)
    assert AttentionPlan(2,4,1,0,1,0,batch=True).replica_bytes(p) == 3*6*32*2
    chip = make_hardware(tmp_path/'chip',16,64)
    graph = Graph(chip); layout = KVLayout(p,16); cache = layout.allocate(graph)
    graph.tensor(0,'q',[6,32]); query = [Region(0,'q',0,0,6,32)]
    plan = AttentionPlan(4,1,1,0,1,0,dataflow='dram',batch=True)
    result = compile_attention(graph,layout,plan,query,cache)
    sig = lambda rs: sorted((r.core,r.row,r.col,r.rows,r.cols) for r in rs)
    assert sig(result) == sig(endpoints(layout,plan)[1])
    meta = graph.operations[-1]['metadata']
    assert meta['rotation_copy_bytes'] > 0
    measured = graph.simulate(tmp_path/'run')['result']
    assert measured['operators']['attention']['flop_count'] == 2*meta['macs']+meta['vector_ops']
