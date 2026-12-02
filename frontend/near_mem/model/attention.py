"""Static sharded KV and fused MHA/GQA for prefill and one decode step.

KV placement is decided once per workload and never remapped during decode:
each KV head owns a contiguous group of cores and every request's context is
split into contiguous near-equal shards inside that head's group. Heads act
as independent parallel operators; there is no runtime re-layout cost.

The fused compiler streams every KV shard from its owner. Query/context
partitions determine spatial work and replicated Q; independent packet shifts
rotate Q with online state, paired K/V, or both. The common schedule provides
numeric replay and ATLAS lowering, including the resulting output layout.
"""
from dataclasses import dataclass, replace
from math import ceil, gcd, isqrt

from ..tasks import Region, window
from ..gemm.space import divisors
from ..output import root_index, destinations


@dataclass(frozen=True)
class Attention:
    batch: int
    queries: int
    context: int  # Includes the newly appended query tokens.
    query_heads: int
    kv_heads: int
    head_dim: int
    causal: bool = True

    def __post_init__(self):
        if min(self.batch, self.queries, self.context, self.query_heads, self.kv_heads, self.head_dim) < 1:
            raise ValueError('Attention dimensions must be positive')
        if self.context < self.queries or self.query_heads % self.kv_heads:
            raise ValueError('Invalid context length or GQA head ratio')

    @property
    def group(self):
        return self.query_heads//self.kv_heads

    @property
    def hidden(self):
        return self.query_heads*self.head_dim


class KVLayout:
    """Static head-partitioned KV sharding.

    ``head_group(head)`` returns the contiguous core range owning ``head``;
    ``shard(request, head, core)`` returns that request's contiguous token
    range inside the group. Attention reads these ranges and the QKV append
    writes the newest tokens into them; the physical map is identical on
    both sides.
    """
    def __init__(self, problem, cores):
        if cores % problem.kv_heads:
            raise ValueError('Head-partitioned KV requires cores divisible by kv_heads')
        self.problem = problem
        self.cores = cores
        self.group_cores = cores//problem.kv_heads
        self.shard_cores = min(self.group_cores, problem.context)
        # Number of shard cores that hold one extra context token.
        self.extra = problem.context % self.shard_cores
        self.base = problem.context//self.shard_cores
        # Per-core KV rows: a core serves one head and ``base`` or ``base+1``
        # tokens of every request's context.
        self.capacity = problem.batch*(self.base + bool(self.extra))
        self._slices = {}

    def head_group(self, head):
        """Contiguous core range ``[start, end)`` owning ``head``."""
        start = head*self.group_cores
        return start, start+self.group_cores

    def shard_index(self, request, head, core):
        """Rank of ``core`` inside ``(request, head)``'s shard set, or None."""
        start, end = self.head_group(head)
        if not start <= core < end:
            return None
        # Rotate the shard start by request so different requests do not all
        # begin on the same group core.
        offset = (core-start - request*self.shard_cores) % self.group_cores
        return offset if offset < self.shard_cores else None

    def shard(self, request, head, core):
        """(start, length) of this request's context owned by ``core``."""
        s = self.shard_index(request, head, core)
        if s is None:
            return None
        return s*self.base + min(s, self.extra), self.base + (s < self.extra)

    def token_owner(self, request, head, token):
        """Core that owns one context token under contiguous sharding."""
        head_start, _ = self.head_group(head)
        lead = self.extra*(self.base+1)
        s = token//(self.base+1) if token < lead else self.extra + (token-lead)//self.base
        return head_start + (request*self.shard_cores + s) % self.group_cores

    def token_slot(self, request, head, token):
        """Physical KV row of one token inside its owner's partition."""
        core = self.token_owner(request, head, token)
        start, _ = self.shard(request, head, core)
        return request*(self.base + bool(self.extra)) + token - start

    def regions(self, name='kv'):
        """Where each (head, request, shard) context slice lives.

        A core serves a single KV head; K and V are two column halves of width
        ``head_dim`` in one row per (request, token).
        """
        p = self.problem; regions = []
        for head in range(p.kv_heads):
            for request in range(p.batch):
                for core in range(*self.head_group(head)):
                    piece = self.shard(request, head, core)
                    if piece is None:
                        continue
                    start, length = piece
                    slot = request*(self.base + bool(self.extra))
                    regions.append(Region(core, name, request*p.context+start,
                                          head*2*p.head_dim, length, 2*p.head_dim, slot, 0))
        return regions

    def slices(self, head, request, cache=None):
        """The regions of ``cache`` (default ``regions()``) holding one (head, request) context."""
        key = id(cache)
        if key not in self._slices:
            index = {}
            for r in self.regions() if cache is None else cache:
                index.setdefault((r.col//(2*self.problem.head_dim), r.row//self.problem.context), []).append(r)
            self._slices[key] = (cache, index)  # holds ``cache``, so its id stays unique
        return self._slices[key][1].get((head, request), [])

    def allocate(self, graph, name='kv'):
        """Create the physical KV tensor on every core and return its regions."""
        for core in range(self.cores):
            graph.tensor(core, name, [self.capacity, 2*self.problem.head_dim])
        return self.regions(name)

    def appended(self, qkv, cache):
        """(source, target) regions moving the newest K/V projection rows into the cache."""
        p = self.problem; source = []; target = []
        # Historical KV is already covered by the cache; only the last
        # ``queries`` rows of each request's context are appended.
        for request in range(p.batch):
            box = Region(0, '', request*p.context+p.context-p.queries, 0,
                         p.queries, 2*p.kv_heads*p.head_dim)
            target.extend(x for r in cache if (x := r.intersect(box)) is not None)
            for head in range(p.kv_heads):
                for half in range(2):
                    columns = p.hidden + (half*p.kv_heads+head)*p.head_dim
                    pieces = window(qkv, request*p.queries, columns, p.queries, p.head_dim)
                    source.extend(replace(r, row=r.row+request*p.context+p.context-p.queries,
                                          col=r.col+(2*head+half)*p.head_dim) for r in pieces)
        return source, target

    def append(self, graph, qkv, cache, name='kv_append'):
        source, target = self.appended(qkv, cache)
        graph.convert(name, source, target)
        return target


@dataclass(frozen=True)
class AttentionPlan:
    """Spatial query/context partitions and temporal packet shifts.

    A query packet carries Q and its online (m,l,U) state. A KV packet carries
    paired K/V. Shifts are logical lanes inside a context segment. The DRAM
    dataflow lands temporary copies without changing persistent KV homes;
    Flash dataflows gather instead of shifting either packet.

    ``requests`` stacks that many requests on every lane core. A request block
    fills the head group with disjoint request groups and runs in lockstep
    (``block``); blocks run in sequence. ``batch`` extends the query axis
    over requests (decode, ring): every request's whole Q starts on one lane of
    each context segment and visits each lane's owner-local KV, while KV never
    moves. ``loop`` orders Q waves and KV turns: 'q' keeps Q/state outer (a
    single KV turn stays resident across waves), 'kv' keeps each KV turn outer
    and spills the waves' online state to DRAM between turns.

    ``context_rotation`` is Q/state's temporal factor across segments: groups
    of that many adjacent segments split each lane's Q into sub-pieces that
    visit every segment of the group (KV rotates inside each segment), so only
    ``merges`` = context_parts/context_rotation replicas merge. Rotating Q at
    both levels would equal one longer ring, so the inner ring keeps Q fixed.
    """
    query_parts: int = 1
    context_parts: int = 1
    query_tile: int = 1
    kv_tile: int = 0
    query_shift: int = 0
    kv_shift: int = 1
    output: str = 'sharded'
    dataflow: str = 'ring'
    batch: bool = False
    requests: int = 1
    loop: str = 'q'
    context_rotation: int = 1

    @property
    def merges(self):
        """Segments that hold copies of the same Q rows and merge their states."""
        return self.context_parts//self.context_rotation

    def sub_rows(self, problem):
        """Q rows of one lane sub-piece (a lane block split over rotating segments)."""
        return ceil(ceil(problem.queries/self.query_parts)/self.context_rotation)

    def replica_bytes(self, problem):
        """Bytes of Q copies beyond one: segments that later merge each hold the same Q rows."""
        return (self.merges-1)*problem.batch*problem.queries*problem.hidden*2

    @property
    def global_query(self):
        return self.dataflow in ('t10', 'flash_os', 'flash_ws')

    @property
    def flash(self):
        return self.dataflow.startswith('flash_')

    def groups(self, layout):
        """Disjoint lane-core groups (query_parts x context_parts cores) in one head group."""
        return layout.group_cores//(self.query_parts*self.context_parts)

    def unit(self, layout):
        """Requests per block for each request stacked on a lane core."""
        return self.groups(layout)*(self.query_parts if self.batch else 1)

    def block(self, layout):
        """Requests that run concurrently in one block."""
        return min(layout.problem.batch, self.requests*self.unit(layout))

    def tile_rows(self, problem):
        """Q rows (query tokens x group heads x stacked requests) one lane core updates per step."""
        return self.requests*min(self.query_tile, self.sub_rows(problem))*problem.group

    def tile_tokens(self, problem):
        return self.kv_tile or ceil(problem.context/(self.query_parts*self.context_parts))

    def sram_bytes(self, problem):
        q = self.tile_rows(problem)
        k = self.tile_tokens(problem)
        d = problem.head_dim
        n = self.requests
        # Two Q/state banks, score scratch, output scratch and four KV banks
        # (local owner staging plus incoming/outgoing packets at ragged edges)
        # for each stacked request. A rotating Q needs a third Q/state bank
        # while the previous wave or block still merges its segments. A
        # gather retains every lane's KV contribution, including the next
        # gathered panel. A DRAM ring retains only computation/transfer tiles.
        rotating = self.query_shift or self.context_rotation > 1
        banks = 3 if rotating and self.merges > 1 and self.dataflow != 'dram' else 2
        total=8*banks*(q*d + q) + 16*k*d*n*(self.query_parts if self.flash else 1) + 4*q*k
        if self.dataflow=='dram':
            # Read/send/store is a three-stage DMA pipeline, independent of
            # the two local compute banks. Q/state copies follow their writes.
            total+=max(8*k*d*n,(12*q*d+16*q) if self.query_shift else 0)
        return total

    def validate(self, layout, sram):
        if self.context_rotation < 1 or self.context_parts % self.context_rotation:
            raise ValueError('Segment rotation must divide the context partitions')
        root_index(self.output,self.merges,self.merges-1)
        if self.dataflow not in ('ring', 'dram', 't10', 'flash_os', 'flash_ws'):
            raise ValueError('Unknown fused attention dataflow')
        p = self.query_parts; q = layout.problem
        if self.loop not in ('q', 'kv') or self.flash and self.loop != 'q':
            raise ValueError('Unknown loop order; Flash fixes its loop by dataflow (OS/WS)')
        if min(p, self.context_parts, self.query_tile, self.requests) < 1 or self.kv_tile < 0:
            raise ValueError('Attention tile/partition sizes must be positive')
        r = self.context_rotation
        if r > 1 and (self.dataflow != 'ring' or self.batch or p < 2 or self.query_shift
                      or ceil(q.queries/p) < r):
            raise ValueError('Segment rotation moves Q sub-pieces over KV-rotating segment rings')
        if self.loop == 'kv' and ceil(self.sub_rows(q)/self.query_tile) < 2:
            raise ValueError('A KV-outer loop needs several Q waves to visit each turn')
        if self.batch and (self.dataflow not in ('ring', 'dram') or q.queries != 1 or not 1 < p <= q.batch
                           or (self.query_shift, self.kv_shift) != (1, 0) or self.query_tile != 1 or self.loop != 'q'):
            raise ValueError('Batch rotation moves whole decode Q over fixed KV lanes')
        if p*self.context_parts > layout.group_cores or (p > q.queries and self.dataflow != 'dram'
                                                          and not self.batch):
            raise ValueError('Attention partitions exceed cores or query length')
        if (self.requests-1)*self.unit(layout) >= q.batch:
            raise ValueError('Request block stacks more requests than the batch holds')
        if not 0 <= self.query_shift < p or not 0 <= self.kv_shift <= max(1,p-1):
            raise ValueError('Invalid rotation shift')
        if self.flash and (self.query_shift or self.kv_shift):
            raise ValueError('Flash attention gathers operands; it does not rotate them')
        if not self.flash and gcd(self.query_shift-self.kv_shift,p) != 1:
            raise ValueError('Relative rotation must cover every Q/KV pair')
        if self.dataflow == 'dram' and layout.group_cores > 1 and p == 1:
            raise ValueError('DRAM baseline requires an actual rotation')
        if self.sram_bytes(layout.problem) > sram:
            raise ValueError('Fused attention live SRAM exceeds capacity')


def stacks(batch, groups):
    """Searched requests per lane core: powers of two up to filling the batch."""
    return sorted({min(ceil(batch/groups),x) for x in (1,2,4,8,16)})


def turns(layout, plan):
    """KV turns of the longest lane (owner shard edges also split tiles)."""
    from .attention_schedule import packets
    return max(len(tiles) for c in range(plan.context_parts) for tiles in packets(layout,plan,0,0,c))


def plans(layout, sram, rotation=True, joint=True, dataflow='ring', replicate=True):
    """Nested spaces: context parallelism, KV rotation, then Q/joint rotation.

    Search relative unit shifts in both orientations and their single-side
    limits; this is a finite subset, not every coprime rotation schedule.
    Every point also chooses requests per lane core (stacked only once a
    request's lane Q is a single tile) and, when several Q waves meet several
    KV turns, the loop order. ``replicate=False`` keeps only plans whose
    context segments rotate Q instead of copying it (``merges == 1``).
    """
    p = layout.problem
    flash = dataflow.startswith('flash_')
    grid = max(d for d in divisors(layout.group_cores) if d <= min(isqrt(layout.group_cores),p.queries))
    for pq in (grid,) if flash else divisors(layout.group_cores) if rotation else (1,):
        if pq > p.queries and dataflow != 'dram':
            continue
        if dataflow == 'dram' and layout.group_cores > 1 and pq == 1:
            continue
        shifts = [(0,1)]
        if flash:
            shifts = [(0,0)]
        elif joint and rotation and pq > 1 and p.queries > 1:
            shifts = list(dict.fromkeys(shifts+[(1,0)]+[(a,(a+d)%pq) for a in range(1,pq) for d in (-1,1)]))
        for pc,rot in ((layout.group_cores//pq,1),) if flash else (
                (pc,rot) for pc in divisors(layout.group_cores//pq) for rot in divisors(pc)
                if (replicate or rot == pc)
                and (rot == 1 or dataflow == 'ring' and joint and rotation and 1 < pq and rot <= ceil(p.queries/pq))):
            local = ceil(ceil(p.queries/pq)/rot)
            for n in stacks(p.batch,layout.group_cores//(pq*pc)):
                for tq in sorted({min(local,x) for x in (1,4,8,16,32,64,128)}):
                    # Stacking requests widens a lane's Q tile across requests.
                    # While one request still has several waves, a taller
                    # single-request tile is the same-SRAM choice with KV reuse.
                    if n > 1 and tq < local:
                        continue
                    # Tile rule and SRAM accounting are identical for every method.
                    for loop in ('q',) if flash or ceil(local/tq) == 1 else ('q','kv'):
                        for a,b in shifts if rot == 1 else [(0,1)]:
                            for kv in (0, *(1 << i for i in range(p.context.bit_length(), -1, -1))):
                                plan = AttentionPlan(pq,pc,tq,kv,a,b,dataflow=dataflow,requests=n,loop=loop,
                                                     context_rotation=rot)
                                if plan.sram_bytes(p) <= sram:
                                    # With a single KV turn both loops are the same schedule.
                                    if loop == 'q' or turns(layout,plan) > 1:
                                        yield plan
                                    break
    if dataflow in ('ring', 'dram') and p.queries == 1 and p.batch > 1 and rotation and joint:
        yield from batch_plans(layout, sram, dataflow, replicate)


def batch_plans(layout, sram, dataflow='ring', replicate=True):
    """Decode Q rotation over requests: pq>1 lanes x pc segments, stacked requests per lane core.

    pq=1 (batched context parallelism, Q replicated over segments) is the
    ordinary request-block plan of every ring method.
    """
    p = layout.problem
    for pq in divisors(layout.group_cores):
        if not 1 < pq <= p.batch:
            continue
        for pc in divisors(layout.group_cores//pq) if replicate else (1,):
            for n in stacks(p.batch,layout.group_cores//pc):
                for kv in (0, *(1 << i for i in range(p.context.bit_length(), -1, -1))):
                    plan = AttentionPlan(pq,pc,1,kv,1,0,dataflow=dataflow,batch=True,requests=n)
                    if plan.sram_bytes(p) <= sram:
                        yield plan
                        break


def batch_lane(layout, plan, request, stage=0):
    """Lane of a batch-rotated request; each lane starts with ``requests`` per group."""
    return (request//plan.groups(layout)+stage*plan.query_shift) % plan.query_parts


def lane_core(layout, plan, head, request, lane, segment):
    start,_ = layout.head_group(head)
    pq,pc = plan.query_parts,plan.context_parts
    if plan.batch:
        # Fixed KV: lane/segment cores follow context-part ownership, part = segment*pq+lane.
        return start+((request%plan.groups(layout))*pq*pc+segment*pq+lane)%layout.group_cores
    return start+((request*pq+lane)*pc+segment)%layout.group_cores


def root_default(plan, request):
    """Sharded merge owner among the replicas; stacked or rotated requests spread it."""
    m = plan.merges
    return (m-1+request)%m if plan.batch or plan.requests > 1 else m-1


def segment_at(plan, segment, stage):
    """Segment holding, at outer stage ``stage``, the Q sub-piece that started on ``segment``."""
    r = plan.context_rotation
    return segment-segment%r+(segment+stage)%r


def assignments(layout, plan):
    """Initial query regions, replicated over independent context segments."""
    p = layout.problem; pq,pc = plan.query_parts,plan.context_parts
    groups = ceil(p.queries/pq); width = p.group*p.head_dim
    for head in range(p.kv_heads):
        for request in range(p.batch):
            if plan.batch:
                lane = batch_lane(layout,plan,request)
                for c in range(pc):
                    core = lane_core(layout,plan,head,request,lane,c)
                    yield head,request,0,c,Region(core,'',request*p.queries,head*width,p.queries,width)
                continue
            sub = plan.sub_rows(p)
            for s in range(pq):
                rows = min(groups,p.queries-s*groups)
                for c in range(pc):
                    # Segment c starts with sub-piece c % context_rotation of lane s.
                    first = (c%plan.context_rotation)*sub
                    count = min(sub,rows-first) if plan.context_rotation > 1 else rows
                    if count <= 0:
                        continue
                    core = lane_core(layout,plan,head,request,s,c)
                    yield head,request,s,c,Region(core,'',request*p.queries+s*groups+first,head*width,count,width)


def query_homes(layout):
    """A single, plan-independent copy of Q, row-sharded within each head group."""
    p = layout.problem; width = p.group*p.head_dim
    for head in range(p.kv_heads):
        start,_ = layout.head_group(head)
        for b in range(p.batch):
            for c in range(layout.group_cores):
                lo,hi = p.queries*c//layout.group_cores,p.queries*(c+1)//layout.group_cores
                if hi > lo:
                    yield Region(start+c,'',b*p.queries+lo,head*width,hi-lo,width)


def endpoints(layout, plan):
    from .attention_schedule import packets
    blocks = list(assignments(layout,plan)); output = []
    r = plan.context_rotation
    for h,b,s,c,region in blocks:
        if c >= r:
            continue
        # Replicas of this Q block start on segments c, c+r, ...; after r-1
        # outer stages each sits on segment_at(..., r-1) of its group.
        cores=[]
        for segment in range(c,plan.context_parts,r):
            if plan.batch:
                lane = batch_lane(layout,plan,b,plan.query_parts-1)
            else:
                rounds = 1 if plan.dataflow == 'dram' else max(map(len,packets(layout,plan,h,b,segment)))
                lane = (s+rounds*(plan.query_parts-1)*plan.query_shift)%plan.query_parts
            cores.append(lane_core(layout,plan,h,b,lane,segment_at(plan,segment,r-1)))
        output.extend(replace(region,core=core) for core in destinations(plan.output,cores,root_default(plan,b)))
    return list(query_homes(layout)) if plan.global_query else [x for *_,x in blocks],output


def compile_attention(graph, layout, plan, query, cache, name='attention'):
    from .attention_schedule import Schedule
    plan.validate(layout,graph.sram)
    return Schedule(layout,plan,cache).lower(graph,query,name)


def build_attention(problem, chip, plan, placed=False):
    """Single-operator graph shared by proxy and simulation.

    Q starts with one row-sharded copy, or already in the consumer layout
    for whole-graph search (whose edges account for distribution separately).
    """
    from ..tasks import Graph
    graph = Graph(chip); layout = KVLayout(problem,graph.cores)
    cache = layout.allocate(graph); rows = problem.batch*problem.queries
    regions = endpoints(layout,plan)[0] if placed else [
        Region(c,'',rows*c//graph.cores,0,rows*(c+1)//graph.cores-rows*c//graph.cores,problem.hidden)
        for c in range(graph.cores) if rows*(c+1)//graph.cores>rows*c//graph.cores]
    query = []
    for i,r in enumerate(regions):
        name = f'query_{i}'
        graph.tensor(r.core,name,[r.rows,r.cols]); query.append(replace(r,name=name))
    compile_attention(graph,layout,plan,query,cache)
    return graph
