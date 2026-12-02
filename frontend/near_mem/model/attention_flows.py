"""Method-specific fused dataflows over the shared attention event IR.

The DRAM ring exchanges whole logical shards between local tiled computations.
Flash OS/WS use a fixed query/context grid and linear SRAM all-gathers; OS
keeps query state, WS keeps the gathered KV panel while streaming query waves.
Neither path writes the score matrix or changes persistent KV ownership.
"""
from math import ceil

from .attention import assignments, batch_lane
from .attention_schedule import Event, lane_core, packets
from ..tasks import Region


def query_waves(schedule, head, requests):
    """Per-wave Q tiles of a request block, keyed (head, request, lane, wave, segment)."""
    p,plan=schedule.layout.problem,schedule.plan
    blocks={(b,s,c):r for h,b,s,c,r in assignments(schedule.layout,plan) if h==head and b in requests}
    for wave in range(ceil(ceil(p.queries/plan.query_parts)/plan.query_tile)):
        result={}
        for (b,s,c),r in blocks.items():
            first=wave*plan.query_tile
            if first<r.rows:
                result[head,b,s,wave,c]=r.crop(r.row+first,r.col,min(plan.query_tile,r.rows-first),r.cols)
        yield result


def slot(schedule, kind, core, bank, r, origin):
    """DRAM scratch for a full logical shard; micro-tiles are views into it."""
    p=schedule.layout.problem
    cols=r.cols if kind=='kv' else 3*r.cols+4*p.group
    name=f'work_{kind}_{bank}'
    region=Region(core,name,r.row,0,r.rows,cols,r.row-origin,0)
    old=schedule.scratch.get((core,name),(0,cols))
    schedule.scratch[core,name]=(max(old[0],region.local_row+r.rows),cols)
    return region


def q_origin(schedule, first, key):
    """Scratch row origin of a Q lane block; stacked requests of a block get disjoint rows."""
    p=schedule.layout.problem
    return first*p.queries+key[2]*ceil(p.queries/schedule.plan.query_parts)


def dram_lane(schedule, key, stage):
    """Lane of a DRAM-ring Q block at ``stage``: shifted, or batch-rotated by request."""
    plan=schedule.plan
    if plan.batch:
        return batch_lane(schedule.layout,plan,key[1],stage)
    return (key[2]+stage*plan.query_shift)%plan.query_parts


def copy_blocks(schedule, time, copies):
    """Issue at most one chunk per endpoint per step into read/send/store banks."""
    available={}; end=time
    for kind,key,r,src,dst in copies:
        t=max(time,available.get(src.core,time),available.get(dst.core,time))
        schedule.events.append(Event(t,kind,src.core,key,r,storage=dst,source=src))
        available[src.core]=available[dst.core]=t+1
        end=max(end,t+3)
    return end


def build_dram(schedule):
    """Rotate whole DRAM shards, independently of the SRAM micro-tile size.

    Batch rotation lands each request's Q/state block in the next lane's DRAM.
    """
    layout,plan=schedule.layout,schedule.plan; p=layout.problem
    pq,pc=plan.query_parts,plan.context_parts
    core=lambda h,b,s,c:lane_core(layout,plan,h,b,s,c)
    for h in range(p.kv_heads):
        time=0; drained=0
        for requests in schedule.request_blocks():
            first=requests[0]
            waves=list(query_waves(schedule,h,requests)); qstorage={}
            held={(b,c,lane):[((h,b,c,j,lane),r,r) for j,r in enumerate(rs)]
                  for b in requests for c in range(pc)
                  for lane,rs in enumerate(packets(layout,plan,h,b,c,schedule.cache))}
            for stage in range(pq):
                # Read-only whole-block copies may overlap all computations
                # in this rotation stage, not just its final micro-tile.
                copies=[]; following={}
                if stage<pq-1 and plan.kv_shift:
                    for (b,c,lane),items in held.items():
                        dest=(lane+plan.kv_shift)%pq; next_items=[]
                        for key,r,src in items:
                            origin=b*p.context+p.context*(c*pq+key[-1])//(pq*pc)-(b-first)*p.context
                            dst=slot(schedule,'kv',core(h,b,dest,c),(stage+1)%2,r,origin)
                            copies.append(('kv_copy',key,r,src,dst)); next_items.append((key,r,dst))
                        following[b,c,dest]=next_items
                copy_end=copy_blocks(schedule,time,copies)
                run=dram_kv_outer if plan.loop=='kv' else dram_q_outer
                time,drained=run(schedule,h,time,drained,stage,waves,held,qstorage,first)
                time=max(time,copy_end)+1
                if following:held=following
                if stage<pq-1 and plan.query_shift:
                    copies=[]
                    for regions in waves:
                        for key,r in regions.items():
                            dest=dram_lane(schedule,key,stage+1)
                            dst=slot(schedule,'q',core(h,key[1],dest,key[-1]),(stage+1)%2,r,q_origin(schedule,first,key))
                            copies.append(('q_copy',key,r,qstorage[key],dst)); qstorage[key]=dst
                    time=copy_blocks(schedule,time,copies)+1


def dram_q_outer(schedule, h, time, drained, stage, waves, held, qstorage, first):
    """Q waves outer inside one DRAM stage; a single tile per lane stays resident."""
    layout,plan=schedule.layout,schedule.plan; emit=schedule.events.append; pq=plan.query_parts
    core=lambda b,s,c:lane_core(layout,plan,h,b,s,c)
    position=lambda key:dram_lane(schedule,key,stage)
    resident=max(map(len,held.values()))==1; live={}; computed=time
    for regions in waves:
        positions={key:position(key) for key in regions}
        for key,r in regions.items():
            emit(Event(time,'q_load' if stage==0 else 'q_restore',core(key[1],positions[key],key[-1]),key,r,
                       storage=qstorage.get(key)))
        start=time+3
        active=[(key,r,core(key[1],positions[key],key[-1]),held[key[1],key[-1],positions[key]])
                for key,r in regions.items()]
        count=max((len(items) for _,_,_,items in active),default=0)
        for j in range(count):
            load=start if j==0 else start+2+4*(j-1)
            update=start+2+4*j
            for q,r,owner,items in active:
                if j>=len(items):continue
                k,kv,src=items[j]
                if (owner,k) not in live:
                    emit(Event(load,'kv_restore',owner,k,kv,storage=src))
                emit(Event(update,'update',owner,q,r,other=k))
                if resident:live[owner,k]=update+4
                else:emit(Event(update+4,'kv_drop',owner,k))
        time=computed=start+2+4*count
        if stage==pq-1:
            done=time+2; time=max(done,drained); drained=schedule.finish(done,positions,regions)
        else:
            for key,r in regions.items():
                owner=core(key[1],positions[key],key[-1])
                target=qstorage.get(key) or slot(schedule,'q',owner,0,r,q_origin(schedule,first,key))
                emit(Event(time,'q_save',owner,key,r,storage=target)); qstorage[key]=target
            time+=3
    for (owner,k),_ in live.items():
        emit(Event(computed,'kv_drop',owner,k))
    return time,drained


def dram_kv_outer(schedule, h, time, drained, stage, waves, held, qstorage, first):
    """KV tiles outer inside one DRAM stage: each tile is restored once and
    every Q wave visits it, spilling online state between tiles."""
    layout,plan=schedule.layout,schedule.plan; emit=schedule.events.append; pq=plan.query_parts
    core=lambda b,s,c:lane_core(layout,plan,h,b,s,c)
    position=lambda key:dram_lane(schedule,key,stage)
    needed={(key[1],key[-1],position(key)) for regions in waves for key in regions}
    count=max(1,*(len(held[x]) for x in needed))
    def restore(at,j):
        for b,c,lane in needed:
            items=held[b,c,lane]
            if j<len(items):
                k,kv,src=items[j]
                emit(Event(at,'kv_restore',core(b,lane,c),k,kv,storage=src))
    restore(time,0)
    for j in range(count):
        for w,regions in enumerate(waves):
            final=stage==pq-1 and j==count-1
            visit={key:r for key,r in regions.items()
                   if final or j==0 and stage==0 or j<len(held[key[1],key[-1],position(key)])}
            positions={key:position(key) for key in regions}
            for key,r in visit.items():
                fresh=stage==0 and j==0
                emit(Event(time,'q_load' if fresh else 'q_restore',core(key[1],positions[key],key[-1]),key,r,
                           storage=None if fresh else qstorage[key]))
            start=time+3
            if w+1==len(waves) and j+1<count:
                restore(start,j+1)
            for key,r in visit.items():
                items=held[key[1],key[-1],positions[key]]
                if j<len(items):
                    emit(Event(start,'update',core(key[1],positions[key],key[-1]),key,r,other=items[j][0]))
            end=start+4
            if w+1==len(waves):
                for b,c,lane in needed:
                    items=held[b,c,lane]
                    if j<len(items):emit(Event(end,'kv_drop',core(b,lane,c),items[j][0]))
            if final:
                done=end+2; time=max(done,drained)
                drained=schedule.finish(done,{key:positions[key] for key in visit},visit)
            else:
                for key,r in visit.items():
                    owner=core(key[1],positions[key],key[-1])
                    target=qstorage.get(key) or slot(schedule,'q',owner,0,r,q_origin(schedule,first,key))
                    emit(Event(end,'q_save',owner,key,r,storage=target)); qstorage[key]=target
                time=end
    return time,drained


def gather_kv(schedule, time, head, request, pieces, turn):
    """Read single-copy slabs, then line all-gather before any tile update."""
    layout,plan=schedule.layout,schedule.plan; emit=schedule.events.append
    gathered={}
    for c,lanes in enumerate(pieces):
        members=[lane_core(layout,plan,head,request,s,c) for s in range(plan.query_parts)]
        for origin,tiles in enumerate(lanes):
            if turn>=len(tiles):continue
            r=tiles[turn]; key=(head,request,c,turn,origin)
            emit(Event(time,'kv_load',r.core,key,r))
            if r.core!=members[origin]:
                emit(Event(time+1,'kv_move',r.core,key,r,members[origin]))
            for direction in (-1,1):
                for hop in range(1,len(members)):
                    dest=origin+direction*hop
                    if not 0<=dest<len(members):break
                    emit(Event(time+1+hop,'kv_send',members[dest-direction],key,r,members[dest]))
            gathered[key]=r
    return time+plan.query_parts+2,gathered


def build_flash(schedule):
    """Fixed gather dataflow, with Q-state or gathered-KV stationary loops."""
    layout,plan=schedule.layout,schedule.plan; p=layout.problem
    emit=schedule.events.append; pq,pc=plan.query_parts,plan.context_parts
    def queries(time,regions,storage,restore):
        for key,r in regions.items():
            emit(Event(time,'q_restore' if restore else 'q_load',r.core,key,r,storage=storage.get(key)))
        return time+(3 if restore else pc+3)
    def update(time,regions,gathered):
        index={(k[1],k[2],k[-1]):k for k in gathered}
        for origin in range(pq):
            for q,r in regions.items():
                k=index.get((q[1],q[-1],origin))
                if k is not None:
                    emit(Event(time,'update',r.core,q,r,other=k))
            time+=4
        return time
    def drop(time,gathered):
        for key,r in gathered.items():
            h,b,c,_,_=key
            for lane in range(pq):
                emit(Event(time,'kv_drop',lane_core(layout,plan,h,b,lane,c),key))
    for h in range(p.kv_heads):
        time=0; drained=0
        for requests in schedule.request_blocks():
            first=requests[0]
            pieces={b:[packets(layout,plan,h,b,c,schedule.cache) for c in range(pc)] for b in requests}
            count=max(len(rs) for lanes in pieces.values() for segment in lanes for rs in segment)
            waves=list(query_waves(schedule,h,requests))
            def gather(at,turn):
                ready=at; gathered={}
                for b in requests:
                    end,part=gather_kv(schedule,at,h,b,pieces[b],turn)
                    ready=max(ready,end); gathered.update(part)
                return ready,gathered
            def finish(time,drained,regions):
                done=time+2
                return max(done,drained),schedule.finish(done,{key:key[2] for key in regions},regions)
            if plan.dataflow=='flash_os':
                # A single gathered panel stays resident across Q waves.
                resident=count==1
                if resident:ready,gathered=gather(time,0)
                for w,regions in enumerate(waves):
                    time=queries(time,regions,{},False)
                    if not resident:ready,gathered=gather(time,0)
                    for turn in range(count):
                        time=max(time,ready)
                        next_panel=gather(time,turn+1) if turn+1<count else None
                        time=update(time,regions,gathered)
                        if not resident or w+1==len(waves):drop(time,gathered)
                        if next_panel:ready,gathered=next_panel
                    time,drained=finish(time,drained,regions)
            else:
                storage={}; ready,gathered=gather(time,0)
                for turn in range(count):
                    time=max(time,ready)
                    next_panel=gather(time,turn+1) if turn+1<count else None
                    for regions in waves:
                        time=queries(time,regions,storage,turn>0)
                        time=update(time,regions,gathered)
                        if turn==count-1:
                            time,drained=finish(time,drained,regions)
                        else:
                            for key,r in regions.items():
                                dst=slot(schedule,'q',r.core,0,r,q_origin(schedule,first,key))
                                emit(Event(time,'q_save',r.core,key,r,storage=dst)); storage[key]=dst
                            time+=3
                    drop(time,gathered)
                    if next_panel:ready,gathered=next_panel


def build_batch(schedule):
    """Decode Q rotation over requests with owner-local, never-moving KV.

    A block stacks ``requests`` requests on every lane core; each starts on
    lane ``batch_lane`` of every context segment. Stage k loads the visiting
    requests' tiles of the lane's context part, prefetching the next tile,
    stage or block at the current update. Q and its state move after the
    stage's last update.
    """
    layout,plan = schedule.layout,schedule.plan; p = layout.problem
    pq,pc = plan.query_parts,plan.context_parts
    emit = schedule.events.append
    blocks = {(h,b,c):r for h,b,_,c,r in assignments(layout,plan)}
    def core(h,b,k,c):
        return lane_core(layout,plan,h,b,batch_lane(layout,plan,b,k),c)
    def load(h,pieces,k,j,at):
        for (b,c),lanes in pieces.items():
            lane = batch_lane(layout,plan,b,k); tiles = lanes[lane]
            if j < len(tiles):
                r = tiles[j]; kv = (h,b,c,j,lane)
                emit(Event(at,'kv_load',r.core,kv,r))
                if core(h,b,k,c) != r.core:
                    emit(Event(at+1,'kv_move',r.core,kv,r,core(h,b,k,c)))
    groups = schedule.request_blocks()
    for h in range(p.kv_heads):
        t = 0; drained = 0
        work = [{(b,c):packets(layout,plan,h,b,c,schedule.cache) for b in requests for c in range(pc)}
                for requests in groups]
        load(h,work[0],0,0,t+2)
        for g,(requests,pieces) in enumerate(zip(groups,work)):
            turns = max(len(tiles) for lanes in pieces.values() for tiles in lanes)
            for b,c in pieces:
                r = blocks[h,b,c]
                emit(Event(t,'q_load',r.core,(h,b,0,0,c),r))
            u = t+5
            for k in range(pq):
                for j in range(turns):
                    at = u+4*j
                    # Prefetch the next tile: same stage, next stage, or the
                    # next request block's first stage.
                    if j+1 < turns:
                        load(h,pieces,k,j+1,at)
                    elif k+1 < pq:
                        load(h,pieces,k+1,0,at)
                    elif g+1 < len(groups):
                        load(h,work[g+1],0,0,at)
                    for (b,c),lanes in pieces.items():
                        lane = batch_lane(layout,plan,b,k)
                        if j < len(lanes[lane]):
                            kv = (h,b,c,j,lane)
                            emit(Event(at,'update',core(h,b,k,c),(h,b,0,0,c),blocks[h,b,c],other=kv))
                            emit(Event(at+4,'kv_drop',core(h,b,k,c),kv))
                end = u+4*turns
                if k+1 < pq:
                    for b,c in pieces:
                        emit(Event(end,'q_move',core(h,b,k,c),(h,b,0,0,c),blocks[h,b,c],core(h,b,k+1,c)))
                    u = end+2
            # The next block's Q loads and updates overlap this block's
            # segment merges; its first KV tiles were prefetched above.
            done = end+2
            qpos = {(h,b,0,0,c):batch_lane(layout,plan,b,pq-1) for b,c in pieces}
            t = max(done,drained)
            drained = schedule.finish(done,qpos,{key:blocks[h,key[1],key[-1]] for key in qpos})
