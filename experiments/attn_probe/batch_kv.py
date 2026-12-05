"""Prototype: request-partitioned KV (each request's whole context on one core).

``patch()`` makes ``KVLayout`` assign request r of a KV head to group core
``r % group_cores`` instead of splitting every request's tokens over the
group, and keeps only attention plans that run each request where its KV
lives (``context_parts == 1``): other plans would stream whole remote
contexts, which the shard-based SRAM accounting does not cover. Not part of
the compiler; for probing the decode attention space only.
"""
from frontend.near_mem import methods as M
from frontend.near_mem.model import attention as A

_original = A.KVLayout.__init__
_plans = A.plans


def _request_partitioned(self, problem, cores):
    _original(self, problem, cores)
    self.shard_cores = 1
    self.extra = 0
    self.base = problem.context
    self.capacity = problem.batch*problem.context


def _local_plans(*args, **kwargs):
    return (p for p in _plans(*args, **kwargs) if p.context_parts == 1)


def patch():
    A.KVLayout.__init__ = _request_partitioned
    A.plans = M.attention_plans = _local_plans
