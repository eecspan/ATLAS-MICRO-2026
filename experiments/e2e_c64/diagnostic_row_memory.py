"""White-box diagnostic only, NOT a proposed deployable cost model.

Row-batch DRAM service approximation from local HBDRAM timing constraints.

No Ramulator calls or per-cycle/request scheduling. Consecutive requests to a
row are aggregated; finite controller queues, refresh and read/write policy
interleaving are omitted. Open rows persist across batches, as in the backend.
"""
from collections import Counter
import re

import yaml

from frontend.near_mem.sim import ROOT, hardware


class RowMemory:
    def __init__(self, chip, backend):
        self.backend = backend
        arch, _, paths = hardware(chip)
        memory = yaml.safe_load(paths[1].read_text())['MemorySystem']
        dram = memory['DRAM']
        if dram['impl'] != 'HBDRAM' or memory['Controller']['RowPolicy']['impl'] != 'OpenRowPolicy':
            raise ValueError('Row proxy requires single-bank HBDRAM with open-row policy')
        source = (ROOT/'simulator/src/dram/ramulator2/src/dram/impl/HB-DRAM.cpp').read_text()
        names = re.search(r'm_timings\s*=\s*\{(.*?)\};',source,re.S)
        preset = re.search(r'\{"'+re.escape(dram['timing']['preset'])+r'",\s*\{([^}]+)\}',source)
        if not names or not preset:
            raise ValueError('Cannot read local HBDRAM timing preset')
        self.timing = dict(zip(re.findall(r'"([^"]+)"',names[1]),
                              (int(x.strip()) for x in preset[1].split(','))))
        for key in self.timing:
            if key in dram['timing']:
                self.timing[key] = dram['timing'][key]
        if any(k.startswith('t') and k != 'preset' for k in dram['timing']):
            raise ValueError('Row proxy requires timing overrides in memory cycles')
        self.ratio = arch['frequency']/self.timing['rate']
        self.clock = 0.0
        self.banks = [dict(row=None,act=-float('inf'),read=-float('inf'),write=-float('inf'))
                      for _ in range(backend.channels)]

    def service(self, transactions):
        """One batch of deduplicated burst addresses, separately reads/writes."""
        b = self.backend; t = self.timing
        groups = [Counter() for _ in self.banks]
        bits = b.channels.bit_length()-1; low = b.interleave
        for write, addresses in transactions.items():
            for address in addresses:
                channel = (address>>low)%b.channels
                row = (((address>>(low+bits))<<low)|(address&((1<<low)-1)))//b.columns
                groups[channel][write,row] += 1
        if not any(groups):
            return 0.0
        end = self.clock
        for bank, group in zip(self.banks,groups):
            at = self.clock
            read_done = at
            for (write,row),count in sorted(group.items()):
                if bank['row'] != row:
                    if bank['row'] is not None:
                        pre = max(at,bank['act']+t['nRAS'],bank['read']+t['nRTP'],
                                  bank['write']+t['nCWL']+t['nBL']+t['nWR'])
                        at = pre+t['nRP']
                    act = max(at,bank['act']+t['nRC'])
                    bank['row'] = row; bank['act'] = act
                    at = act+1
                if write:
                    command = max(at,bank['act']+t['nRCDWR'],bank['write']+t['nBL'],
                                  bank['read']+t['nCL']+t['nBL']+2-t['nCWL'])
                    bank['write'] = command+(count-1)*max(1,t['nBL'])
                    at = bank['write']+1
                else:
                    command = max(at,bank['act']+t['nRCDRD'],bank['read']+t['nBL'],
                                  bank['write']+t['nCWL']+t['nBL']+t['nWTR'])
                    bank['read'] = command+(count-1)*max(1,t['nBL'])
                    read_done = max(read_done,bank['read']+t['nCL']+t['nBL'])
                    at = bank['read']+1
            end = max(end,at,read_done)
        duration = end-self.clock
        self.clock = end
        return duration*self.ratio
