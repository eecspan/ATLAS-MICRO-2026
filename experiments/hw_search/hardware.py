"""Chip configurations for the hardware search: per-core MAC, DRAM channels,
SRAM and NoC link width on a square mesh, at 1 GHz.

Each chip directory holds ``chip.yaml``, ``dram.yaml`` and ``mesh``. DRAM is
HB-DRAM at 64 GB/s per 1024-pin channel (the ATLAS channel); power and area
scale per core from the 64-core ATLAS split (``experiments/e2e_c64``)."""
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'experiments/e2e_c64/configs'
OUT = Path(__file__).resolve().parent/'configs'
# 64-core ATLAS split: 1920 MAC, 120 vector lanes, 1 MiB SRAM, 4 channels, 128 B links.
REF = dict(mac=1920, sram=1024, channels=4, link=128)


def write(name, cores=64, mac=1920, sram_kib=1024, channels=4, link=128, vector=None, density='16Gb'):
    folder = OUT/name; folder.mkdir(parents=True, exist_ok=True)
    side = int(round(cores**0.5)); assert side*side == cores
    chip = yaml.safe_load((BASE/'chip.yaml').read_text())
    arch = chip['architecture']; core = arch['core']
    arch['core_num'] = cores
    scale = mac/REF['mac']
    core['matrix'].update(mac_num=mac, power=round(core['matrix']['power']*scale, 4),
                          area=round(core['matrix']['area']*scale, 4))
    core['vector'].update(vec_num=vector or max(1, round(120*scale)),
                          power=round(core['vector']['power']*scale, 4), area=round(core['vector']['area']*scale, 4))
    s = sram_kib/REF['sram']
    core['buffer'].update(buffer_size=sram_kib, power=round(core['buffer']['power']*s, 4),
                          area=round(core['buffer']['area']*s, 4))
    c = channels/REF['channels']
    arch['dram'].update(config_path=str((folder/'dram.yaml').relative_to(ROOT)),
                        power=round(arch['dram']['power']*c, 4), area=round(arch['dram']['area']*c, 4))
    l = link/REF['link']
    arch['noc'].update(config_path=str((folder/'mesh').relative_to(ROOT)), flit_size=link,
                       power=round(arch['noc']['power']*l, 4), area=round(arch['noc']['area']*l, 4))
    header = (f'# {name}: {cores} cores ({side}x{side} mesh), {mac} MAC/core, {sram_kib} KiB SRAM/core,\n'
              f'# {channels}x64 GB/s DRAM/core ({channels*64*cores/1000:.1f} TB/s chip), {link} B links, 1 GHz.\n')
    (folder/'chip.yaml').write_text(header+yaml.safe_dump(chip, sort_keys=False))
    dram = yaml.safe_load((BASE/'dram.yaml').read_text())
    dram['MemorySystem']['DRAM']['org'].update(preset=f'HBDRAM_{density}_1024pin_512col', channel=channels)
    (folder/'dram.yaml').write_text(yaml.safe_dump(dram, sort_keys=False))
    mesh = (BASE/'mesh').read_text()
    (folder/'mesh').write_text(re.sub(r'(?m)^k\s*=\s*\d+;', f'k  = {side};', mesh))
    return folder/'chip.yaml'


if __name__ == '__main__':
    import sys
    print(write(sys.argv[1], *map(int, sys.argv[2:])))
