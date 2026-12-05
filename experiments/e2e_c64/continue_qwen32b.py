"""Continue the existing Qwen32B snapshot with the remaining baselines."""
import importlib.util
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/near_mem/e2e_qwen32b_mesh64_safe_cleanup_20261117'


def main():
    spec = importlib.util.spec_from_file_location('qwen_driver', OUT/'driver_snapshot.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    # The snapshot lives under results, so explicitly bind its original roots.
    driver.ROOT = ROOT
    driver.OUT = OUT
    driver.CHIP = ROOT/'configs/architecture/chip/near_mem/mesh64/chip.yaml'
    driver.METHODS = ('ours', 'tp', 'dram', 't10', 'flash')
    driver.write(OUT/'baseline_queue.json', dict(state='waiting', methods=driver.METHODS,
                                               remaining=['dram', 't10', 'flash']))
    try:
        while True:
            try:
                state = json.loads((OUT/'status.json').read_text())['state']
            except json.JSONDecodeError:
                time.sleep(1)
                continue
            if state == 'failed':
                raise RuntimeError('ours/tp failed; baseline queue paused for diagnosis')
            if state == 'complete':
                break
            time.sleep(15)
        for method in ('ours', 'tp'):
            validation = json.loads((OUT/method/'validation.json').read_text())
            if not validation['ok']:
                raise RuntimeError('Invalid prerequisite result: '+method)
        for method in ('dram', 't10', 'flash'):
            driver.write(OUT/'baseline_queue.json', dict(state='running', method=method,
                                                       methods=driver.METHODS))
            driver.run_method(method)
            driver.validate_results(OUT/method)
            driver.report()
            driver.prune_large_outputs(OUT/method)
        driver.write(OUT/'status.json', dict(state='complete', methods=driver.METHODS,
                                           finished=time.time()))
        driver.write(OUT/'baseline_queue.json', dict(state='complete', methods=driver.METHODS,
                                                   finished=time.time()))
    except BaseException as error:
        driver.write(OUT/'baseline_queue.json', dict(state='failed', error=repr(error), time=time.time()))
        raise


if __name__ == '__main__':
    main()
