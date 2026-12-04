import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from idpfold2_queue import artifact_lock


class SharedQueueTests(unittest.TestCase):
    def subprocess_env(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = str(SCRIPTS) + os.pathsep + env.get('PYTHONPATH', '')
        return env

    def test_claim_released_after_worker_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'target.npz'
            script = """
import sys,time
from pathlib import Path
from idpfold2_queue import artifact_lock
p=Path(sys.argv[1])
with artifact_lock(p):
    p.with_suffix('.ready').write_text('ready')
    time.sleep(30)
"""
            child = subprocess.Popen([sys.executable, '-c', script, str(dest)], env=self.subprocess_env())
            try:
                deadline = time.monotonic() + 5
                while not dest.with_suffix('.ready').exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(dest.with_suffix('.ready').exists())
                with artifact_lock(dest, blocking=False) as acquired:
                    self.assertFalse(acquired)
            finally:
                child.kill()
                child.wait(timeout=5)
            with artifact_lock(dest, blocking=False) as acquired:
                self.assertTrue(acquired)

    def test_two_workers_publish_each_seed_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = """
import json,sys,time
from pathlib import Path
from idpfold2_queue import prediction_claim
folder=Path(sys.argv[1])
class FakePredictor:
    @prediction_claim
    def predict(self, sequence, dest, slots, seed):
        time.sleep(.02)
        with (folder/'produced.jsonl').open('a') as log:
            log.write(json.dumps({'file':dest.name,'seed':seed})+'\\n')
        dest.with_suffix('.json').write_text(json.dumps({'seed':seed}))
        dest.write_text(str(seed))
predictor=FakePredictor()
order=list(range(8))
if sys.argv[2]=='reverse':order.reverse()
while True:
    pending=False
    for i in order:
        if not predictor.predict('ACD',folder/f'target_{i}.npz',slots=8,seed=2026+i):
            pending=True
    if not pending:break
    time.sleep(.01)
"""
            workers = [subprocess.Popen([sys.executable, '-c', script, tmp, order],
                        env=self.subprocess_env()) for order in ('forward', 'reverse')]
            try:
                for worker in workers:
                    self.assertEqual(worker.wait(timeout=10), 0)
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                        worker.wait(timeout=5)
            records = [json.loads(line) for line in (Path(tmp)/'produced.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 8)
            self.assertEqual({r['file']:r['seed'] for r in records},
                             {f'target_{i}.npz':2026+i for i in range(8)})
            for i in range(8):
                dest = Path(tmp)/f'target_{i}.npz'
                self.assertEqual(int(dest.read_text()), 2026+i)
                self.assertEqual(json.loads(dest.with_suffix('.json').read_text())['seed'], 2026+i)


if __name__ == '__main__':
    unittest.main()
