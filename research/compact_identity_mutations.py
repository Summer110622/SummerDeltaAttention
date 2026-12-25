"""Run three focused one-at-a-time mutations in temporary source copies."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]

def main():
    s=(ROOT/'summer_delta_attention/plus.py').read_text()
    state_update="        if self.use_state:\n            self.state[:] = _finite_delta_update(self.state, k, v, self.beta)\n"
    mutations={
        "encode_after_state":(s.replace("        if self.capacity:\n            # Validate/encode",
          state_update+"        if self.capacity:\n            # Validate/encode",1)
          .replace(state_update+"        self._seen += 1","        self._seen += 1",1),
          "test_encode_failure_after_key_encoding_is_atomic"),
        "no_read_renormalization":(s.replace("return (z / norms).astype(self.dtype)","return z.astype(self.dtype)"),
                                  "test_read_normalization_rejects_scale_drift"),
        "no_cosine_clip":(s.replace("np.clip(self._decode_keys(idx) @ q, -1, 1)","self._decode_keys(idx) @ q"),
                          "test_cosine_clipping_is_independent_last_guard"),
    }
    out={}
    for name,(mut,test) in mutations.items():
        assert mut != s, f"mutation {name} did not modify source"
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            shutil.copytree(ROOT/'summer_delta_attention',d/'summer_delta_attention',ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copy(ROOT/'tests/test_compact_identity.py',d/'test_compact_identity.py')
            (d/'summer_delta_attention/plus.py').write_text(mut)
            r=subprocess.run([sys.executable,'-m','unittest','test_compact_identity.IndependentGuardTests.'+test],
                cwd=d,env={**os.environ,'PYTHONPATH':str(d),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
                capture_output=True,text=True)
            # Failure must be an actual failed assertion, not accidental import error.
            detected=r.returncode==1 and 'FAIL: '+test in r.stderr and 'FAILED (failures=1)' in r.stderr
            out[name]={'detected':detected,'exit_code':r.returncode,'test':test}
    print(json.dumps(out,indent=2))
    assert all(v['detected'] for v in out.values())

if __name__=='__main__':main()
