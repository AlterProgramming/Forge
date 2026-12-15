"""Optional original-archive retrieval via authenticated GitHub CLI. No model execution.
Run from a Forge checkout: python acquire.py /path/to/archives
"""
import hashlib, json, subprocess, sys
from pathlib import Path
from assay import CP, SEED_SHA

ROOT=Path(__file__).resolve().parent
def digest(data):
    return hashlib.sha256(data).hexdigest()

def install(dest,expected,read):
    if dest.exists():
        if digest(dest.read_bytes())!=expected:
            raise ValueError(f'Unexpected content in {dest}. Use a new destination.')
        print('Already verified',dest.name)
        return
    data=read()
    if digest(data)!=expected:raise ValueError(f'Incorrect checksum for {dest.name}')
    with dest.open('xb') as f:f.write(data)
    print('Verified',dest.name)

def artifact(art):
    return subprocess.check_output(['gh','api',f'repos/AlterProgramming/Forge/actions/artifacts/{art}/zip'])
def main():
    out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'raw'
    out.mkdir(exist_ok=True,parents=True)
    seed=ROOT.parents[2]/'seed'
    install(out/'seed.zip',SEED_SHA,lambda:b''.join(p.read_bytes() for p in sorted(seed.glob('part-*'))))
    for cp,art in [(651000000,16608408013),(632730000,16608588804)]:
        name,sha=CP[cp]
        install(out/name,sha,lambda:artifact(art))
    for m in json.loads((ROOT/'manifest.json').read_text()):
        install(out/(m['name']+'.zip'),m['digest'].split(':')[-1],lambda:artifact(m['id']))
if __name__=='__main__':main()

