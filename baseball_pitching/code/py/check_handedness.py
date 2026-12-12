import ezc3d
import numpy as np
from pathlib import Path

# Session 1826_2 path
c3d_path = r'd:\baseball\pitching\obp\baseball_pitching\data\c3d\000283\000283_001826_75_201_004_FF_889.c3d'

def check_handedness(path):
    if not Path(path).exists():
        print(f"File not found: {path}")
        return

    c = ezc3d.c3d(path)
    pts = c['data']['points']
    labels = [l.decode().strip() if isinstance(l, bytes) else str(l).strip() for l in c['parameters']['POINT']['LABELS']['value']]
    
    # Common markers
    needed = ['RASI', 'LASI', 'RFIN', 'LFIN', 'RSHO', 'LSHO']
    indices = {lbl: labels.index(lbl) for lbl in needed if lbl in labels}
    
    if 'RASI' not in indices or 'LASI' not in indices:
        print("Required markers not found")
        return

    f = 100
    results = [f"File: {Path(path).name}"]
    
    def report(lbl):
        v = pts[:3, indices[lbl], f]
        results.append(f"{lbl}: [{v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}]")

    report('RASI')
    report('LASI')
    if 'RSHO' in indices: report('RSHO')
    if 'LSHO' in indices: report('LSHO')
    if 'RFIN' in indices: report('RFIN')

    with open('check_results.txt', 'w') as f_out:
        f_out.write('\n'.join(results))
    print("Results written to check_results.txt")

if __name__ == "__main__":
    check_handedness(c3d_path)
