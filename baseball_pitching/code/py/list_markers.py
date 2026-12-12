import ezc3d

c3d_path = "baseball_pitching/data/c3d/000283/000283_001826_75_201_007_FF_888.c3d"
c = ezc3d.c3d(c3d_path)
labels = c['parameters']['POINT']['LABELS']['value']

print("所有標記點 (共{}個):".format(len(labels)))
print("="*60)
for i, label in enumerate(labels):
    if isinstance(label, bytes):
        label = label.decode('utf-8').strip()
    print(f"{i:2d}: {label}")
