from gaussian import run, cost

for m in (12, 24):
    print(run(1, m, 2048), cost(), flush=True)
