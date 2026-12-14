import numpy as np


def pso(f, minim, maxim, particule=20, iteratii=30, w=0.73, c1=1.5, c2=1.5, seed=0):
    rng = np.random.default_rng(seed)  # ca rezultatul sa fie mereu acelasi
    minim = np.array(minim)
    maxim = np.array(maxim)
    d = len(minim)

    # fiecare particula porneste dintr un punct aleator si sta pe loc
    # x are cate un rand pentru fiecare particula
    x = minim + rng.random((particule, d)) * (maxim - minim)
    v = np.zeros((particule, d))
    fx = np.array([f(p) for p in x])

    # memoria fiecarei particule si memoria intregului roi
    pbest = x.copy()
    pbest_f = fx.copy()
    gbest = x[np.argmin(fx)].copy()
    gbest_f = fx.min()

    istoric = [gbest_f]
    pozitii = [x.copy()]  # le pastram pentru grafic

    for t in range(iteratii - 1):
        r1 = rng.random((particule, d))
        r2 = rng.random((particule, d))

        # particula e trasa spre cel mai bun punct al ei si spre cel mai bun punct al roiului
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        x = np.clip(x + v, minim, maxim)  # nu are voie sa iasa din limite
        fx = np.array([f(p) for p in x])

        # actualizam memoria particulelor care au gasit ceva mai bun
        mai_bune = fx < pbest_f
        pbest[mai_bune] = x[mai_bune]
        pbest_f[mai_bune] = fx[mai_bune]

        if pbest_f.min() < gbest_f:  # s a batut recordul roiului
            gbest = pbest[np.argmin(pbest_f)].copy()
            gbest_f = pbest_f.min()

        istoric.append(gbest_f)
        pozitii.append(x.copy())

    return gbest, gbest_f, istoric, pozitii
