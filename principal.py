# Importar llibreries
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # per guardar figures sense pantalla
import matplotlib.pyplot as plt

from dades import generar_dades, escenaris
from kmeans import executa_kmeans
from emeans import executa_emeans

import faiss
# En arquitectures híbrides (nuclis P + E), 8 fils evita contenció entre mini-lots
faiss.omp_set_num_threads(8)

def centroides_inicials(x, k, llavor=42):
    """Tria k punts aleatoris del joc de dades com a centroides inicials comuns als dos algorismes."""
    rng = np.random.RandomState(llavor)
    indexos = rng.choice(x.shape[0], size=k, replace=False)
    return x[indexos].astype('float32')

def compara_escenari(escenari, llavor=42):
    """Genera les dades de l'escenari i executa k-means i e-means amb els mateixos centroides inicials."""
    x, etiquetes_reals = generar_dades(escenari)
    inicials = centroides_inicials(x, escenari.n_clusters, llavor)
    r_kmeans = executa_kmeans(x, etiquetes_reals, escenari.n_clusters, inicials)
    # L'e-means necessita moltes menys èpoques que k-means per convergir
    n_epoques_em = max(1, r_kmeans['n_epoques'] // 5)
    r_emeans = executa_emeans(x, etiquetes_reals, escenari.n_clusters, inicials,
                              n_epoques=n_epoques_em, llavor=llavor)
    return r_kmeans, r_emeans

def mostra_resultats(escenari, r_kmeans, r_emeans):
    print(f"=== {escenari.nom} (n={escenari.n_mostres}, d={escenari.n_caracteristiques}, k={escenari.n_clusters}) ===")
    print(f"{'algorisme':<15}{'MSE':>10}{'ARI':>8}{'silueta':>9}{'èpoques':>9}{'temps(s)':>10}")
    for r in (r_kmeans, r_emeans):
        print(f"{r['algorisme']:<15}{r['mse']:>10.4f}{r['ari']:>8.4f}{r['silueta']:>9.4f}"
              f"{r['n_epoques']:>9}{r['temps']:>10.4f}")
    print()

def main():
    # Opcional: python compara.py petit_10k_10_k5 ... per executar només alguns escenaris
    noms = sys.argv[1:]
    seleccionats = [e for e in escenaris if not noms or e.nom in noms]

    os.makedirs('resultats', exist_ok=True)
    files = []
    with open('resultats/comparacio.csv', 'w', encoding='utf-8') as f:
        f.write('escenari,algorisme,mse,ari,silueta,n_epoques,temps_s\n')
        for e in seleccionats:
            rk, re = compara_escenari(e)
            mostra_resultats(e, rk, re)
            for r in (rk, re):
                f.write(f"{e.nom},{r['algorisme']},{r['mse']:.6f},{r['ari']:.6f},"
                        f"{r['silueta']:.6f},{r['n_epoques']},{r['temps']:.6f}\n")
                # Guardem només les mètriques escalars per no retenir els vectors d'etiquetes en RAM
                files.append((e.nom, {
                    'algorisme': r['algorisme'],
                    'mse': r['mse'],
                    'temps': r['temps'],
                }))
            f.flush()
            del rk, re

    # Gràfica de barres: MSE i temps per escenari
    noms_esc = [e.nom for e in seleccionats]
    xpos = np.arange(len(noms_esc))
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.bar(xpos - 0.2, [r['mse'] for _, r in files if r['algorisme'] == 'k-means'], width=0.4, label='k-means')
    plt.bar(xpos + 0.2, [r['mse'] for _, r in files if r['algorisme'] == 'e-means'], width=0.4, label='e-means')
    plt.xticks(xpos, noms_esc, rotation=45, ha='right')
    plt.ylabel('MSE'); plt.title('MSE per escenari'); plt.legend()
    plt.subplot(1, 2, 2)
    plt.bar(xpos - 0.2, [r['temps'] for _, r in files if r['algorisme'] == 'k-means'], width=0.4, label='k-means')
    plt.bar(xpos + 0.2, [r['temps'] for _, r in files if r['algorisme'] == 'e-means'], width=0.4, label='e-means')
    plt.xticks(xpos, noms_esc, rotation=45, ha='right')
    plt.ylabel('temps (s)'); plt.title('Temps per escenari'); plt.legend()
    plt.tight_layout()
    plt.savefig('resultats/comparacio.png', dpi=120)
    print("Guardat: resultats/comparacio.csv i resultats/comparacio.png")

if __name__ == '__main__':
    main()