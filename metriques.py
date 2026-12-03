# Importar llibreries
import time
import numpy as np

from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import silhouette_score

from dades import generar_dades, escenaris

def calcula_mse(X, centroides, etiquetes):
    '''MSE: Mitjana de la distància al quadrat de cada punt al seu centroide.
    Verifica com de compactes són els clústers. Com més petit millor
    És la mètrica que l'algorisme de Lloyd minimitza pas a pas, així, és la 
    més justa per comparar quin algorisme "arriba més avall"
    '''
    diferencies = X - centroides[etiquetes]
    return float(np.mean(np.sum(diferencies ** 2, axis=1)))

def calcula_ari(etiquetes_reals, etiquetes_predites):
    # ARI: Adjusted Rand Index entre les etiquetes reals i les predites.
    # 1 = perfecte
    return float(adjusted_rand_score(etiquetes_reals, etiquetes_predites))

def calcula_silueta(X, etiquetes):
    # La silueta és O(n^2): amb molts punts la calculem sobre una mostra
    return float(silhouette_score(X, etiquetes))

def mesura_temps(funcio, *args, **kwargs):
    # Executa la funció i retorna el resultat i el temps que ha tardat
    inici = time.perf_counter()
    resultat = funcio(*args, **kwargs)
    return resultat, time.perf_counter() - inici

# Prova
if __name__ == '__main__':
    x, etiquetes_reals = generar_dades(escenaris[0])
    print('ARI amb si mateixes:', calcula_ari(etiquetes_reals, etiquetes_reals))
    _, temps = mesura_temps(generar_dades, escenaris[0])
    print(f'generar_dades ha tardat {temps:.4f} s')
