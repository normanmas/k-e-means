# Importar llibreries
from sklearn.datasets import make_blobs
from dataclasses import dataclass

# Escenaris
@dataclass
class Escenari:
    nom: str
    n_mostres: int
    n_caracteristiques: int
    n_clusters: int
    desviacio: float = 1.0

# Crear la funció per crear el joc de dades sintètic
def generar_dades(escenari: Escenari):
    x, etiquetes_reals = make_blobs(
        n_samples=escenari.n_mostres,             # Nombre de punts
        n_features=escenari.n_caracteristiques,   # Dimensions de cada punt
        centers=escenari.n_clusters,              # nombre de clústers reals
        cluster_std=escenari.desviacio,           # Desviació del grup
        random_state=42,                          # llavor fixa per generar sempre les mateixes dades
        return_centers=False
    )
    return x.astype('float32'), etiquetes_reals

escenaris = [
    Escenari('petit_10k_100_k50', n_mostres=10000, n_caracteristiques=100, n_clusters=50),
    Escenari('petit_10k_100_k100', n_mostres=10000, n_caracteristiques=100, n_clusters=100),
    Escenari('mitja_50k_100_k50', n_mostres=50000, n_caracteristiques=100, n_clusters=50),
    Escenari('mitja_50k_200_k50', n_mostres=50000, n_caracteristiques=200, n_clusters=50),
    Escenari('mitja_50k_200_k100', n_mostres=50000, n_caracteristiques=200, n_clusters=100),
    Escenari('gran_200k_100_k50', n_mostres=200000, n_caracteristiques=100, n_clusters=50),
    Escenari('gran_200k_200_k50', n_mostres=200000, n_caracteristiques=200, n_clusters=50),
    Escenari('gran_200k_200_k100', n_mostres=200000, n_caracteristiques=200, n_clusters=100),
    Escenari('molt_gran_1m_200_k50', n_mostres=1000000, n_caracteristiques=200, n_clusters=50),
    Escenari('molt_gran_1m_200_k100', n_mostres=1000000, n_caracteristiques=200, n_clusters=100),
    Escenari('molt_gran_1m_500_k50', n_mostres=1000000, n_caracteristiques=500, n_clusters=50),
    Escenari('molt_gran_1m_500_k100', n_mostres=1000000, n_caracteristiques=500, n_clusters=100),
    Escenari('dens_100k_64_k300', n_mostres=100000, n_caracteristiques=64, n_clusters=300, desviacio=2.5),
    Escenari('dens_100k_128_k500', n_mostres=100000, n_caracteristiques=128, n_clusters=500, desviacio=3.0),
    Escenari('dens_100k_128_k1000', n_mostres=100000, n_caracteristiques=128, n_clusters=1000, desviacio=3.0),
    ]
    
# Prova
if __name__ == '__main__':
    for e in escenaris:
        x, etiquetes = generar_dades(e)
        print(f'{e.nom}: shape={x.shape}, dtype={x.dtype}, etiquetes={etiquetes[:5]}')
