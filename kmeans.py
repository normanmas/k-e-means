# Importar llibreries
import time
from sklearn.cluster import KMeans

from metriques import calcula_mse, calcula_ari, calcula_silueta

def executa_kmeans(x, etiquetes_reals, k, centroides_inicials):
    inici = time.perf_counter()
    model = KMeans(
        n_clusters=k,
        # Mateixos centroides inicials que al emeans
        init=centroides_inicials,
        n_init=1,
        random_state=42,
        )
    etiquetes = model.fit_predict(x)
    temps = time.perf_counter() - inici

    return {
        'algorisme': 'k-means',
        'centroides': model.cluster_centers_,
        'etiquetes': etiquetes,
        'mse': calcula_mse(x, model.cluster_centers_, etiquetes),
        'ari': calcula_ari(etiquetes_reals, etiquetes),
        'silueta': calcula_silueta(x, etiquetes),
        'n_epoques': int(model.n_iter_),
        'temps': temps,
    }
