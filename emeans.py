# Importar llibreries
import time
import numpy as np
from faiss.contrib.e_means import NumpyEmeans

from metriques import calcula_mse, calcula_ari, calcula_silueta

def executa_emeans(x, etiquetes_reals, k, centroides_inicials, n_epoques=5, llavor=42, llei_lots='throughput'):
    """Entrena l'e-means durant n_epoques èpoques i retorna les mètriques.

    L'e-means necessita saber d'entrada quantes èpoques farà; li passarem
    un pressupost reduït d'èpoques (o 5 per defecte).
    """
    n_caracteristiques = x.shape[1]
    centroides_init = np.asarray(centroides_inicials, dtype='float32')

    model_emeans = NumpyEmeans(
        n_caracteristiques,
        k,
        nepochs=n_epoques,
        batch_law=llei_lots,
        seed=llavor,
        verbose=False,
        capture_assignments=False,
    )

    # Mesurem només el temps d'entrenament del model
    inici = time.perf_counter()
    centroides, _ = model_emeans.train(x, init_centroids=centroides_init)
    temps = time.perf_counter() - inici

    # Assignem cada punt al seu centroide final per avaluar les mètriques amb rigor
    _, etiquetes = model_emeans.assign(x)

    # model_emeans.obj guarda la suma de distàncies al quadrat de cada època (durant el moviment)
    mse_per_epoca = [float(objectiu) / x.shape[0] for objectiu in model_emeans.obj]

    return {
        'algorisme': 'e-means',
        'centroides': centroides,
        'etiquetes': etiquetes,
        'mse': calcula_mse(x, centroides, etiquetes),
        'mse_per_epoca': mse_per_epoca,
        'ari': calcula_ari(etiquetes_reals, etiquetes),
        'silueta': calcula_silueta(x, etiquetes),
        'n_epoques': len(model_emeans.iteration_stats),
        'temps': temps,
    }
