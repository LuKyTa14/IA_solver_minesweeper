import numpy as np

def mezclar_y_guardar(archivos_npz, archivo_salida):
    print(f"Uniendo {len(archivos_npz)} datasets...")
    
    X_list = []
    y_list = []
    
    # Cargar y apilar todos los datasets
    for archivo in archivos_npz:
        print(f"Cargando {archivo}...")
        data = np.load(archivo)
        X_list.append(data["X"])
        y_list.append(data["y"])
        
    X_completo = np.concatenate(X_list, axis=0)
    y_completo = np.concatenate(y_list, axis=0)
    print(f"\nDataset unido: {X_completo.shape[0]} muestras totales.")
    
    # Barajar (Shuffle) para evitar el Olvido Catastrófico
    print("Barajando las muestras (Shuffle)...")
    indices_mezclados = np.random.permutation(X_completo.shape[0])
    
    X_mezclado = X_completo[indices_mezclados]
    y_mezclado = y_completo[indices_mezclados]
    
    print(f"Guardando Dataset Maestro en {archivo_salida}...")
    np.savez_compressed(archivo_salida, X=X_mezclado, y=y_mezclado)
    print("Finalizado! ")

if __name__ == "__main__":
    archivos_unir1 = [
        "data/dataset_3x3(B-5000).npz",      
        "data/dataset_3x3(I-5000).npz",   
        "data/dataset_3x3(E-1000).npz"
    ]

    archivos_unir2 = [
        "data/dataset_5x5(B-5000).npz",      
        "data/dataset_5x5(I-5000).npz",   
        "data/dataset_5x5(E-1000).npz"
    ]

    archivos_unir3 = [
            "data/dataset_7x7(B-5000).npz",      
            "data/dataset_7x7(I-5000).npz",   
            "data/dataset_7x7(E-1000).npz"
        ]

    mezclar_y_guardar(archivos_unir1, "data/dataset_3x3(MASTER).npz")
    mezclar_y_guardar(archivos_unir2, "data/dataset_5x5(MASTER).npz")
    mezclar_y_guardar(archivos_unir3, "data/dataset_7x7(MASTER).npz")