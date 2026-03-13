import requests
import os
import time
import re
import subprocess

# Configuración
SEARCH_URL = "https://xeno-canto.org/explore"
DOWNLOAD_URL_TEMPLATE = "https://xeno-canto.org/{id}/download"
DATA_DIR = "bird_sounds"
SAMPLES_PER_SPECIES = 20

# Lista de especies propuestas
SPECIES_LIST = [
    ("Turdus merula", "Mirlo"),
    ("Passer domesticus", "Gorrion"),
    ("Cuculus canorus", "Cuco"),
    ("Luscinia megarhynchos", "Ruisenor"),
    ("Bubo bubo", "Buho_Real")
]

def download_file(url, target_path):
    """Descarga un archivo desde una URL."""
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        with open(target_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"      Error descargando {url}: {e}")
        return False

def get_ids_from_scratch(species_name):
    """Busca IDs de grabaciones usando curl para saltar bloqueos de requests."""
    print(f"\nBuscando muestras para: {species_name}...")
    url = f"{SEARCH_URL}?query={species_name.replace(' ', '+')}+q:A"
    
    try:
        # Usamos curl directamente ya que parece ser más aceptado por el server
        result = subprocess.run(['curl', '-s', '-L', url], capture_output=True, text=True, timeout=20)
        html = result.stdout
        
        if len(html) < 1000:
            print(f"  Aviso: El HTML recibido es muy corto ({len(html)} bytes).")
            
        # Regex para capturar IDs de recordings (enlaces tipo /123456)
        ids = re.findall(r'/(\d+)"', html)
        
        # Limpiar duplicados y filtrar por longitud típica de ID (6+ dígitos hoy en día)
        unique_ids = []
        for id_ in ids:
            if len(id_) >= 5 and id_ not in unique_ids:
                unique_ids.append(id_)
        
        return unique_ids
        
    except Exception as e:
        print(f"  Error al buscar en la web: {e}")
        return []

def process_species(scientific_name, folder_name):
    species_dir = os.path.join(DATA_DIR, folder_name)
    os.makedirs(species_dir, exist_ok=True)
    
    recording_ids = get_ids_from_scratch(scientific_name)
    
    if not recording_ids:
        print(f"  No se encontraron grabaciones para {scientific_name}")
        return

    downloaded = 0
    for rec_id in recording_ids:
        if downloaded >= SAMPLES_PER_SPECIES:
            break
            
        file_name = f"{folder_name}_{rec_id}.mp3"
        target_path = os.path.join(species_dir, file_name)
        
        if os.path.exists(target_path):
            print(f"    [Skip] {file_name} ya existe.")
            downloaded += 1
            continue

        download_url = DOWNLOAD_URL_TEMPLATE.format(id=rec_id)
        print(f"    Descargando {file_name} ...")
        
        if download_file(download_url, target_path):
            downloaded += 1
            time.sleep(1.5) # Pausa amigable
            
    print(f"✓ Finalizado: {downloaded} muestras para {scientific_name}.")

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    print("Iniciando descarga de muestras (Bypass API v3)...")
    for sci_name, folder in SPECIES_LIST:
        process_species(sci_name, folder)
    
    print("\n¡Proceso completado! Archivos guardados en 'bird_sounds/'.")
