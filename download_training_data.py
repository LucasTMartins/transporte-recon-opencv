from bing_image_downloader import downloader

#classes = ['moto', 'bicicleta']
#classes = ['motorcycle', 'bicycle']
#classes = ['carro', 'onibus', 'moto', 'bicicleta']

classes = [
    "carro na rua",
    "moto no transito",
    "onibus urbano",
    "bus side view",
    "motorcycle traffic",
    "cars on highway"
]

for classe in classes:
    downloader.download(
        classe,
        limit=500,  # 60 imagens por classe
        output_dir="training-data",
        adult_filter_off=True,
        force_replace=False
    )

print("Dataset baixado com sucesso!")


