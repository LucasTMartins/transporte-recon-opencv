# ==========================================
# Trabalho Visão Computacional
# Alunos:
# Lucas Martins de Oliveira
# Rodrigo Rodrigues Ribeiro Dutra
# Luiz Gustavo Madureira
# Unifan - Turma ESN7
# ==========================================

import os
import cv2
import numpy as np
import argparse
from glob import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def load_dataset(data_dir, img_size=(224, 224), max_images_per_class=None):
    """Carrega imagens com OpenCV, redimensiona e retorna arrays (X, y) e lista de classes.

    Args:
        data_dir: pasta com subpastas por classe (ex: dados/carros, dados/onibus...)
        img_size: tupla (w, h)
        max_images_per_class: se não None, limita por classe (útil para debugging)
    Returns:
        X: numpy array de shape (N, h, w, 3)
        y: lista de labels (strings)
        classes: lista de classes ordenada
    """
    X = []
    y = []

    class_dirs = [d for d in sorted(os.listdir(data_dir)) if os.path.isdir(os.path.join(data_dir, d))]
    if not class_dirs:
        raise ValueError(f"Nenhuma subpasta encontrada em {data_dir}. Certifique-se de ter 'carro', 'onibus', ...")

    for cls in class_dirs:
        cls_path = os.path.join(data_dir, cls)
        files = glob(os.path.join(cls_path, "**", "*.jpg"), recursive=True) + glob(os.path.join(cls_path, "**", "*.png"), recursive=True)
        files = sorted(files)
        if max_images_per_class:
            files = files[:max_images_per_class]

        for f in files:
            img = cv2.imread(f)
            if img is None:
                print(f"Aviso: não foi possível ler {f}")
                continue
            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # converter para RGB
            img = img.astype("float32") / 255.0  # normalizar entre 0 e 1
            X.append(img)
            y.append(cls)

    X = np.array(X)
    y = np.array(y)
    return X, y, class_dirs


def build_model(num_classes, input_shape=(224, 224, 3), lr=1e-4):
    """Constrói o modelo usando MobileNetV2 como backbone (transfer learning)."""
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base.trainable = False  # congelar backbone inicialmente

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer=optimizers.Adam(lr), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def train(args):
    X, y, classes = load_dataset(args.data_dir, img_size=(args.img_size, args.img_size), max_images_per_class=args.max_per_class)
    print(f"Imagens carregadas: {X.shape}, classes: {classes}")

    lb = LabelBinarizer()
    y_enc = lb.fit_transform(y)
    if y_enc.shape[1] == 1:
        # binarizer retorna shape (N,1) para 2 classes; converter para one-hot
        y_enc = np.hstack([1 - y_enc, y_enc])

    X_train, X_val, y_train, y_val = train_test_split(X, y_enc, test_size=args.val_split, stratify=y, random_state=42)

    model = build_model(num_classes=y_enc.shape[1], input_shape=(args.img_size, args.img_size, 3), lr=args.lr)
    print(model.summary())

    # Callbacks
    os.makedirs('models', exist_ok=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
    'models/transport_classifier.keras',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

    early = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[checkpoint, early]
    )

    # Opcional: descongelar algumas camadas do backbone e treinar "fine-tune"
    base = model.layers[2] if len(model.layers) > 2 else None
    if args.fine_tune and base is not None:
        print("Iniciando fine-tune do backbone: descongelando últimas camadas e treinando com LR reduzido")
        base.trainable = True
        # descongelar apenas últimas N camadas
        fine_layers = 20
        for layer in base.layers[:-fine_layers]:
            layer.trainable = False
        model.compile(optimizer=optimizers.Adam(args.lr_finetune), loss='categorical_crossentropy', metrics=['accuracy'])
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.ft_epochs, batch_size=args.batch_size, callbacks=[checkpoint, early])

    # Salvar label binarizer para uso na inferência
    import pickle
    with open('models/label_binarizer.pkl', 'wb') as f:
        pickle.dump(lb, f)

    print("Treinamento finalizado. Modelo salvo em models/transport_classifier.h5")


def predict_image(args):
    # Carregar modelo
    model = tf.keras.models.load_model(args.model)
    import pickle
    with open(os.path.join(os.path.dirname(args.model), 'label_binarizer.pkl'), 'rb') as f:
        lb = pickle.load(f)

    img = cv2.imread(args.image)
    if img is None:
        print(f"Erro: não foi possível abrir {args.image}")
        return
    img_display = img.copy()
    img = cv2.resize(img, (args.img_size, args.img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype('float32') / 255.0
    input_arr = np.expand_dims(img, axis=0)

    preds = model.predict(input_arr)[0]
    top_idx = np.argmax(preds)
    class_name = lb.classes_[top_idx]
    confidence = preds[top_idx]

    text = f"{class_name} ({confidence*100:.2f}%)"
    cv2.putText(img_display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.imshow('Prediction', img_display)
    print(text)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='dados', help='Pasta contendo subpastas por classe')
    p.add_argument('--img_size', type=int, default=224, help='Tamanho (quadrado) para redimensionar imagens')
    p.add_argument('--train', action='store_true')
    p.add_argument('--predict', action='store_true')
    p.add_argument('--image', type=str, help='Caminho para imagem de teste')
    p.add_argument('--model', type=str, default='models/transport_classifier.keras', help='Caminho para modelo salvo')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--val_split', type=float, default=0.2)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--max_per_class', type=int, default=None)

    # Fine tune
    p.add_argument('--fine_tune', action='store_true')
    p.add_argument('--lr_finetune', type=float, default=1e-5)
    p.add_argument('--ft_epochs', type=int, default=10)

    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.train:
        train(args)
    elif args.predict:
        if not args.image:
            print('Para --predict é necessário --image caminho/para/imagem.jpg')
        else:
            predict_image(args)
    else:
        print('Nenhuma ação especificada. Use --train ou --predict. Veja --help para mais opções.')
