#!/bin/sh
set -eu

dest=".models/e5"
base="https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78"
mkdir -p "$dest"
for file in tokenizer.json onnx/model_quantized.onnx; do
    target="$dest/${file##*/}"
    if [ ! -s "$target" ]; then
        curl -fsSL --retry 3 "$base/$file" -o "$target.part"
        mv "$target.part" "$target"
    fi
done
