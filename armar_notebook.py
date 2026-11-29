"""Convierte notebook_fuente.py (formato percent: '# %%' y '# %% [markdown]') en un .ipynb.

La imagen del pipeline se incrusta como adjunto de la celda markdown que la referencia,
para que el notebook se vea completo en Colab y en GitHub sin archivos aparte.

Uso:
    python armar_notebook.py notebook_fuente.py <imagen_pipeline.png> <salida.ipynb>
"""
import base64
import pathlib
import re
import sys

import nbformat


def main(fuente, imagen, salida):
    texto = pathlib.Path(fuente).read_text(encoding="utf-8")
    bloques = re.split(r"^# %%(.*)$", texto, flags=re.M)
    celdas = []
    for cabecera, cuerpo in zip(bloques[1::2], bloques[2::2]):
        cuerpo = cuerpo.strip("\n")
        if "[markdown]" in cabecera:
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in cuerpo.split("\n"))
            celda = nbformat.v4.new_markdown_cell(md)
            if "attachment:pipeline.png" in md:
                datos = base64.b64encode(pathlib.Path(imagen).read_bytes()).decode()
                celda["attachments"] = {"pipeline.png": {"image/png": datos}}
            celdas.append(celda)
        else:
            celdas.append(nbformat.v4.new_code_cell(cuerpo))
    nb = nbformat.v4.new_notebook(cells=celdas)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    nbformat.write(nb, salida)
    print(f"{len(celdas)} celdas -> {salida}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
